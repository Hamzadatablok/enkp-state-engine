"""
End-to-end ENKP state-estimation pipeline.

    raw signals
        -> preprocess (impute gaps, smooth)
        -> personal-baseline normalize (per-user z-scores)
        -> HMM  : posterior probability over hidden phase per day
        -> Bayes: recovery/readiness score with a credible interval

The output is a per-day record a wearable UI could render directly:
    { day, phase_probabilities, most_likely_phase, recovery_mean, recovery_ci }

Two kinds of phase probability are returned for every day:
    phase_probs       smoothed posterior P(phase_t | all days)  -> best for review
    phase_probs_live  filtered posterior P(phase_t | days <= t) -> what a device
                      could honestly show on the morning of day t
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bayesian_recovery import BayesianRecoveryModel
from .hmm import GaussianHMM
from .normalization import PersonalNormalizer
from .quality import REQUIRED_SIGNALS, DataQualityError, check_quality, enforce
from .signals import PHASES, _SIGNALS, smooth, stack_features


@dataclass
class DayEstimate:
    day: int
    phase_probs: dict
    most_likely_phase: str
    recovery_mean: float
    recovery_lo: float
    recovery_hi: float
    # Online ("as of that morning") probabilities: use only days <= t.
    phase_probs_live: dict = field(default_factory=dict)


class StateEstimationPipeline:
    """Raw daily signals -> hidden-phase probabilities + recovery score.

    Parameters
    ----------
    n_phases : int
        Number of hidden phases.
    baseline_window : int
        Days in the causal personal baseline (``normalization="rolling"``).
        28 days by default: a 14-day window is about as long as one phase
        cycle, so the baseline absorbed the very shifts we want to detect.
    normalization : {"rolling", "history"}
        "rolling" (default) — causal personal z-scores, past days only. Safe
        for live, day-by-day use.
        "history" — z-scores against the person's whole record. Uses future
        days to set the baseline, so it is for reviewing a finished period,
        not for a live "today" answer.
    smooth_window : int
        Optional moving average before the HMM. Off (1) by default: the HMM's
        transition matrix already smooths over time, and pre-smoothing made the
        model over-confident on the synthetic benchmark.
    n_init : int
        EM restarts for the HMM; the best log-likelihood run is kept.
    covariance_type : {"diag", "full"}
        Per-phase emission covariance.
    quality_gate : {"warn", "strict", "off"}
        Data-quality gate run at the start of ``fit`` (see ``quality.py``).
        "warn" (default) warns when the data is coarse, "strict" refuses to
        fit when the gate fails. A required signal that is absent always
        raises ``DataQualityError``: there is nothing to fit on.
    """

    def __init__(
        self,
        n_phases: int = 4,
        baseline_window: int = 28,
        normalization: str = "rolling",
        smooth_window: int = 1,
        n_init: int = 5,
        covariance_type: str = "diag",
        quality_gate: str = "warn",
    ):
        if quality_gate not in {"warn", "strict", "off"}:
            raise ValueError("quality_gate must be 'warn', 'strict' or 'off'")
        self.quality_gate = quality_gate
        self.quality_report_ = None
        if normalization not in {"rolling", "history"}:
            raise ValueError("normalization must be 'rolling' or 'history'")
        self.n_phases = n_phases
        self.normalization = normalization
        self.smooth_window = smooth_window
        self.normalizer = PersonalNormalizer(window=baseline_window, method="zscore")
        self.hmm = GaussianHMM(
            n_states=n_phases, n_iter=50, n_init=n_init, covariance_type=covariance_type
        )
        self.bayes = BayesianRecoveryModel()
        self._hrv_index = _SIGNALS.index("hrv")
        self._hist_mu = None
        self._hist_sd = None

    # ------------------------------------------------------------------ #
    def _features(self, signals: dict, fit: bool = False) -> np.ndarray:
        """impute gaps -> optional smoothing -> personal normalization"""
        X = stack_features(signals)
        if self.smooth_window > 1:
            X = np.column_stack(
                [smooth(X[:, j], self.smooth_window) for j in range(X.shape[1])]
            )
        if self.normalization == "rolling":
            return self.normalizer.transform(X)
        if fit:
            self._hist_mu = X.mean(axis=0)
            self._hist_sd = X.std(axis=0) + 1e-8
        return (X - self._hist_mu) / self._hist_sd

    def fit(self, signals: dict, recovery_target: np.ndarray | None = None, dates=None):
        missing = [s for s in REQUIRED_SIGNALS if s not in signals]
        if self.quality_gate != "off" or missing:
            report = check_quality(signals, dates=dates)
            self.quality_report_ = report
            if missing:
                raise DataQualityError(report)
            enforce(report, self.quality_gate)
        Z = self._features(signals, fit=True)

        # --- HMM: learn hidden phases unsupervised ----------------------- #
        self.hmm.fit(Z)
        # order latent states so phase 0 = highest-HRV (Recovered) ...
        # phase 3 = lowest-HRV (Fatigued), matching PHASES semantics.
        self.hmm.order_states_by(feature_index=self._hrv_index, ascending=False)

        # --- Bayesian recovery model ------------------------------------- #
        if recovery_target is None:
            recovery_target = self._synthetic_recovery(Z)
        self.bayes.fit(Z, recovery_target)
        self.recovery_target_ = np.asarray(recovery_target, dtype=float)
        self._last_Z = Z
        return self

    def _synthetic_recovery(self, Z: np.ndarray) -> np.ndarray:
        """A demonstration recovery target that is genuinely a function of the
        *personal deviations* (Z): readiness rises with above-baseline HRV and
        sleep, falls with above-baseline resting-HR and respiration. Mild noise
        gives the Bayesian model real uncertainty to quantify. On real data this
        target is replaced by labelled athlete outcomes (RPE, performance)."""
        idx = {s: i for i, s in enumerate(_SIGNALS)}
        drive = (
            0.9 * Z[:, idx["hrv"]]
            + 0.6 * Z[:, idx["sleep_quality"]]
            - 0.8 * Z[:, idx["rhr"]]
            - 0.4 * Z[:, idx["resp_rate"]]
            - 0.3 * Z[:, idx["skin_temp"]]
        )
        rng = np.random.default_rng(0)
        score = 60 + 8 * drive + rng.normal(0, 3, size=len(drive))
        return np.clip(score, 0, 100)

    def estimate(self, signals: dict | None = None):
        Z = self._last_Z if signals is None else self._features(signals)
        proba = self.hmm.predict_proba(Z)
        live = self.hmm.filter_proba(Z)
        path = self.hmm.viterbi(Z)
        mean, std = self.bayes.predict(Z, return_std=True)
        lo, hi = mean - 1.96 * std, mean + 1.96 * std

        out = []
        for t in range(len(Z)):
            out.append(
                DayEstimate(
                    day=t,
                    phase_probs={PHASES[s]: float(proba[t, s]) for s in range(self.n_phases)},
                    most_likely_phase=PHASES[int(path[t])],
                    recovery_mean=float(np.clip(mean[t], 0, 100)),
                    recovery_lo=float(np.clip(lo[t], 0, 100)),
                    recovery_hi=float(np.clip(hi[t], 0, 100)),
                    phase_probs_live={
                        PHASES[s]: float(live[t, s]) for s in range(self.n_phases)
                    },
                )
            )
        return out
