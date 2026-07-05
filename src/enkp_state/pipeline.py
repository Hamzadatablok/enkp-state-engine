"""
End-to-end ENKP state-estimation pipeline.

    raw signals
        -> preprocess (impute gaps, smooth)
        -> personal-baseline normalize (per-user z-scores)
        -> HMM  : posterior probability over hidden phase per day
        -> Bayes: recovery/readiness score with a credible interval

The output is a per-day record a wearable UI could render directly:
    { day, phase_probabilities, most_likely_phase, recovery_mean, recovery_ci }
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bayesian_recovery import BayesianRecoveryModel
from .hmm import GaussianHMM
from .normalization import PersonalNormalizer
from .signals import PHASES, _SIGNALS, smooth, stack_features


@dataclass
class DayEstimate:
    day: int
    phase_probs: dict
    most_likely_phase: str
    recovery_mean: float
    recovery_lo: float
    recovery_hi: float


class StateEstimationPipeline:
    def __init__(self, n_phases: int = 4, baseline_window: int = 14):
        self.n_phases = n_phases
        self.normalizer = PersonalNormalizer(window=baseline_window, method="zscore")
        self.hmm = GaussianHMM(n_states=n_phases, n_iter=50)
        self.bayes = BayesianRecoveryModel()
        self._hrv_index = _SIGNALS.index("hrv")

    def fit(self, signals: dict, recovery_target: np.ndarray | None = None):
        # --- preprocess + normalize -------------------------------------- #
        X = stack_features(signals)
        X = np.column_stack([smooth(X[:, j], 3) for j in range(X.shape[1])])
        Z = self.normalizer.transform(X)

        # --- HMM: learn hidden phases unsupervised ----------------------- #
        self.hmm.fit(Z)
        # order latent states so phase 0 = highest-HRV (Recovered) ...
        # phase 3 = lowest-HRV (Fatigued), matching PHASES semantics.
        self.hmm.order_states_by(feature_index=self._hrv_index, ascending=False)

        # --- Bayesian recovery model ------------------------------------- #
        if recovery_target is None:
            recovery_target = self._synthetic_recovery(Z)
        self.bayes.fit(Z, recovery_target)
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
        score = 60 + 11 * drive + rng.normal(0, 3, size=len(drive))
        return np.clip(score, 0, 100)

    def estimate(self, signals: dict | None = None):
        Z = self._last_Z if signals is None else self.normalizer.transform(
            np.column_stack(
                [smooth(stack_features(signals)[:, j], 3) for j in range(len(_SIGNALS))]
            )
        )
        proba = self.hmm.predict_proba(Z)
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
                )
            )
        return out
