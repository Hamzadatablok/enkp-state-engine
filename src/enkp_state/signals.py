"""
Synthetic biosignal generation and preprocessing.

We generate physiologically plausible, *synthetic* wearable data driven by an
unobserved latent state that cycles through four phases. This is deliberately
the same mathematical structure used to model a menstrual cycle
(Menstrual -> Follicular -> Ovulatory -> Luteal) OR an athletic recovery cycle
(Recovered -> Loading -> Peaked-Strain -> Fatigued). The point of the ENKP /
NCWP work is that ONE state-estimation engine serves both problems.

Using synthetic data means the public repo never exposes any real subject's
private physiology — the engine is what matters, not the data.

Signals produced (all daily, night-time aggregates):
    hrv          : heart-rate variability (rMSSD, ms)        -> drops under strain
    rhr          : resting heart rate (bpm)                  -> rises under strain
    skin_temp    : nocturnal skin temperature offset (degC)  -> rises in luteal-like phase
    resp_rate    : respiratory rate (breaths/min)            -> rises under strain
    sleep_quality: 0-100 composite                           -> drops under strain
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# 4 latent phases. Per-phase (mean) offsets applied to each person's own baseline.
PHASES = ["Recovered", "Loading", "Peaked-Strain", "Fatigued"]

# effect of each phase on each signal, expressed as a shift from personal baseline
_PHASE_EFFECT = {
    #             hrv     rhr   skin_temp resp   sleep
    "Recovered":    (+8.0, -3.0,  -0.15,  -0.6, +10.0),
    "Loading":      (+2.0, +2.0,  +0.12,  +0.4,  -2.0),
    "Peaked-Strain":(-6.0, +4.0,  +0.30,  +0.9,  -7.0),
    "Fatigued":     (-11.0, +6.0, +0.50,  +1.4, -13.0),
}
_SIGNALS = ["hrv", "rhr", "skin_temp", "resp_rate", "sleep_quality"]


@dataclass
class SubjectProfile:
    """Per-person baseline levels + noise. Everyone is physiologically different,
    which is exactly why absolute values are useless and personal normalization
    is mandatory."""

    hrv: float = 55.0
    rhr: float = 58.0
    skin_temp: float = 33.5
    resp_rate: float = 14.5
    sleep_quality: float = 78.0
    noise: dict = field(
        default_factory=lambda: dict(
            hrv=3.2, rhr=1.4, skin_temp=0.09, resp_rate=0.32, sleep_quality=4.2
        )
    )


def _sample_transition(current: int, stickiness: float, rng: np.random.Generator) -> int:
    """Phases mostly persist then advance in order, occasionally skip/hold —
    a semi-Markov feel produced from a plain Markov transition."""
    n = len(PHASES)
    probs = np.full(n, (1 - stickiness) / (n - 1))
    probs[current] = stickiness
    # bias the 'next' phase in cyclic order so we get realistic progression
    nxt = (current + 1) % n
    probs[nxt] += 0.15
    probs /= probs.sum()
    return int(rng.choice(n, p=probs))


def generate_subject(
    n_days: int = 120,
    profile: SubjectProfile | None = None,
    stickiness: float = 0.80,
    missing_rate: float = 0.06,
    seed: int | None = 0,
):
    """Generate one subject's synthetic time series with a known latent phase.

    Returns
    -------
    signals : dict[str, np.ndarray]   observed (noisy, with gaps) daily signals
    phases  : np.ndarray[int]         the TRUE latent phase index (ground truth)
    """
    rng = np.random.default_rng(seed)
    profile = profile or SubjectProfile()

    phases = np.empty(n_days, dtype=int)
    state = rng.integers(0, len(PHASES))
    for t in range(n_days):
        phases[t] = state
        state = _sample_transition(state, stickiness, rng)

    signals = {s: np.empty(n_days) for s in _SIGNALS}
    base = {s: getattr(profile, s) for s in _SIGNALS}
    for t in range(n_days):
        eff = _PHASE_EFFECT[PHASES[phases[t]]]
        for k, s in enumerate(_SIGNALS):
            val = base[s] + eff[k] + rng.normal(0, profile.noise[s])
            signals[s][t] = val

    # inject realistic missingness (user takes the ring/watch off)
    for s in _SIGNALS:
        mask = rng.random(n_days) < missing_rate
        signals[s][mask] = np.nan

    return signals, phases


def generate_cohort(n_subjects: int = 8, n_days: int = 120, seed: int = 0):
    """A small cohort with heterogeneous baselines (for fitting a global model)."""
    rng = np.random.default_rng(seed)
    cohort = []
    for i in range(n_subjects):
        prof = SubjectProfile(
            hrv=rng.normal(55, 10),
            rhr=rng.normal(58, 5),
            skin_temp=rng.normal(33.5, 0.4),
            resp_rate=rng.normal(14.5, 1.0),
            sleep_quality=rng.normal(78, 6),
        )
        sig, ph = generate_subject(n_days=n_days, profile=prof, seed=seed + i + 1)
        cohort.append({"subject_id": f"S{i:02d}", "signals": sig, "phases": ph})
    return cohort


# ----------------------------------------------------------------------------- #
#  Preprocessing (the "clean the raw sensor stream" stage)                      #
# ----------------------------------------------------------------------------- #
def impute_missing(x: np.ndarray) -> np.ndarray:
    """Fill gaps left by device removal via linear interpolation, then
    edge-fill. In production you'd use spline / Kalman smoothing; linear keeps
    the dependency footprint minimal and is robust for daily-resolution data."""
    x = np.asarray(x, dtype=float).copy()
    idx = np.arange(len(x))
    good = ~np.isnan(x)
    if good.sum() == 0:
        return np.zeros_like(x)
    x[~good] = np.interp(idx[~good], idx[good], x[good])
    return x


def smooth(x: np.ndarray, window: int = 3) -> np.ndarray:
    """Small centred moving average to attenuate day-to-day motion artefacts
    without erasing the phase-driven trend.

    Edge-aware: near the start and end of the series the average is taken over
    the days that actually exist. (A plain ``np.convolve(..., mode="same")``
    pads with zeros, which pulled the first and the *latest* day about one
    third toward zero — exactly the day a wearable reports as "today".)
    NaNs are ignored inside each window.
    """
    x = np.asarray(x, dtype=float)
    if window <= 1:
        return x.copy()
    kernel = np.ones(window)
    valid = ~np.isnan(x)
    total = np.convolve(np.where(valid, x, 0.0), kernel, mode="same")
    count = np.convolve(valid.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    out[count == 0] = np.nan
    return out


def stack_features(signals: dict, order=_SIGNALS) -> np.ndarray:
    """Assemble a (n_days, n_features) matrix, imputing gaps first."""
    cols = [impute_missing(signals[s]) for s in order]
    return np.column_stack(cols)


# ----------------------------------------------------------------------------- #
#  Simulated hand-logged diary (for the data-quality gate demo)                 #
# ----------------------------------------------------------------------------- #
def generate_hand_logged(n_days: int = 240, seed: int | None = 0, gap_after: int | None = None):
    """A SIMULATED hand-written daily log with the habits that make diaries
    hard to model: one value typed most days, numbers rounded to 0 or 5,
    columns that never change, 0 typed when something was not measured, and
    no wearable signals (no HRV, skin temperature or breathing rate).

    The patterns are generic; the values are random and belong to no one.
    Returns (columns, dates) ready for ``quality.check_quality``.
    """
    import datetime as _dt

    rng = np.random.default_rng(seed)
    start = _dt.date(2026, 1, 1)
    days = list(range(n_days))
    if gap_after is not None:
        days = days[:gap_after]
    dates = [start + _dt.timedelta(days=i) for i in days]
    n = len(dates)

    def heaped(center, spread, habit, habit_p):
        v = np.round(rng.normal(center, spread, n) / 5) * 5      # rounded to 0/5
        v[rng.random(n) < habit_p] = habit                       # the habitual number
        return v

    hr = heaped(70, 8, 60, 0.25)
    sys_bp = heaped(122, 6, 120, 0.55)
    dia_bp = heaped(78, 4, 80, 0.55)
    sleep = np.where(rng.random(n) < 0.8, 7.0, rng.choice([6.0, 6.5, 7.5, 8.0], n))
    off = rng.random(n) < 0.02                                    # "not measured" typed as 0
    for a in (hr, sys_bp, dia_bp):
        a[off] = 0
    return {
        "heart_rate": hr,
        "bp_systolic": sys_bp,
        "bp_diastolic": dia_bp,
        "sleep_hours": sleep,
        "sleep_quality_label": rng.choice(["good", "poor"], n, p=[0.85, 0.15]),
        "fatigue_level": rng.choice(["normal", "high"], n, p=[0.92, 0.08]),
        "energy": rng.choice([2, 3, 4, 5], n, p=[0.05, 0.55, 0.32, 0.08]).astype(float),
        "pain_lower_back": np.zeros(n),
        "palpitations": np.array(["no"] * n),
        "weight_kg": np.where(rng.random(n) < 0.75, 80.0, rng.choice([78.0, 79.0, 81.0, 82.0], n)),
        "custom_score": np.full(n, np.nan),
    }, dates
