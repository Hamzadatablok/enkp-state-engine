"""
Personal baseline normalization.

The single most important idea in consumer biosignal ML (Oura / Whoop / Apple):
never feed the model a *raw* absolute value like HRV = 45 ms. A resting HRV of
45 ms is "low" for one person and "high" for another. What carries signal is the
*deviation of today's value from THIS person's own recent baseline*.

This module implements three normalization strategies used in production
wearable pipelines:

    1. Rolling / EWMA personal baseline    -> what is "normal" for this user
    2. Delta-from-baseline                 -> today minus personal baseline
    3. Personal z-score                    -> delta scaled by personal variability

All functions are causal (they only use *past* data) so the same code can run
online on a device without leaking future information.
"""
from __future__ import annotations

import numpy as np


def rolling_baseline(x: np.ndarray, window: int = 14, min_periods: int = 3) -> np.ndarray:
    """Causal rolling mean = the user's recent 'normal' level.

    Uses only past-and-present samples (no look-ahead), so it is safe for
    online/edge deployment.
    """
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        w = x[lo : i + 1]
        w = w[~np.isnan(w)]
        if len(w) >= min_periods:
            out[i] = w.mean()
    return out


def rolling_std(x: np.ndarray, window: int = 14, min_periods: int = 3) -> np.ndarray:
    """Causal rolling std = the user's recent day-to-day variability."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        w = x[lo : i + 1]
        w = w[~np.isnan(w)]
        if len(w) >= min_periods:
            out[i] = w.std(ddof=1) if len(w) > 1 else 0.0
    return out


def ewma_baseline(x: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Exponentially weighted personal baseline.

    Reacts faster to genuine physiological shifts than a flat window while
    still smoothing out motion/noise. alpha in (0, 1]; higher = more reactive.
    """
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    m = None
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = m if m is not None else np.nan
            continue
        m = v if m is None else alpha * v + (1 - alpha) * m
        out[i] = m
    return out


def delta_from_baseline(x: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """today - personal_baseline. The feature the model should actually see."""
    return np.asarray(x, dtype=float) - np.asarray(baseline, dtype=float)


def personal_zscore(
    x: np.ndarray, window: int = 14, min_periods: int = 3, eps: float = 1e-6
) -> np.ndarray:
    """(today - personal_baseline) / personal_variability.

    A value of +1.5 means "1.5 personal standard deviations above this user's
    own recent norm" — directly comparable across different users and features.
    """
    base = rolling_baseline(x, window, min_periods)
    sd = rolling_std(x, window, min_periods)
    return delta_from_baseline(x, base) / (sd + eps)


class PersonalNormalizer:
    """Fit-once / transform-many wrapper applied per feature column.

    Example
    -------
    >>> norm = PersonalNormalizer(window=14)
    >>> Z = norm.transform(df[["hrv", "rhr", "skin_temp"]].values)
    """

    def __init__(self, window: int = 14, min_periods: int = 3, method: str = "zscore"):
        if method not in {"zscore", "delta"}:
            raise ValueError("method must be 'zscore' or 'delta'")
        self.window = window
        self.min_periods = min_periods
        self.method = method

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[0] == 1 and X.ndim == 2:
            # allow (n_features,) single row edge-case gracefully
            pass
        out = np.empty_like(X, dtype=float)
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.method == "zscore":
                out[:, j] = personal_zscore(col, self.window, self.min_periods)
            else:
                out[:, j] = delta_from_baseline(
                    col, rolling_baseline(col, self.window, self.min_periods)
                )
        # first rows have no baseline yet -> fill with 0 (neutral deviation)
        return np.nan_to_num(out, nan=0.0)
