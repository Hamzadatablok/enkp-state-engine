"""
Evaluation helpers for *simulated* data.

Synthetic subjects come with their true latent phase, so we can check how well
the unsupervised HMM recovers it. On real data there is no such ground truth;
these helpers are for development and demonstration only.
"""
from __future__ import annotations

import numpy as np


def phase_agreement(true_phase: np.ndarray, pred_phase: np.ndarray, n_states: int = 4):
    """Share of days where the inferred phase equals the simulated true phase,
    plus the confusion matrix (rows = true phase, columns = inferred phase).

    Labels are compared directly, without searching for the best relabelling:
    the pipeline names its states by ordering them on mean HRV, so a direct
    match is the honest test of whether those names are right.
    """
    true_phase = np.asarray(true_phase, dtype=int)
    pred_phase = np.asarray(pred_phase, dtype=int)
    if true_phase.shape != pred_phase.shape:
        raise ValueError("true_phase and pred_phase must have the same length")
    conf = np.zeros((n_states, n_states), dtype=int)
    np.add.at(conf, (true_phase, pred_phase), 1)
    accuracy = float(np.trace(conf) / max(conf.sum(), 1))
    return accuracy, conf


def interval_coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Share of days whose target value falls inside [lo, hi].

    For a well-calibrated 95% interval this should be close to 0.95."""
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))
