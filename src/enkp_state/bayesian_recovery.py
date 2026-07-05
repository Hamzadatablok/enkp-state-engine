"""
Bayesian recovery / readiness scoring with calibrated uncertainty.

The single most important message this repo sends to a wearables employer:
biological data is noisy, so a responsible model must output *uncertainty*, not
a falsely precise point estimate. "Recovery 63 +/- 11" is honest; "Recovery 63"
pretends to a precision the physiology never had.

We implement conjugate Bayesian linear regression (Gaussian prior on weights,
Gaussian likelihood). It gives a closed-form posterior over the weights and,
crucially, a full *predictive distribution* for every new day:

    y* | x*  ~  Normal( mu(x*),  sigma^2(x*) )

The predictive variance sigma^2(x*) grows in regions of input space where we
have little data — so the confidence interval automatically widens when the
model is extrapolating. This is the same principle behind Bayesian Neural
Networks / Gaussian Processes, kept transparent and dependency-light.
"""
from __future__ import annotations

import numpy as np


class BayesianRecoveryModel:
    """Conjugate Bayesian linear regression.

    Parameters
    ----------
    alpha : float
        Prior precision on the weights (L2-style regularisation strength).
    beta : float
        Noise precision (1 / observation-noise-variance). Estimated from data
        if `fit(..., estimate_beta=True)`.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 4.0):
        self.alpha = alpha
        self.beta = beta
        self.m_N = None  # posterior mean of weights
        self.S_N = None  # posterior covariance of weights
        self._mu_x = None
        self._sd_x = None
        self._y_mean = 0.0  # target mean (kept out of the regularized weights)

    def _design(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if fit:
            self._mu_x = X.mean(axis=0)
            self._sd_x = X.std(axis=0) + 1e-8
        Xs = (X - self._mu_x) / self._sd_x
        return np.hstack([np.ones((Xs.shape[0], 1)), Xs])  # add bias column

    def fit(self, X: np.ndarray, y: np.ndarray, estimate_beta: bool = True):
        y = np.asarray(y, dtype=float)
        # Centre the target: the mean level is a nuisance offset that should NOT
        # be shrunk toward the zero-mean weight prior. We model the deviation
        # from the mean and add the mean back at prediction time.
        self._y_mean = float(y.mean())
        yc = y - self._y_mean

        Phi = self._design(X, fit=True)
        d = Phi.shape[1]

        if estimate_beta:
            # quick OLS residual variance -> data-driven noise precision
            w_ols, *_ = np.linalg.lstsq(Phi, yc, rcond=None)
            resid = yc - Phi @ w_ols
            var = max(resid.var(ddof=1), 1e-6)
            self.beta = 1.0 / var

        S_N_inv = self.alpha * np.eye(d) + self.beta * (Phi.T @ Phi)
        self.S_N = np.linalg.inv(S_N_inv)
        self.m_N = self.beta * (self.S_N @ Phi.T @ yc)
        return self

    def predict(self, X: np.ndarray, return_std: bool = True):
        """Predictive mean and (optionally) standard deviation.

        Predictive variance = observation noise (1/beta) + weight uncertainty
        projected through the input (phi^T S_N phi).
        """
        Phi = self._design(X, fit=False)
        mean = Phi @ self.m_N + self._y_mean
        if not return_std:
            return mean
        var = 1.0 / self.beta + np.einsum("ij,jk,ik->i", Phi, self.S_N, Phi)
        return mean, np.sqrt(var)

    def credible_interval(self, X: np.ndarray, z: float = 1.96):
        """Return (lower, upper) ~95% credible band for the recovery score."""
        mean, std = self.predict(X, return_std=True)
        return mean - z * std, mean + z * std


def build_recovery_target(signals: dict) -> np.ndarray:
    """Construct a *synthetic* ground-truth recovery/readiness score (0-100).

    Combines the drivers a sports scientist would use: high HRV + high sleep +
    low resting HR = high readiness. Only used to train/demonstrate the model on
    synthetic data. On real data this target comes from the athlete's labelled
    outcomes (session RPE, performance, subjective readiness).
    """
    hrv = np.nan_to_num(signals["hrv"])
    rhr = np.nan_to_num(signals["rhr"])
    sleep = np.nan_to_num(signals["sleep_quality"])
    resp = np.nan_to_num(signals["resp_rate"])

    def z(a):
        return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-8)

    raw = 0.9 * z(hrv) + 0.7 * z(sleep) - 0.8 * z(rhr) - 0.4 * z(resp)
    # map to 0-100, add mild noise so the model has genuine uncertainty to model
    score = 60 + 12 * raw + np.random.default_rng(0).normal(0, 3, size=len(raw))
    return np.clip(score, 0, 100)
