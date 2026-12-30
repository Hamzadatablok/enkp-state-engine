"""
Gaussian Hidden Markov Model — implemented from scratch.

Why HMM for biosignal state tracking?
    The hormonal / recovery state is *hidden*. We never observe "Luteal phase"
    or "Fatigued" directly; we observe noisy proxies (temperature, HRV, HR).
    An HMM formalises exactly this: a discrete hidden state that transitions
    over time, emitting noisy multivariate-Gaussian observations. This is the
    canonical model used for menstrual-phase tracking and recovery-state
    tracking alike.

Implemented here (no hmmlearn dependency, on purpose):
    - log-space Forward-Backward  -> posterior state probabilities  P(state|data)
    - Viterbi                     -> most likely state *path*
    - Baum-Welch (EM)             -> unsupervised parameter fitting

The posterior gamma matrix is the product a wearable UI actually needs:
    "72% Luteal, 20% Ovulatory, 8% Follicular"  — a probabilistic answer, not a
    false-precision point estimate.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

class GaussianHMM:
    def __init__(
        self,
        n_states: int = 4,
        n_iter: int = 40,
        tol: float = 1e-4,
        reg_covar: float = 1e-3,
        random_state: int | None = 0,
        covariance_type: str = "full",
        n_init: int = 1,
    ):
        if covariance_type not in {"full", "diag"}:
            raise ValueError("covariance_type must be 'full' or 'diag'")
        self.covariance_type = covariance_type
        self.n_init = max(1, int(n_init))
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.startprob_ = None
        self.transmat_ = None
        self.means_ = None
        self.covars_ = None
        self.log_likelihood_ = []

    # ------------------------------------------------------------------ init -- #
    @staticmethod
    def _kmeans(X: np.ndarray, k: int, iters: int, seed: int):
        """Tiny k-means++ style initialisation (no sklearn dependency).
        Good initial means are what stop EM from collapsing a hidden state."""
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        # k-means++ seeding
        centers = [X[rng.integers(n)]]
        for _ in range(1, k):
            d2 = np.min(
                [np.sum((X - c) ** 2, axis=1) for c in centers], axis=0
            )
            probs = d2 / (d2.sum() + 1e-12)
            centers.append(X[rng.choice(n, p=probs)])
        C = np.array(centers)
        for _ in range(iters):
            dist = np.stack([np.sum((X - c) ** 2, axis=1) for c in C], axis=1)
            labels = dist.argmin(axis=1)
            for j in range(k):
                if (labels == j).any():
                    C[j] = X[labels == j].mean(axis=0)
        return C, labels

    def _init_params(self, X: np.ndarray, seed: int = 0):
        n, d = X.shape
        k = self.n_states
        self.startprob_ = np.full(k, 1.0 / k)
        # near-diagonal transition matrix: states persist, then move on
        self.transmat_ = np.full((k, k), 0.1 / (k - 1))
        np.fill_diagonal(self.transmat_, 0.9)
        # k-means initialisation of means + per-cluster covariances
        C, labels = self._kmeans(X, k, iters=25, seed=seed)
        self.means_ = C
        base_cov = np.cov(X.T) + self.reg_covar * np.eye(d)
        self.covars_ = np.empty((k, d, d))
        for j in range(k):
            Xj = X[labels == j]
            if len(Xj) > d:
                self.covars_[j] = np.cov(Xj.T) + self.reg_covar * np.eye(d)
            else:
                self.covars_[j] = base_cov.copy()
            if self.covariance_type == "diag":
                self.covars_[j] = np.diag(np.diag(self.covars_[j]))

    # ----------------------------------------------------- emission log-prob -- #
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        logB = np.empty((n, self.n_states))
        for s in range(self.n_states):
            logB[:, s] = multivariate_normal.logpdf(
                X, mean=self.means_[s], cov=self.covars_[s], allow_singular=True
            )
        return logB

    # ------------------------------------------------------------- forward --- #
    def _forward(self, logB: np.ndarray):
        """log alpha[t, s] = log P(x_1..x_t, z_t = s). Vectorized over states."""
        n = logB.shape[0]
        log_alpha = np.empty((n, self.n_states))
        log_alpha[0] = np.log(self.startprob_ + 1e-300) + logB[0]
        log_T = np.log(self.transmat_ + 1e-300)
        for t in range(1, n):
            log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_T, axis=0) + logB[t]
        return log_alpha

    # ------------------------------------------------------------ backward --- #
    def _backward(self, logB: np.ndarray):
        """log beta[t, s] = log P(x_{t+1}..x_n | z_t = s). Vectorized over states."""
        n = logB.shape[0]
        log_beta = np.empty((n, self.n_states))
        log_beta[-1] = 0.0
        log_T = np.log(self.transmat_ + 1e-300)
        for t in range(n - 2, -1, -1):
            log_beta[t] = logsumexp(log_T + (logB[t + 1] + log_beta[t + 1])[None, :], axis=1)
        return log_beta

    # --------------------------------------------------- posterior (gamma) --- #
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(state=s | full sequence) for every day — the probabilistic output."""
        logB = self._log_emission(X)
        log_alpha = self._forward(logB)
        log_beta = self._backward(logB)
        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        return np.exp(log_gamma)

    def filter_proba(self, X: np.ndarray) -> np.ndarray:
        """P(state=s | data up to and including day t) — the *online* answer.

        `predict_proba` is the smoothed posterior: it also looks at the days
        after t, which is ideal for reviewing the past but is not available on
        the morning of day t. `filter_proba` uses only past and present data,
        so it is what a device could honestly show "today"."""
        log_alpha = self._forward(self._log_emission(X))
        log_alpha -= logsumexp(log_alpha, axis=1, keepdims=True)
        return np.exp(log_alpha)

    # -------------------------------------------------------------- Viterbi -- #
    def viterbi(self, X: np.ndarray) -> np.ndarray:
        """Most likely hidden-state *path* (hard assignment)."""
        logB = self._log_emission(X)
        n = logB.shape[0]
        log_T = np.log(self.transmat_ + 1e-300)
        delta = np.empty((n, self.n_states))
        psi = np.zeros((n, self.n_states), dtype=int)
        delta[0] = np.log(self.startprob_ + 1e-300) + logB[0]
        for t in range(1, n):
            seq = delta[t - 1][:, None] + log_T  # seq[i, j]: come from i into j
            psi[t] = np.argmax(seq, axis=0)
            delta[t] = seq[psi[t], np.arange(self.n_states)] + logB[t]
        path = np.zeros(n, dtype=int)
        path[-1] = int(np.argmax(delta[-1]))
        for t in range(n - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def score(self, X: np.ndarray) -> float:
        """Total log-likelihood of the sequence under the model."""
        return float(logsumexp(self._forward(self._log_emission(X))[-1]))

    # ------------------------------------------------------ Baum-Welch (EM) -- #
    def fit(self, X: np.ndarray):
        """Baum-Welch. With n_init > 1, EM is restarted from several k-means++
        seeds and the run with the highest final log-likelihood is kept —
        the standard guard against EM getting stuck in a poor local optimum."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        base_seed = self.random_state or 0
        best = None
        for i in range(self.n_init):
            self._fit_once(X, seed=base_seed + i)
            final_ll = self.log_likelihood_[-1] if self.log_likelihood_ else -np.inf
            if best is None or final_ll > best[0]:
                best = (
                    final_ll,
                    self.startprob_.copy(),
                    self.transmat_.copy(),
                    self.means_.copy(),
                    self.covars_.copy(),
                    list(self.log_likelihood_),
                )
        (_, self.startprob_, self.transmat_, self.means_, self.covars_,
         self.log_likelihood_) = best
        return self

    def _fit_once(self, X: np.ndarray, seed: int):
        n, d = X.shape
        self._init_params(X, seed=seed)
        self.log_likelihood_ = []  # reset, so re-fitting does not mix two runs
        prev_ll = -np.inf

        for _ in range(self.n_iter):
            logB = self._log_emission(X)
            log_alpha = self._forward(logB)
            log_beta = self._backward(logB)
            ll = logsumexp(log_alpha[-1])
            self.log_likelihood_.append(float(ll))

            # E-step: gamma (state posterior) and xi (transition posterior)
            log_gamma = log_alpha + log_beta
            log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            log_T = np.log(self.transmat_ + 1e-300)
            # log xi[t, i, j] for all t at once, then sum over t in log space
            lx = (
                log_alpha[:-1, :, None]
                + log_T[None, :, :]
                + (logB[1:] + log_beta[1:])[:, None, :]
            )
            lx -= logsumexp(lx, axis=(1, 2), keepdims=True)
            log_xi_sum = logsumexp(lx, axis=0)
            xi_sum = np.exp(log_xi_sum)

            # M-step (with small Dirichlet priors so unvisited states never
            # produce a divide-by-zero / NaN cascade)
            start = gamma[0] + 1e-6
            self.startprob_ = start / start.sum()
            xi_sum = xi_sum + 1e-3
            self.transmat_ = xi_sum / xi_sum.sum(axis=1, keepdims=True)
            for s in range(self.n_states):
                w = gamma[:, s]
                wsum = w.sum()
                if wsum < 1e-6:
                    # state effectively unused this iteration -> keep old params
                    continue
                mu = (w[:, None] * X).sum(axis=0) / wsum
                diff = X - mu
                cov = (w[:, None, None] * (diff[:, :, None] * diff[:, None, :])).sum(0) / wsum
                if self.covariance_type == "diag":
                    cov = np.diag(np.diag(cov))
                cov += self.reg_covar * np.eye(d)
                self.means_[s] = mu
                self.covars_[s] = cov

            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
        return self

    # ------------------------------------ align learned states to phase order- #
    def order_states_by(self, feature_index: int, ascending: bool = True):
        """Relabel latent states so state 0..k-1 follow a monotone feature
        (e.g. order by mean HRV) — makes the unsupervised states interpretable."""
        order = np.argsort(self.means_[:, feature_index])
        if not ascending:
            order = order[::-1]
        inv = np.argsort(order)
        self.startprob_ = self.startprob_[order]
        self.transmat_ = self.transmat_[order][:, order]
        self.means_ = self.means_[order]
        self.covars_ = self.covars_[order]
        return inv  # mapping old_state -> new_state
