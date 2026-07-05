"""Test suite for the ENKP State Engine."""
import numpy as np
import pytest

from enkp_state import (
    BayesianRecoveryModel,
    GaussianHMM,
    PersonalNormalizer,
    StateEstimationPipeline,
    build_recovery_target,
    delta_from_baseline,
    generate_subject,
    impute_missing,
    personal_zscore,
    rolling_baseline,
    stack_features,
)


# --------------------------------------------------------------- normalization #
def test_rolling_baseline_is_causal():
    x = np.arange(10, dtype=float)
    b = rolling_baseline(x, window=3, min_periods=1)
    # baseline at t must never exceed the max of x[:t+1] (no look-ahead)
    for t in range(len(x)):
        assert b[t] <= x[: t + 1].max() + 1e-9


def test_delta_from_baseline_zero_for_constant():
    x = np.full(20, 5.0)
    base = rolling_baseline(x, window=5, min_periods=1)
    assert np.allclose(delta_from_baseline(x, base), 0.0)


def test_personal_zscore_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(50, 5, 200)
    z = personal_zscore(x, window=30)
    # after warmup, z-scores should be roughly standardized
    assert abs(np.nanmean(z[40:])) < 0.5
    assert 0.5 < np.nanstd(z[40:]) < 2.0


def test_normalizer_no_nans():
    X = np.random.default_rng(1).normal(0, 1, (100, 4))
    Z = PersonalNormalizer(window=14).transform(X)
    assert not np.isnan(Z).any()
    assert Z.shape == X.shape


# ----------------------------------------------------------------- imputation #
def test_impute_missing_fills_gaps():
    x = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    filled = impute_missing(x)
    assert not np.isnan(filled).any()
    assert filled[1] == pytest.approx(2.0)
    assert filled[3] == pytest.approx(4.0)


# ------------------------------------------------------------------------ HMM #
def test_hmm_predict_proba_is_distribution():
    sig, _ = generate_subject(n_days=100, seed=3)
    X = stack_features(sig)
    hmm = GaussianHMM(n_states=4, n_iter=20).fit(X)
    proba = hmm.predict_proba(X)
    assert proba.shape == (100, 4)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert (proba >= 0).all()


def test_hmm_likelihood_increases():
    sig, _ = generate_subject(n_days=120, seed=4)
    X = stack_features(sig)
    hmm = GaussianHMM(n_states=4, n_iter=30).fit(X)
    ll = hmm.log_likelihood_
    # EM must be monotonically non-decreasing (allow tiny numerical slack)
    assert all(ll[i + 1] >= ll[i] - 1e-4 for i in range(len(ll) - 1))


def test_viterbi_path_valid():
    sig, _ = generate_subject(n_days=80, seed=5)
    X = stack_features(sig)
    hmm = GaussianHMM(n_states=4, n_iter=20).fit(X)
    path = hmm.viterbi(X)
    assert path.shape == (80,)
    assert set(np.unique(path)).issubset({0, 1, 2, 3})


def test_hmm_recovers_structure_better_than_chance():
    """On synthetic data with real latent phases, Viterbi should correlate with
    the true phase far better than a random labelling (via adjusted mutual info-
    like agreement measured through best-permutation accuracy)."""
    sig, true_phase = generate_subject(n_days=200, seed=6, stickiness=0.88)
    X = stack_features(sig)
    hmm = GaussianHMM(n_states=4, n_iter=50).fit(X)
    pred = hmm.viterbi(X)
    # best label permutation accuracy
    from itertools import permutations

    best = 0.0
    for perm in permutations(range(4)):
        mapped = np.array([perm[p] for p in pred])
        best = max(best, (mapped == true_phase).mean())
    assert best > 0.35  # chance = 0.25; structure must be recovered above that


# -------------------------------------------------------------------- Bayes #
def test_bayes_predict_shape_and_uncertainty():
    sig, _ = generate_subject(n_days=120, seed=7)
    X = stack_features(sig)
    y = build_recovery_target(sig)
    model = BayesianRecoveryModel().fit(X, y)
    mean, std = model.predict(X, return_std=True)
    assert mean.shape == (120,)
    assert (std > 0).all()  # uncertainty must be strictly positive everywhere


def test_bayes_credible_interval_contains_mean():
    sig, _ = generate_subject(n_days=100, seed=8)
    X = stack_features(sig)
    y = build_recovery_target(sig)
    model = BayesianRecoveryModel().fit(X, y)
    lo, hi = model.credible_interval(X)
    mean = model.predict(X, return_std=False)
    assert (lo <= mean).all() and (mean <= hi).all()


# ---------------------------------------------------------------- pipeline #
def test_pipeline_end_to_end():
    sig, _ = generate_subject(n_days=120, seed=9)
    pipe = StateEstimationPipeline().fit(sig)
    est = pipe.estimate()
    assert len(est) == 120
    d0 = est[0]
    assert abs(sum(d0.phase_probs.values()) - 1.0) < 1e-6
    assert 0 <= d0.recovery_mean <= 100
    assert d0.recovery_lo <= d0.recovery_mean <= d0.recovery_hi
