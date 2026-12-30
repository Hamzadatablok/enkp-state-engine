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


# ======================================================================= v0.2 #
from scipy.special import logsumexp  # noqa: E402

from enkp_state import PHASES, interval_coverage, phase_agreement, smooth  # noqa: E402


def test_smooth_has_no_edge_bias():
    """Regression: zero-padded convolution pulled the first and the latest
    day ~33% toward zero, corrupting the 'today' estimate."""
    x = np.full(10, 50.0)
    assert np.allclose(smooth(x, 3), 50.0)
    assert np.allclose(smooth(x, 5), 50.0)


def test_smooth_ignores_nans():
    x = np.array([1.0, np.nan, 3.0, 4.0])
    out = smooth(x, 3)
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(2.0)
    assert not np.isnan(out).any()


def test_pipeline_latest_day_is_not_an_outlier():
    """With smoothing switched on, the last day's personal z-scores must stay
    in the normal range (it used to sit at about -3 on every signal)."""
    sig, _ = generate_subject(n_days=120, seed=7, stickiness=0.86)
    pipe = StateEstimationPipeline(smooth_window=3).fit(sig)
    assert np.abs(pipe._last_Z[-1]).max() < 2.5


def _naive_forward(h, X):
    logB = h._log_emission(X)
    logT = np.log(h.transmat_ + 1e-300)
    la = np.empty_like(logB)
    la[0] = np.log(h.startprob_ + 1e-300) + logB[0]
    for t in range(1, len(X)):
        for s in range(h.n_states):
            la[t, s] = logsumexp(la[t - 1] + logT[:, s]) + logB[t, s]
    return la


def test_vectorized_forward_matches_naive_loop():
    X = stack_features(generate_subject(n_days=60, seed=2)[0])
    h = GaussianHMM(n_states=4, n_iter=10).fit(X)
    assert np.allclose(h._forward(h._log_emission(X)), _naive_forward(h, X))


def test_filter_proba_is_causal_and_a_distribution():
    X = stack_features(generate_subject(n_days=80, seed=3)[0])
    h = GaussianHMM(n_states=4, n_iter=15).fit(X)
    f = h.filter_proba(X)
    assert np.allclose(f.sum(axis=1), 1.0)
    X2 = X.copy()
    X2[50:] += 10.0  # change the future only
    assert np.allclose(h.filter_proba(X2)[:50], f[:50])


def test_refit_resets_log_likelihood_history():
    X = stack_features(generate_subject(n_days=60, seed=4)[0])
    h = GaussianHMM(n_states=3, n_iter=5, tol=0)
    h.fit(X)
    h.fit(X)
    assert len(h.log_likelihood_) == 5


def test_n_init_never_worse_than_single_start():
    X = stack_features(generate_subject(n_days=100, seed=8)[0])
    one = GaussianHMM(n_states=4, n_iter=30, n_init=1).fit(X)
    many = GaussianHMM(n_states=4, n_iter=30, n_init=4).fit(X)
    assert many.log_likelihood_[-1] >= one.log_likelihood_[-1] - 1e-6


def test_diag_covariance_is_diagonal():
    X = stack_features(generate_subject(n_days=80, seed=5)[0])
    h = GaussianHMM(n_states=4, n_iter=10, covariance_type="diag").fit(X)
    for c in h.covars_:
        assert np.allclose(c, np.diag(np.diag(c)))


def test_phase_agreement_and_coverage():
    acc, conf = phase_agreement([0, 1, 2, 3], [0, 1, 2, 2])
    assert acc == pytest.approx(0.75)
    assert conf[3, 2] == 1 and conf.sum() == 4
    assert interval_coverage([1, 5], [0, 0], [2, 2]) == pytest.approx(0.5)


def test_pipeline_recovers_simulated_phases_above_chance():
    sig, true_phase = generate_subject(n_days=120, seed=7, stickiness=0.86)
    for mode, floor in [("rolling", 0.5), ("history", 0.8)]:
        est = StateEstimationPipeline(normalization=mode).fit(sig).estimate()
        pred = [PHASES.index(e.most_likely_phase) for e in est]
        acc, _ = phase_agreement(true_phase, pred)
        assert acc > floor, (mode, acc)


def test_live_probabilities_present():
    sig, _ = generate_subject(n_days=60, seed=1)
    d = StateEstimationPipeline().fit(sig).estimate()[-1]
    assert abs(sum(d.phase_probs_live.values()) - 1.0) < 1e-6


def test_bad_normalization_raises():
    with pytest.raises(ValueError):
        StateEstimationPipeline(normalization="nope")


def test_demo_cli_runs(tmp_path):
    from enkp_state.demo import main

    out = tmp_path / "demo.png"
    assert main(["--days", "60", "--out", str(out)]) == 0
    assert out.exists() and out.stat().st_size > 10_000


def test_streamlit_app_runs_without_errors():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    import os

    from streamlit.testing.v1 import AppTest

    path = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(path, default_timeout=180).run()
    assert not at.exception
    assert len(at.metric) == 4
