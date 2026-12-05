# SPDX-License-Identifier: Apache-2.0
"""Gaussian copula (relsynth.copula): vine parametrisation, truncated normals,
convergence diagnostics, and posterior recovery of a known correlation."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from relsynth import copula as K


def _random_corr(p, rng):
    A = rng.standard_normal((p, p + 2))
    S = A @ A.T
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


@pytest.mark.parametrize("p", [2, 3, 5])
def test_vine_chol_and_cpc_are_inverse(p):
    rng = np.random.default_rng(p)
    C = _random_corr(p, rng)
    L = K.vine_chol(K.chol_to_cpc(C), p)
    np.testing.assert_allclose(L @ L.T, C, atol=1e-9)
    np.testing.assert_allclose(L, np.linalg.cholesky(C), atol=1e-9)


def test_vine_chol_gives_a_correlation_matrix_for_any_cpcs():
    rng = np.random.default_rng(0)
    w = rng.uniform(-0.99, 0.99, 6)
    L = K.vine_chol(w, 4)
    C = L @ L.T
    np.testing.assert_allclose(np.diag(C), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(C).min() > 0
    # the first column of the vine holds the correlations with variable 0
    np.testing.assert_allclose(C[1:, 0], w[:3], atol=1e-12)


def test_chol_to_cpc_clips_extreme_partial_correlations():
    C = np.array([[1.0, 0.99999], [0.99999, 1.0]])
    assert K.chol_to_cpc(C).tolist() == [0.999]


def test_rtruncnorm_matches_the_truncated_law_on_both_tails():
    rng = np.random.default_rng(1)
    n = 40_000
    for lo, hi in [(-0.5, 1.0), (2.0, 4.0), (-4.0, -2.5), (1.5, np.inf), (-np.inf, -1.0)]:
        x = K.rtruncnorm(np.zeros(n), 1.0, np.full(n, lo), np.full(n, hi), rng)
        assert ((x >= lo) & (x <= hi)).all()
        ref = stats.truncnorm(lo, hi)
        assert stats.kstest(x, ref.cdf).pvalue > 1e-3
        assert x.mean() == pytest.approx(ref.mean(), abs=0.02)


def test_rtruncnorm_scales_and_shifts():
    rng = np.random.default_rng(2)
    n = 20_000
    x = K.rtruncnorm(np.full(n, 3.0), 2.0, np.full(n, 3.0), np.full(n, np.inf), rng)
    assert x.min() >= 3.0
    assert x.mean() == pytest.approx(3.0 + 2.0 * np.sqrt(2 / np.pi), abs=0.04)    # half-normal mean


def test_nearest_corr_repairs_an_indefinite_matrix():
    C = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert np.linalg.eigvalsh(C).min() < 0
    R = K.nearest_corr(C)
    np.testing.assert_allclose(np.diag(R), 1.0)
    np.testing.assert_allclose(R, R.T)
    assert np.linalg.eigvalsh(R).min() > 0
    good = _random_corr(3, np.random.default_rng(3))
    np.testing.assert_allclose(K.nearest_corr(good), good, atol=1e-6)


def test_split_rhat():
    rng = np.random.default_rng(4)
    assert np.isnan(K.split_rhat([1.0] * 7))
    assert K.split_rhat([2.0] * 20) == 1.0
    assert K.split_rhat(rng.standard_normal(4000)) == pytest.approx(1.0, abs=0.01)
    drift = np.r_[rng.standard_normal(500), 3 + rng.standard_normal(500)]
    assert K.split_rhat(drift) > 1.5
    # the formula: sqrt(((h-1)/h W + B/h) / W) with two halves
    x = np.array([0.0, 1, 2, 3, 10, 11, 12, 13])
    h = 4
    W = np.mean([np.var(x[:4], ddof=1), np.var(x[4:], ddof=1)])
    B = h * np.var([x[:4].mean(), x[4:].mean()], ddof=1)
    assert K.split_rhat(x) == pytest.approx(np.sqrt(((h - 1) / h * W + B / h) / W))


def test_batch_mcse():
    rng = np.random.default_rng(5)
    assert np.isnan(K.batch_mcse([1.0])) and np.isnan(K.batch_mcse([]))
    x = rng.standard_normal(10_000)
    assert K.batch_mcse(x) == pytest.approx(1 / np.sqrt(len(x)), rel=0.25)
    # positively autocorrelated chain: larger standard error than iid
    ar = np.zeros(10_000)
    for i in range(1, len(ar)):
        ar[i] = 0.9 * ar[i - 1] + rng.standard_normal()
    assert K.batch_mcse(ar) > 3 * K.batch_mcse(rng.standard_normal(10_000) * ar.std())
    # exact batch means: 4 batches of 2 for 8 draws (b = floor(sqrt 8) = 2)
    y = np.arange(8.0)
    m = y.reshape(4, 2).mean(1)
    assert K.batch_mcse(y) == pytest.approx(np.sqrt(2 * m.var(ddof=1) / 8))


def test_chain_converged():
    rng = np.random.default_rng(6)
    C = np.array([[1.0, 0.5], [0.5, 1.0]])
    assert K.chain_converged([C] * 5, [0.0] * 5, 1.05) == (True, {})
    good = [C + np.array([[0, e], [e, 0]]) for e in 0.01 * rng.standard_normal(200)]
    ok, det = K.chain_converged(good, [np.log(np.linalg.det(c)) for c in good], 1.05)
    assert ok and det["unconverged_entries"] == 0
    bad = [C + np.array([[0, e], [e, 0]]) for e in np.r_[np.full(100, -0.3), np.full(100, 0.3)] + 0.01 * rng.standard_normal(200)]
    ok, det = K.chain_converged(bad, [np.log(np.linalg.det(c)) for c in bad], 1.05)
    assert not ok and det["unconverged_pairs"] == [[0, 1]]


def _latent_bins(X, edges):
    """Bin bounds on the normal-score scale for each column (ordinal coarsening)."""
    lo = np.empty_like(X)
    hi = np.empty_like(X)
    for j in range(X.shape[1]):
        e = np.r_[-np.inf, edges, np.inf]
        k = np.searchsorted(edges, X[:, j])
        lo[:, j], hi[:, j] = e[k], e[k + 1]
    return lo, hi


@pytest.mark.parametrize("mode", ["bayes", "rank"])
def test_copula_recovers_a_known_correlation_from_coarsened_data(mode):
    rng = np.random.default_rng(7)
    R = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    X = rng.multivariate_normal(np.zeros(3), R, size=1500)
    lo, hi = _latent_bins(X, np.array([-1.0, -0.3, 0.3, 1.0]))
    cop = K.GaussianCopula(3)
    cop.fit(lo, hi, rng, iters=150, burn_in=50, mode=mode)
    M = cop.mean()
    assert np.abs(M - R).max() < 0.08
    # draws, the fixed per-dataset matrix and samples
    cop.set_current(rng, mode="mean")
    np.testing.assert_allclose(cop.draw(rng), M)
    Z = cop.sample(20_000, rng)
    np.testing.assert_allclose(np.corrcoef(Z.T), M, atol=0.03)
    # conditional draws given column 0 keep the regression on it
    za = rng.standard_normal((20_000, 1))
    zr = cop.sample_conditional(za, [0], [1, 2], rng)
    np.testing.assert_allclose([np.corrcoef(za[:, 0], zr[:, k])[0, 1] for k in range(2)], M[0, 1:], atol=0.03)


def _points(Z, half=1e-6):
    """Latent values known up to +-half: the likelihood is that of observed Z."""
    return Z - half, Z + half


def test_bayes_posterior_of_one_correlation_matches_quadrature():
    """p = 2: the vine prior is LKJ(eta), i.e. (1 - r^2)^(eta - 1) on r, and the
    Gaussian likelihood of n observed rows depends on Z only through Z'Z.  The
    chain's posterior mean must match the posterior mean by quadrature, which pins
    the prior's shape, the Jacobian of r = tanh(y) and the log-posterior."""
    rng = np.random.default_rng(11)
    Z = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=6)
    S = Z.T @ Z
    r = np.linspace(-0.9999, 0.9999, 40001)
    eta, n = 2.0, len(Z)
    det = 1 - r ** 2
    quad = -0.5 * n * np.log(det) - 0.5 * (S[0, 0] + S[1, 1] - 2 * r * S[0, 1]) / det + (eta - 1) * np.log(det)
    w = np.exp(quad - quad.max())
    want = float((r * w).sum() / w.sum())
    lo, hi = _points(Z)
    cop = K.GaussianCopula(2).fit(lo, hi, rng, eta=eta, iters=4000, burn_in=500)
    got = float(np.mean([D[0, 1] for D in cop.draws]))
    assert abs(got - want) < 0.04, (got, want)


def test_fit_info_reports_the_chain_and_its_convergence():
    rng = np.random.default_rng(3)
    Z = rng.multivariate_normal(np.zeros(3), np.eye(3) * 0.5 + 0.5, size=200)
    lo, hi = _latent_bins(Z, np.array([-0.5, 0.0, 0.5]))
    cop = K.GaussianCopula(3).fit(lo, hi, rng, iters=60, burn_in=30, mh_steps=10)
    info = cop.info
    assert info["mode"] == "bayes" and info["n"] == 200 and info["p"] == 3
    assert info["kept_draws"] == len(cop.draws) == 30 and info["iterations"] == 60
    assert 0 < info["mh_acceptance"] < 1
    assert info["posterior_sd_max"] > 0
    ok, diag = K.chain_converged(cop.draws, [np.linalg.slogdet(D)[1] for D in cop.draws], 1.1)
    assert info["converged"] is bool(ok) and info["unconverged_entries"] == diag["unconverged_entries"]


def test_run_length_extension_stops_once_r_hat_passes():
    """Fewer kept draws than MCSE_MIN_DRAWS: only the R-hat branch can stop the
    chain, so an easy target stops long before max_iters."""
    rng = np.random.default_rng(5)
    Z = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], size=300)
    lo, hi = _latent_bins(Z, np.array([-0.5, 0.0, 0.5]))
    cop = K.GaussianCopula(2).fit(lo, hi, rng, iters=60, burn_in=30, max_iters=200)
    assert cop.info["converged"] and cop.info["iterations"] < 200


def test_small_and_uninformative_samples():
    rng = np.random.default_rng(2)
    Z = rng.standard_normal((3, 2))
    lo, hi = _points(Z)
    assert K.GaussianCopula(2).fit(lo[:2], hi[:2], rng).info["mode"] == "trivial"          # n < 3
    assert K.GaussianCopula(2).fit(lo, hi, rng, iters=20, burn_in=10).info["mode"] == "bayes"  # n = 3 is enough
    # a column with one bin is kept independent, and the others still get a chain
    Z = rng.multivariate_normal(np.zeros(2), [[1, 0.5], [0.5, 1]], size=100)
    lo, hi = _latent_bins(Z, np.array([-0.5, 0.5]))
    lo3 = np.column_stack([lo, np.full(100, -np.inf)])
    hi3 = np.column_stack([hi, np.full(100, np.inf)])
    cop = K.GaussianCopula(3).fit(lo3, hi3, rng, iters=20, burn_in=10)
    assert cop.info["mode"] == "bayes" and cop.info["dropped_constant"] == 1 and cop.info["p"] == 3
    assert all(D[2, :2].tolist() == [0, 0] and D.shape == (3, 3) for D in cop.draws)
    one = K.GaussianCopula(2).fit(lo3[:, [0, 2]], hi3[:, [0, 2]], rng)
    assert one.info["mode"] == "trivial" and one.info["dropped_constant"] == 1
    assert all(np.array_equal(D, np.eye(2)) for D in one.draws)


def test_a_column_censored_on_one_side_still_informs_the_copula():
    """Lower bounds all -inf but upper bounds that vary (a left-censored column)
    carry information: the column stays in the chain."""
    rng = np.random.default_rng(4)
    Z = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=150)
    lo, hi = _latent_bins(Z, np.array([-0.5, 0.0, 0.5]))
    lo[:, 1] = -np.inf
    hi[:, 1] = np.round(Z[:, 1], 1) + 0.05
    cop = K.GaussianCopula(2).fit(lo, hi, rng, iters=30, burn_in=10)
    assert "dropped_constant" not in cop.info and cop.info["mode"] == "bayes"


def test_min_dependence_rows_keeps_columns_with_enough_or_a_large_share_of_rare_rows():
    rng = np.random.default_rng(6)
    n = 300
    Z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=n)
    lo, hi = _latent_bins(Z, np.array([-0.5, 0.5]))

    def rare_column(k):
        lo2, hi2 = lo.copy(), hi.copy()
        lo2[:, 1], hi2[:, 1] = -np.inf, 0.0
        lo2[:k, 1], hi2[:k, 1] = 0.0, np.inf
        return lo2, hi2

    few = K.GaussianCopula(2).fit(*rare_column(2), rng, iters=20, burn_in=10, min_dep_rows=5)
    assert few.info.get("dropped_constant") == 1                    # 2 < 5 rows and <= 1% of 300
    share = K.GaussianCopula(2).fit(*rare_column(4), rng, iters=20, burn_in=10, min_dep_rows=5)
    assert "dropped_constant" not in share.info                      # 4 < 5 rows, but more than 1% of 300
    enough = K.GaussianCopula(2).fit(*rare_column(6), rng, iters=20, burn_in=10, min_dep_rows=5)
    assert "dropped_constant" not in enough.info
