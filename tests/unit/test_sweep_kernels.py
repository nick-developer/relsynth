# SPDX-License-Identifier: Apache-2.0
"""The segment sweep's attribute log-likelihood is bit-identical to the plain numpy expressions it
replaces (in-place Gaussian terms, categorical terms gathered from a V x K copy), so the 2.3
reproduction path (streams: sequential, runtime.executor: none) keeps its output byte for byte."""
import numpy as np

from relsynth import kernels
from relsynth.relational import Entity


def test_gauss_ll_is_the_numpy_expression_bit_for_bit():
    rng = np.random.default_rng(0)
    n, K, p = 3000, 17, 5
    X, mu = rng.normal(size=(n, p)), rng.normal(size=(K, p))
    s2 = rng.random((K, p)) + 0.1
    ref = rng.normal(size=(n, K))
    got = ref.copy()
    for j in range(p):
        a = -0.5 * np.log(2 * np.pi * s2[:, j])
        ref += a - 0.5 * (X[:, j][:, None] - mu[:, j]) ** 2 / s2[:, j]
    kernels.gauss_ll(got, X, mu, s2)
    assert np.array_equal(ref, got)


def test_categorical_terms_match_the_column_gather():
    rng = np.random.default_rng(1)
    n, K = 2500, 9
    e = Entity.__new__(Entity)
    e.n, e.K = n, K
    e.Xn = np.zeros((n, 0))
    e.ncat = [7, 3]
    e.Xc = np.stack([rng.integers(0, 7, n), rng.integers(0, 3, n)], 1)
    e.z = rng.integers(0, K, n)
    e.draw_attr_params(np.random.default_rng(2))
    ref = np.zeros((n - 100, K))
    for j in range(2):
        ref += e.theta[j][:, e.Xc[100:, j]].T
    assert np.array_equal(e.attr_loglik(100, n), ref)
