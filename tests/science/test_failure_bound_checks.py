# SPDX-License-Identifier: Apache-2.0
"""Check C1937: coverage of the one-sided Clopper-Pearson bound of the generation failure counter
(docs/proofs/sec_v79_score.tex, Prop. 1937), exactly over the binomial law for a grid of rates and sizes.

    pytest -m science tests/science/test_failure_bound_checks.py
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binom

from bench import failures as F

pytestmark = [pytest.mark.science]


def test_c1937_bound_covers_at_95_percent_and_rule_of_three():
    for n in (10, 50, 300, 1000, 3000):
        ub = np.array([F.upper_bound(x, n) for x in range(n + 1)])
        assert np.all(np.diff(ub) >= -1e-12)                                    # (e) monotone in failures
        for p in np.concatenate([np.geomspace(1e-5, 0.5, 40), [0.001, 0.01]]):
            cover = binom.pmf(np.arange(n + 1), n, p)[p <= ub + 1e-15].sum()
            assert cover >= 0.95 - 1e-9, (n, p, cover)                          # (a)
    assert F.upper_bound(0, 2995) < 1e-3 <= F.upper_bound(0, 2994)              # (b)
