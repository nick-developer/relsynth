# SPDX-License-Identifier: Apache-2.0
"""Checks C1930-C1934: the universal score and grade (docs/proofs/sec_v79_score.tex, Props. 1930-1934),
on many random check sets drawn with fixed seeds.

    pytest -m science tests/science/test_score_checks.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from relsynth.quality import score as S

pytestmark = [pytest.mark.science]

N = 2000


def _random_checks(rng, n=60):
    out = []
    metrics = ["w1_raw_sd", "js_distance", "hop_trend_gap", "dda_accuracy", "tstr_gap", "fk_integrity"]
    for i in range(n):
        m = metrics[rng.integers(len(metrics))]
        if m == "fk_integrity":
            ok = bool(rng.random() < 0.9)
            out.append({"id": f"{m}:{i}", "metric": m, "area": "integrity", "value": 1.0 if ok else 0.98,
                        "limit": 1.0, "pass": ok, "direction": "higher"})
            continue
        center = 0.5 if m == "dda_accuracy" else 0.0
        lim = center + float(rng.uniform(0.02, 0.2))
        v = center + float(rng.uniform(-0.05, 0.6)) if m == "tstr_gap" else center + float(rng.uniform(0, 0.5))
        out.append({"id": f"{m}:{i}", "metric": m, "area": "utility" if m == "tstr_gap" else "fidelity",
                    "value": v, "limit": lim, "pass": v <= lim, "direction": "lower"})
    return out


def test_c1930_check_score_bounds_iff_pass_monotone_scale_free():
    rng = np.random.default_rng(1930)
    for _ in range(N):
        lim = float(rng.uniform(0.01, 5))
        t1, t2 = sorted(rng.uniform(0, 20, 2))
        s1, s2 = S.check_score(t1, lim, passed=t1 <= lim), S.check_score(t2, lim, passed=t2 <= lim)
        assert 0 <= s2 <= s1 <= 1
        assert (s1 == 1) == (t1 <= lim)
        k = float(rng.uniform(0.1, 10))
        assert S.check_score(t2 * k, lim * k) == pytest.approx(S.check_score(t2, lim))
        c = 0.5
        lc = c + float(rng.uniform(0.01, 0.4))
        a = c + float(rng.uniform(0, 0.5))
        assert 0 <= S.check_score(a, lc, center=c) <= 1


def test_c1931_family_influence_bounded():
    rng = np.random.default_rng(1931)
    for _ in range(N // 4):
        fams = int(rng.integers(2, 8))
        entries = [(f"f{j}", float(rng.random())) for j in range(fams) for _ in range(int(rng.integers(1, 30)))]
        a0, fam = S.area_score(entries)
        m = int(rng.integers(1, 500))
        target = f"f{int(rng.integers(fams))}"
        a1, _ = S.area_score(entries + [(target, float(rng.random()))] * m)
        assert 0 <= a0 <= 100 and abs(a1 - a0) <= 100 / len(fam) + 1e-9


def test_c1932_geometric_mean_bounds_and_am_gm():
    rng = np.random.default_rng(1932)
    for _ in range(N):
        w = rng.dirichlet(np.ones(4))
        weights = dict(zip(S.AREAS, map(float, w)))
        areas = {a: float(rng.uniform(0, 100)) for a in S.AREAS}
        if rng.random() < 0.2:
            areas[S.AREAS[int(rng.integers(4))]] = None
        s, used = S.overall(areas, weights)
        vals = [areas[a] for a in used if used[a] > 0]
        assert min(vals) - 1e-9 <= s <= max(vals) + 1e-9
        assert s <= sum(used[a] * areas[a] for a in used) + 1e-9
        assert math.isclose(sum(used.values()), 1.0, abs_tol=1e-9)


def test_c1933_gates_always_cap_and_review_never_gates():
    rng = np.random.default_rng(1933)
    rank = S.GRADES.index
    for _ in range(N // 4):
        checks = _random_checks(rng)
        status = ["pass", "review", "fail"][int(rng.integers(3))]
        v = 0.55 if status == "pass" else 0.7
        quick = {"status": status, "checks": [{"attack": "domias", "metric": "auc", "value": v, "ci": [v - .1, v + .1],
                                               "limit": 0.65, "status": status}]}
        sc = S.compute(checks, quick_privacy=quick if rng.random() < 0.8 else None)
        g, g0 = sc["grade"], sc["band_grade"]
        assert rank(g) >= rank(g0)
        if sc["gate_flags"]["privacy_fail"]:
            assert rank(g) >= rank("D")
        if sc["gate_flags"]["integrity_fail"] or sc["gate_flags"]["privacy_missing"]:
            assert rank(g) >= rank("C")
        if status == "review" and sc["areas"]["privacy"] is not None:
            assert not sc["gate_flags"]["privacy_fail"]
        assert sc["explanation"]


def test_c1934_equal_weights_is_the_log_mean_of_the_sensitivity_scores():
    rng = np.random.default_rng(1934)
    for _ in range(N):
        areas = {a: float(rng.uniform(1, 100)) for a in S.AREAS}
        s, _ = S.overall(areas, S.DEFAULTS["weights"])
        alts = [S.overall(areas, {a: 0.4 if a == j else 0.2 for a in S.AREAS})[0] for j in S.AREAS]
        assert math.isclose(math.log(s), sum(map(math.log, alts)) / 4, rel_tol=1e-12, abs_tol=1e-12)
        assert min(alts) - 1e-9 <= s <= max(alts) + 1e-9
