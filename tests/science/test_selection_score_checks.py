# SPDX-License-Identifier: Apache-2.0
"""Checks C1935-C1936: per-table trial selection with the combination check and the auto rules
(docs/proofs/sec_v79_score.tex, Props. 1935-1936), on random score tables and traits with fixed seeds.

    pytest -m science tests/science/test_selection_score_checks.py
"""
from __future__ import annotations

import numpy as np
import pytest

from relsynth.generators import selection as S

pytestmark = [pytest.mark.science]

N = 400
GENS = ["copula", "independent", "cart"]


def _spec(n_tables):
    cols = {"x": {"type": "numeric"}, "c": {"type": "categorical"}}
    return {"synthesis": {"seed": 7, "generator": "copula",
                          "generator_selection": {"mode": "trial", "seeds": 1, "candidates": GENS}},
            "tables": {f"t{i}": {"columns": dict(cols)} for i in range(n_tables)}, "relationships": []}


def test_c1935_release_never_worse_than_the_best_single_candidate(monkeypatch):
    rng = np.random.default_rng(1935)
    for _ in range(N):
        k = int(rng.integers(1, 5))
        spec = _spec(k)
        tabs = list(spec["tables"])
        # the score tables of this case: per candidate, per table and whole; and one per combination
        per = {g: {t: (int(rng.integers(0, 2)), float(rng.uniform(40, 100))) for t in tabs} for g in GENS}
        whole = {g: (int(rng.integers(0, 3)), float(rng.uniform(40, 100))) for g in GENS}
        mixes: dict = {}

        def fake_score(sp, real, stats, seeds, fse, tables=(), per=per, whole=whole, mixes=mixes):
            gens = {t: T.get("generator") for t, T in sp["tables"].items()}
            used = set(gens.values()) - {None}
            if len(used) == 1:
                g = used.pop()
                p, q = whole[g]
                return {"score": q, "privacy_failed": p, "failed": 0,
                        "per_table": {t: {"score": per[g][t][1], "privacy_failed": per[g][t][0]} for t in tables}}
            key = tuple(sorted(gens.items()))
            mixes.setdefault(key, (int(rng.integers(0, 3)), float(rng.uniform(40, 100))))
            p, q = mixes[key]
            return {"score": q, "privacy_failed": p, "failed": 0, "per_table": {}}
        monkeypatch.setattr(S, "_compatible", lambda spec, t, names, pushed: list(names))
        monkeypatch.setattr(S, "_score", fake_score)
        monkeypatch.setattr(S, "auto", lambda *a, **k: S.Selection("auto"))
        sel = S.trial(spec, None, fit_sample_evaluate=lambda *a: {})
        order = {g: i for i, g in enumerate(GENS)}
        best = min(GENS, key=lambda g: (whole[g][0], -whole[g][1], g != "copula", order[g]))
        used = set(sel.chosen.values())
        if len(used) == 1:
            got = whole[used.pop()]
        else:
            got = mixes[tuple(sorted(sel.chosen.items()))]
        assert (got[0], -got[1]) <= (whole[best][0], -whole[best][1])          # (a)
        assert set(sel.chosen) == set(tabs)
        if sel.combined:                                                      # a mixed choice was scored once
            assert sel.combined["kept"] == (len(set(sel.chosen.values())) > 1)


def test_c1936_auto_rules_deterministic_and_privacy_first():
    rng = np.random.default_rng(1936)
    allowed_sets = [["copula", "cart", "tvae", "ctvae", "ddpm"], ["cart", "tvae"], ["copula"], ["ctvae", "copula"]]
    for _ in range(N * 5):
        k_num, k_cat = int(rng.integers(0, 6)), int(rng.integers(0, 6))
        if k_num + k_cat == 0:
            k_num = 1
        cols = {**{f"n{i}": {"type": "numeric"} for i in range(k_num)},
                **{f"c{i}": {"type": "categorical"} for i in range(k_cat)}}
        spec = {"synthesis": {"generator": "copula"}, "tables": {"t": {"columns": cols}}}
        n = int(10 ** rng.uniform(1, 6))
        fam = bool(rng.random() < 0.5)
        traits = {"rows": n, "family": fam, "families": int(rng.integers(0, 2000)) if fam else 0,
                  "family_mean": float(rng.uniform(0, 6)) if fam else 0.0, "ordered": bool(rng.random() < 0.5),
                  "rare_share": float(rng.uniform(0, 0.2))}
        avail = allowed_sets[int(rng.integers(len(allowed_sets)))]
        dev = (lambda name: "cuda") if rng.random() < 0.3 else None
        a = S.auto_rule(spec, "t", n, avail, dev, traits=traits)
        assert a == S.auto_rule(spec, "t", n, avail, dev, traits=dict(traits))   # (a) deterministic
        assert a[0] in avail
        if "copula" in avail and (n < S.SMALL_ROWS or traits["rare_share"] >= S.RARE_SHARE):
            assert a[0] == "copula"                                               # (c) privacy first
        if a[0] == "ctvae":
            assert fam and traits["families"] >= S.FAMILY_MIN_FAMILIES and traits["family_mean"] >= S.FAMILY_MIN_MEAN
