# SPDX-License-Identifier: Apache-2.0
"""Generator selection (synthesis.generator_selection, relsynth.generators.selection): off by
default, auto rules on table traits, trial ranking (privacy first, then the scorecard share),
the user's per-table choice kept, refusal in differential privacy mode, and the decision record."""
from __future__ import annotations

import copy

import pytest

from relsynth.generators import selection as S
from relsynth.pipeline import execute
from relsynth.spec import SpecError, load_spec

from conftest import write_scenario


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    d = tmp_path_factory.mktemp("shop")
    spec = write_scenario("S9_small_shop", {"kind": "csv", "path": str(d / "src")})
    spec["target"] = {"kind": "csv", "path": str(d / "out")}
    return spec


def _sel(spec, **kw):
    s = copy.deepcopy(spec)
    s.setdefault("synthesis", {})["generator_selection"] = kw
    return s


def test_off_is_the_default_and_changes_nothing(shop):
    spec = load_spec(shop)
    assert spec["synthesis"]["generator_selection"] == {"mode": "off", "seeds": 1, "candidates": None}
    assert S.select(spec, None) is None
    r = execute(spec, write=False, privacy=False)
    assert "generator_selection" not in r.bundle and not r.errors


@pytest.mark.parametrize("raw, msg", [
    ({"mode": "best"}, "mode must be one of"),
    ({"mode": "trial", "seeds": 0}, "seeds must be an integer"),
    ({"mode": "trial", "seeds": 11}, "seeds must be an integer"),
    ({"mode": "trial", "candidates": []}, "non-empty list"),
    ({"mode": "trial", "candidates": ["nope"]}, "unknown generator"),
    ({"mode": "auto", "extra": 1}, "unknown key"),
])
def test_bad_settings_are_refused(shop, raw, msg):
    with pytest.raises(SpecError, match=msg):
        load_spec(_sel(shop, **raw))


def test_a_selection_block_that_is_not_a_mapping_is_a_spec_error(shop):
    s = copy.deepcopy(shop)
    s.setdefault("synthesis", {})["generator_selection"] = "trial"
    with pytest.raises(SpecError, match="must be a mapping"):
        load_spec(s)


def test_an_unquoted_off_reads_as_off(shop):
    s = load_spec(_sel(shop, mode=False))          # YAML 1.1: mode: off  ->  False
    assert S.config(s)["mode"] == "off"


def test_refused_in_differential_privacy_mode(shop):
    s = _sel(shop, mode="auto")
    s["synthesis"]["privacy"] = {"dp": {"epsilon": 1.0}}
    with pytest.raises(SpecError, match="not covered by the privacy budget"):
        load_spec(s)


def _table(cols):
    return {"tables": {"t": {"columns": {f"c{i}": {"type": k} for i, k in enumerate(cols)}}}}


@pytest.mark.parametrize("n, cols, available, gpu, want", [
    (500, ["categorical"] * 4, ["copula", "cart", "tvae", "ddpm"], True, "copula"),     # small: parametric
    (80_000, ["float"] * 4, ["copula", "cart", "tvae", "ddpm"], True, "ddpm"),        # large with a GPU
    (80_000, ["float"] * 4, ["copula", "cart", "tvae", "ddpm"], False, "tvae"),       # no GPU: no diffusion
    (5_000, ["categorical", "boolean", "float"], ["copula", "cart"], False, "cart"),  # categorical-heavy
    (5_000, ["float", "float", "categorical"], ["copula", "cart"], False, "copula"),  # mostly numeric
    (50_000, ["float"] * 3, ["copula", "cart"], False, "copula"),                     # neural not installed
    (500, ["float"], ["cart"], False, "cart"),                                        # rule's choice unusable
])
def test_auto_rules(n, cols, available, gpu, want):
    name, why = S.auto_rule(_table(cols), "t", n, available, lambda g: "cuda:0" if gpu and g == "ddpm" else "cpu")
    assert name == want and why


def test_auto_keeps_the_users_choice_and_skips_copied_tables(shop):
    s = load_spec(_sel(shop, mode="auto"))
    s["tables"]["invoice"]["generator"] = "independent"
    tables = S.selectable(s)
    assert "invoice" not in tables and tables
    assert all(s["tables"][t].get("mode") != "copy" for t in tables)
    r = execute(s, write=False, privacy=False)
    sel = r.bundle["generator_selection"]
    assert sel["mode"] == "auto" and set(sel["chosen"]) == set(tables) and set(sel["reasons"]) == set(tables)
    assert r.spec["tables"]["invoice"]["generator"] == "independent"
    assert all(r.spec["tables"][t]["generator"] == g for t, g in sel["chosen"].items())


def _fake_report(scores):
    """fit_sample_evaluate stub: the scorecard of each generator from `scores` {name: (passed, total, privacy
    fails)}: `passed` passing and `total - passed` failing database-level items (no table), so every table
    scores the generator's share; a mixed choice scores as its first generator in `scores`' order."""
    def fse(spec, real, stats):
        used = {T.get("generator") for T in spec["tables"].values()} - {None}
        name = next(n for n in scores if n in used)
        passed, total, priv = scores[name]
        items = ([{"metric": "dcr_ratio", "pass": False}] * priv + [{"metric": "marginal_ks", "pass": True}] * passed
                 + [{"metric": "marginal_ks", "pass": False}] * (total - passed))
        return {"scorecard": {"passed": passed, "total": total, "items": items}}
    return fse


def test_trial_ranks_privacy_first_then_fidelity(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "independent", "cart"]))
    sel = S.trial(s, None, fit_sample_evaluate=_fake_report({"copula": (80, 100, 0), "independent": (60, 100, 0),
                                                              "cart": (95, 100, 1)}))
    assert set(sel.chosen.values()) == {"copula"}                       # cart scores higher but leaks
    assert [c["generator"] for c in sel.candidates] == ["copula", "independent", "cart"]
    sel = S.trial(s, None, fit_sample_evaluate=_fake_report({"copula": (80, 100, 0), "independent": (60, 100, 0),
                                                              "cart": (95, 100, 0)}))
    assert set(sel.chosen.values()) == {"cart"}


def test_trial_ties_go_to_the_specs_own_generator(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["cart", "copula"]))
    sel = S.trial(s, None, fit_sample_evaluate=_fake_report({"copula": (90, 100, 0), "cart": (90, 100, 0)}))
    assert set(sel.chosen.values()) == {"copula"}


def test_trial_scores_each_seed_on_its_own_stream(shop):
    s = load_spec(_sel(shop, mode="trial", seeds=3, candidates=["copula"]))
    seen = []

    def fse(spec, real, stats):
        seen.append(spec["synthesis"]["seed"])
        return {"scorecard": {"passed": 1, "total": 1, "items": []}}
    S.trial(s, None, fit_sample_evaluate=fse)
    base = s["synthesis"]["seed"]
    assert seen == [base, base + 1, base + 2]


def test_trial_records_failing_candidates_and_keeps_going(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))

    def fse(spec, real, stats):
        if any(T.get("generator") == "cart" for T in spec["tables"].values()):
            raise RuntimeError("boom")
        return {"scorecard": {"passed": 1, "total": 1, "items": []}}
    sel = S.trial(s, None, fit_sample_evaluate=fse)
    assert set(sel.chosen.values()) == {"copula"}
    assert any(c["generator"] == "cart" and "boom" in c["error"] for c in sel.candidates)


def test_trial_end_to_end_is_paired_with_the_release(shop):
    """The chosen candidate's trial draw uses the release's seed, so its score is the release's score."""
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "independent"]))
    r = execute(s, write=False, privacy=True)            # the trial always scores with the privacy items
    sel = r.bundle["generator_selection"]
    from relsynth.quality.score import from_scorecard
    if sel.get("combined", {}).get("kept"):
        best = sel["combined"]
    else:
        best = [c for c in sel["candidates"] if c["generator"] == next(iter(sel["chosen"].values()))][0]
    assert best["score"] == pytest.approx(from_scorecard(r.report)["overall"], abs=1e-3)
    assert {c["generator"] for c in sel["candidates"]} == {"copula", "independent"}


def test_auto_keeps_the_specs_generator_when_nothing_allowed_fits():
    name, why = S.auto_rule(_table(["float"]), "t", 5_000, [])
    assert name is None and "kept" in why
    spec = _table(["float"])
    spec["synthesis"] = {"generator": "cart"}
    assert S.auto_rule(spec, "t", 500, ["independent", "cart"])[0] == "cart"   # copula not allowed: the spec's


def test_trial_tries_a_candidate_on_the_tables_it_can_model(shop, monkeypatch):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))
    tables = S.selectable(s)
    assert len(tables) >= 2
    only = tables[0]
    real = S._compatible

    def compatible(spec, t, names, pushed):
        return [n for n in real(spec, t, names, pushed) if n != "cart" or t == only]
    monkeypatch.setattr(S, "_compatible", compatible)
    sel = S.trial(s, None, fit_sample_evaluate=_fake_report({"cart": (95, 100, 0), "copula": (80, 100, 0)}))
    assert sel.chosen[only] == "cart"                                    # per table: cart where it can model
    assert all(sel.chosen[t] == "copula" for t in tables if t != only)  # the others: the best that can
    assert sel.combined["kept"] is True and sel.combined["chosen"] == sel.chosen
    assert next(c for c in sel.candidates if c["generator"] == "cart")["tables"] == [only]


def test_trial_gives_an_empty_scorecard_no_credit(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "independent"]))

    def fse(spec, real, stats):
        if any(T.get("generator") == "independent" for T in spec["tables"].values()):
            return {"scorecard": {"passed": None, "total": 0, "items": []}}
        return {"scorecard": {"passed": 5, "total": 10, "items": []}}
    sel = S.trial(s, None, fit_sample_evaluate=fse)
    assert set(sel.chosen.values()) == {"copula"}


def test_trial_scores_privacy_even_when_the_run_skips_it(shop, monkeypatch):
    import importlib
    E = importlib.import_module("relsynth.evaluate")       # the module (the package exports a function too)
    seen, real = [], E.evaluate

    def spy(*a, **kw):
        seen.append(kw.get("privacy"))
        return real(*a, **kw)
    monkeypatch.setattr(E, "evaluate", spy)
    s = load_spec(_sel(shop, mode="trial", candidates=["independent"]))
    spec, sel = S.apply(s, *_load(s))
    assert seen and all(p is True for p in seen) and sel.chosen


def _load(spec):
    from relsynth.pushdown import load_for_fit
    fd = load_for_fit(spec)
    return fd.tables, fd.stats


def test_every_fit_path_applies_the_selection(shop):
    import relsynth
    s = load_spec(_sel(shop, mode="auto"))
    m = relsynth.fit(s)
    tables = S.selectable(s)
    assert tables and all(m.spec["tables"][t].get("generator") for t in tables)


# ----------------------------------------------------------------------------- 2.4: traits, new auto rules, per-table trial
def _traits(**kw):
    return {"rows": 5_000, "categorical": 0.0, "family": False, "families": 0, "family_mean": 0.0,
            "family_max": 0, "ordered": False, "rare_share": 0.0, **kw}


ALL = ["copula", "cart", "tvae", "ddpm", "ctvae"]


@pytest.mark.parametrize("traits, available, want", [
    (_traits(family=True, families=300, family_mean=2.0), ALL, "ctvae"),               # at both thresholds
    (_traits(family=True, families=299, family_mean=5.0), ALL, "copula"),              # too few families
    (_traits(family=True, families=5000, family_mean=1.9), ALL, "copula"),             # families of ~one row
    (_traits(family=True, families=5000, family_mean=4.0), ["copula", "cart"], "copula"),   # ctvae not installed
    (_traits(family=False, families=5000, family_mean=4.0), ALL, "copula"),            # not a fact
    (_traits(family=True, families=5000, family_mean=4.0, rare_share=0.05), ALL, "copula"),  # rare beats ctvae
    (_traits(rare_share=0.049), ALL, "copula"),                                         # below the rare cut
])
def test_auto_rules_24(traits, available, want):
    name, why = S.auto_rule(_table(["float"] * 3), "t", traits["rows"], available, traits=traits)
    assert name == want and why


def test_rare_rule_overrides_cart_and_neural():
    t = _traits(rows=60_000, rare_share=0.2)
    assert S.auto_rule(_table(["categorical"] * 3), "t", 60_000, ALL, lambda g: "cuda:0", traits=t)[0] == "copula"
    t = _traits(rows=60_000, rare_share=0.0)
    assert S.auto_rule(_table(["categorical"] * 3), "t", 60_000, ALL, lambda g: "cpu", traits=t)[0] == "cart"


def test_small_rule_still_first():
    t = _traits(rows=500, family=True, families=400, family_mean=3.0)
    assert S.auto_rule(_table(["float"]), "t", 500, ALL, traits=t)[0] == "copula"


def test_table_traits_on_a_fact_and_rare_levels():
    import pandas as pd
    spec = {"tables": {"a": {"role": "entity", "columns": {"k": {"type": "id"}, "c": {"type": "categorical"}}},
                       "f": {"role": "fact", "fact": {"anchor": "a", "time_column": "d"},
                             "columns": {"a_id": {"type": "id"}, "x": {"type": "float"},
                                         "c": {"type": "categorical"}}}},
            "relationships": [{"child": "f", "child_key": "a_id", "parent": "a", "parent_key": "k"}]}
    real = {"a": pd.DataFrame({"k": range(4), "c": ["u", "u", "u", "v"]}),
            "f": pd.DataFrame({"a_id": [0, 0, 0, 1, 1, 2, None], "x": range(7),
                               "c": ["p"] * 6 + ["q"]})}
    tr = S.table_traits(spec, "f", real)
    assert tr["family"] and tr["ordered"] and tr["families"] == 3 and tr["family_mean"] == 2.0
    assert tr["family_max"] == 3 and tr["rows"] == 7
    assert tr["rare_share"] == pytest.approx(1 / 7, abs=1e-4)   # "q" has 1 row of 7 (fewer than 5)
    ta = S.table_traits(spec, "a", real)
    assert not ta["family"] and ta["families"] == 0 and ta["categorical"] == 1.0


def test_table_traits_use_in_database_counts_for_pushed_tables():
    """A pushed table's frame is a sample: level and family counts come from the statistics (code review)."""
    import pandas as pd
    from relsynth.pushdown.stats import FrameStats
    spec = {"tables": {"a": {"role": "entity", "columns": {"k": {"type": "id"}}},
                       "f": {"role": "fact", "fact": {"anchor": "a"},
                             "columns": {"a_id": {"type": "id"}, "c": {"type": "categorical"}}}},
            "relationships": [{"child": "f", "child_key": "a_id", "parent": "a", "parent_key": "k"}]}
    full = pd.DataFrame({"a_id": [i // 10 for i in range(4000)], "c": [f"l{i % 40}" for i in range(4000)]})
    sample = full.sample(40, random_state=0).reset_index(drop=True)   # every level and family looks tiny
    tr_sample = S.table_traits(spec, "f", {"f": sample})
    assert tr_sample["rare_share"] == 1.0 and tr_sample["family_mean"] < 2
    tr = S.table_traits(spec, "f", {"f": sample}, {"f": FrameStats(full, "f")})
    assert tr["rows"] == 4000 and tr["rare_share"] == 0.0     # 40 levels of 100 rows
    assert tr["families"] == 400 and tr["family_mean"] == 10.0


def test_trial_breaks_a_zero_quick_score_tie_by_the_area_mean(shop):
    """An area at 0 for every candidate (a failed integrity item) makes every quick score 0; the arithmetic
    mean of the areas still ranks the candidates (code review; Prop. 1935)."""
    sc_good = [{"area": "x", "metric": "rows_removed_share", "pass": False, "value": 0.05, "limit": 0.01},
               {"area": "x.c", "metric": "marginal_ks", "pass": True, "value": 0.01, "limit": 0.1}]
    sc_bad = [{"area": "x", "metric": "rows_removed_share", "pass": False, "value": 0.05, "limit": 0.01},
              {"area": "x.c", "metric": "marginal_ks", "pass": False, "value": 0.9, "limit": 0.1}]
    (qg, _, mg), (qb, _, mb) = S._quick(sc_good), S._quick(sc_bad)
    assert qg == qb == 0.0 and mg > mb
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))

    def fse(spec, real, stats):
        g = next(T.get("generator") for T in spec["tables"].values() if T.get("generator"))
        items = sc_good if g == "cart" else sc_bad
        return {"scorecard": {"passed": 1, "total": 2, "items": [{**i, "area": ""} for i in items]}}
    sel = S.trial(s, None, fit_sample_evaluate=fse)
    assert set(sel.chosen.values()) == {"cart"}


def test_item_table_mapping():
    tabs = ["invoice", "invoice_line", "track"]
    assert S.item_table({"area": "invoice"}, tabs) == "invoice"
    assert S.item_table({"area": "invoice.total"}, tabs) == "invoice"
    assert S.item_table({"area": "invoice_line.joined:track_id.genre"}, tabs) == "invoice_line"
    assert S.item_table({"area": "invoice: total = sum(invoice_line)"}, tabs) == "invoice"
    assert S.item_table({"area": "invoices"}, tabs) is None and S.item_table({}, tabs) is None


def _per_table_report(scores):
    """Stub: {generator: {table: (passed, total, privacy fails)}}; each table's items carry its name."""
    def fse(spec, real, stats):
        items = []
        for t, T in spec["tables"].items():
            g = T.get("generator")
            if g in scores and t in scores[g]:
                p, n, pr = scores[g][t]
                items += [{"area": t, "metric": "dcr_ratio", "pass": False}] * pr
                items += [{"area": f"{t}.c", "metric": "marginal_ks", "pass": True}] * p
                items += [{"area": f"{t}.c", "metric": "marginal_ks", "pass": False}] * (n - p)
        return {"scorecard": {"passed": sum(i["pass"] for i in items), "total": len(items), "items": items}}
    return fse


def test_trial_chooses_per_table_privacy_first(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))
    t1, t2 = S.selectable(s)[:2]
    rest = {t: (9, 10, 0) for t in S.selectable(s) if t not in (t1, t2)}
    scores = {"copula": {t1: (9, 10, 0), t2: (5, 10, 0), **rest},
              "cart": {t1: (10, 10, 1), t2: (8, 10, 0), **rest}}      # cart leaks on t1, better on t2
    sel = S.trial(s, None, fit_sample_evaluate=_per_table_report(scores))
    assert sel.chosen[t1] == "copula" and sel.chosen[t2] == "cart"
    assert sel.combined is not None and sel.combined["kept"]
    c = next(r for r in sel.candidates if r["generator"] == "cart")
    assert c["per_table"][t1]["privacy_failed"] == 1 and c["per_table"][t2]["privacy_failed"] == 0


def test_trial_falls_back_when_the_combination_is_worse(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))
    t1, t2 = S.selectable(s)[:2]
    base = _per_table_report({"copula": {t1: (10, 10, 0), t2: (5, 10, 0)},
                              "cart": {t1: (6, 10, 0), t2: (10, 10, 0)}})

    def fse(spec, real, stats):
        gens = {T.get("generator") for T in spec["tables"].values()} - {None}
        if len(gens) > 1:                                            # the mix leaks (an interaction)
            return {"scorecard": {"passed": 0, "total": 1, "items": [{"area": t1, "metric": "dcr_ratio",
                                                                      "pass": False}]}}
        return base(spec, real, stats)
    sel = S.trial(s, None, fit_sample_evaluate=fse)
    assert sel.combined["kept"] is False and len(set(sel.chosen.values())) == 1
    assert "per-table choice scored below" in next(iter(sel.reasons.values()))


def test_trial_falls_back_when_one_generator_wins_every_table_but_not_the_whole(shop, monkeypatch):
    """Prop. 1935(a), uniform case: cart wins every table on its own items but scores below copula on the
    whole scorecard (the items of no table, or the score's non-linear mean): copula is released."""
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))
    tabs = S.selectable(s)

    def fake_score(spec, real, stats, seeds, fse, tables=()):
        g = next(T.get("generator") for T in spec["tables"].values() if T.get("generator"))
        whole, per = (90.0, 95.0) if g == "copula" else (80.0, 99.0)
        return {"score": whole, "privacy_failed": 0, "failed": 0,
                "per_table": {t: {"score": per, "privacy_failed": 0} for t in tables}}
    monkeypatch.setattr(S, "_score", fake_score)
    sel = S.trial(s, None, fit_sample_evaluate=lambda *a: {})
    assert set(sel.chosen.values()) == {"copula"} and set(sel.chosen) == set(tabs)
    assert "per-table choice scored below copula" in sel.reasons[tabs[0]]
    assert sel.combined is None                                         # no extra fit for the uniform case


def test_auto_records_traits(shop):
    s = load_spec(_sel(shop, mode="auto"))
    from relsynth.pushdown import load_for_fit
    fd = load_for_fit(s)
    sel = S.auto(s, fd.tables, fd.stats)
    assert set(sel.traits) == set(S.selectable(s)) and "traits" in sel.to_dict()


def test_trial_records_the_auto_choice(shop):
    s = load_spec(_sel(shop, mode="trial", candidates=["copula", "cart"]))
    sel = S.trial(s, None, fit_sample_evaluate=_fake_report({"copula": (80, 100, 0), "cart": (95, 100, 0)}))
    assert set(sel.auto) <= set(S.selectable(s)) and "auto" in sel.to_dict()


def test_bench_agreement_report(tmp_path):
    import json
    from bench.__main__ import agreement, agreement_table
    run = {"dataset": "d", "seed": 1, "generator_selection": {
        "mode": "trial", "chosen": {"a": "cart", "b": "copula"}, "auto": {"a": "copula", "b": "copula"},
        "candidates": [{"generator": "copula", "per_table": {"a": {"score": 90.0, "privacy_failed": 0},
                                                             "b": {"score": 95.0, "privacy_failed": 0}}},
                       {"generator": "cart", "per_table": {"a": {"score": 93.5, "privacy_failed": 0},
                                                           "b": {"score": 80.0, "privacy_failed": 1}}}]}}
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"runs": [run]}))
    a = agreement([p])
    assert a["tables"] == 2 and a["agree"] == 1 and a["max_gap"] == 3.5 and not a["privacy_worse"]
    assert a["mean_gap"] == 3.5 and a["privacy_unassessed"] == 0      # over the differing table only
    t = agreement_table([p])
    assert "1 of 2 tables agree" in t and "| d seed 1 | b | copula | copula | yes |" in t   # agreeing rows shown
    a2 = agreement([p], default="tvae")                                # the default was not a candidate
    assert a2["privacy_unassessed"] == 2 and not a2["privacy_worse"]
