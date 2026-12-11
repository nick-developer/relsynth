# SPDX-License-Identifier: Apache-2.0
"""The universal score and grade (relsynth.quality.score; Props 1930-1934)."""
from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from relsynth.quality import score as S

AREAS = S.AREAS


def _chk(area, metric, value, limit, ok, direction="lower", cid=None):
    return {"id": cid or f"{metric}:{value}", "metric": metric, "area": area, "value": value, "limit": limit,
            "pass": ok, "direction": direction}


def _full():
    return [_chk("fidelity", "w1_raw_sd", 0.01, 0.05, True), _chk("fidelity", "js_distance", 0.1, 0.05, False),
            _chk("utility", "tstr_gap", 0.02, 0.05, True),
            _chk("integrity", "fk_integrity", 1.0, 1.0, True, "higher")]


PRIV = [{"metric": "dcr_ratio", "value": 0.9, "limit": 0.5, "pass": True, "direction": "higher"}]


# ----------------------------------------------------------------------------- check scores (Prop. 1930)
def test_check_score_mapping():
    assert S.check_score(0.01, 0.05) == 1.0                                       # within limit
    assert S.check_score(0.10, 0.05) == pytest.approx(0.5)                        # distance: L/T
    assert S.check_score(0.70, 0.60, center=0.5) == pytest.approx(0.5)            # centred: (L-c)/(T-c)
    assert S.check_score(-0.3, 0.05) == 1.0                                       # signed gap below limit
    assert S.check_score(0.25, 0.5, direction="higher") == pytest.approx(0.5)    # higher is better: T/L
    assert S.check_score(0.01, 0.0) == 0.0                                        # limit at the ideal: 1/0
    assert S.check_score(0.0, 0.0) == 1.0
    assert S.check_score(0.99, 1.0, direction="higher", identity=True, passed=False) == 0.0
    assert S.check_score(None, 0.05, passed=False) == 0.0                         # not evaluable
    assert S.check_score(0.04, 0.05, passed=False) == 0.0                         # failed for another reason
    assert S.check_score(9.0, 0.05, passed=True) == 1.0                           # its own verdict wins


@given(lim=st.floats(0.001, 10), t1=st.floats(0, 100), t2=st.floats(0, 100))
def test_check_score_bounded_and_monotone(lim, t1, t2):
    a, b = sorted((t1, t2))
    sa, sb = S.check_score(a, lim), S.check_score(b, lim)
    assert 0.0 <= sb <= sa <= 1.0                     # a larger distance never scores higher


@given(lim=st.floats(0.51, 0.99), t1=st.floats(0.5, 1.0), t2=st.floats(0.5, 1.0))
def test_centred_score_monotone(lim, t1, t2):
    a, b = sorted((t1, t2))
    assert 0.0 <= S.check_score(b, lim, center=0.5) <= S.check_score(a, lim, center=0.5) <= 1.0


# ----------------------------------------------------------------------------- areas and overall (1931, 1932)
def test_family_balance():
    # 100 passing pairs in one family and one failing check in another: the area is the mean of families
    entries = [("hop", 1.0)] * 100 + [("js", 0.0)]
    a, fam = S.area_score(entries)
    assert a == pytest.approx(50.0)
    assert fam["hop"] == (1.0, 100) and fam["js"] == (0.0, 1)
    assert S.area_score([]) == (None, {})


@settings(max_examples=200)
@given(st.lists(st.floats(0, 100), min_size=4, max_size=4),
       st.lists(st.floats(0.0, 1.0), min_size=4, max_size=4).filter(lambda w: sum(w) > 0.1))
def test_overall_between_min_and_max(vals, w):
    tot = sum(w)
    weights = {a: x / tot for a, x in zip(AREAS, w)}
    areas = dict(zip(AREAS, vals))
    s, used = S.overall(areas, weights)
    pos = [areas[a] for a in AREAS if used.get(a, 0) > 0]
    assert 0.0 <= s <= 100.0
    assert min(pos) - 1e-6 <= s <= max(pos) + 1e-6
    assert sum(used.values()) == pytest.approx(1.0)


@given(st.lists(st.floats(1, 100), min_size=4, max_size=4), st.integers(0, 3), st.floats(0, 50))
def test_overall_monotone_in_each_area(vals, k, bump):
    areas = dict(zip(AREAS, vals))
    better = dict(areas)
    better[AREAS[k]] = min(100.0, areas[AREAS[k]] + bump)
    w = S.DEFAULTS["weights"]
    assert S.overall(better, w)[0] >= S.overall(areas, w)[0] - 1e-9


def test_geometric_mean_and_zero_area():
    s, _ = S.overall({"fidelity": 81, "utility": 64, "privacy": 100, "integrity": 100}, S.DEFAULTS["weights"])
    assert s == pytest.approx((81 * 64 * 100 * 100) ** 0.25)
    assert S.overall({"fidelity": 0, "utility": 100, "privacy": 100, "integrity": 100},
                     S.DEFAULTS["weights"])[0] == 0.0
    # a zero-weight area does not count, even at 0
    w = {"fidelity": 0.0, "utility": 0.5, "privacy": 0.25, "integrity": 0.25}
    assert S.overall({"fidelity": 0, "utility": 100, "privacy": 100, "integrity": 100}, w)[0] == pytest.approx(100)


def test_missing_area_renormalised():
    s, used = S.overall({"fidelity": 64, "utility": None, "privacy": 100, "integrity": 100}, S.DEFAULTS["weights"])
    assert set(used) == {"fidelity", "privacy", "integrity"}
    assert all(v == pytest.approx(1 / 3) for v in used.values())
    assert s == pytest.approx((64 * 100 * 100) ** (1 / 3))


# ----------------------------------------------------------------------------- grade and gates (1933)
def test_bands():
    b = S.DEFAULTS["bands"]
    assert [S.band(x, b) for x in (100, 90, 89.99, 80, 70, 60, 50, 49.9, 0)] == \
        ["A", "A", "B", "B", "C", "D", "E", "F", "F"]


@given(st.floats(0, 100), st.booleans(), st.booleans(), st.booleans())
def test_gates_always_cap(score, pf, ifail, pm):
    cfg = S.resolve()
    g, g0, applied = S.grade(score, cfg["bands"], cfg["gates"], privacy_fail=pf, integrity_fail=ifail,
                             privacy_missing=pm)
    rank = S.GRADES.index
    assert rank(g) >= rank(g0)                        # a gate never raises the grade
    if pf:
        assert rank(g) >= rank("D")
    if ifail or pm:
        assert rank(g) >= rank("C")
    if not (pf or ifail or pm):
        assert g == g0 and applied == []


def test_gate_off_and_custom():
    cfg = S.resolve({"gates": {"integrity_fail": None}})
    assert S.grade(95, cfg["bands"], cfg["gates"], privacy_fail=False, integrity_fail=True,
                   privacy_missing=False)[0] == "A"
    cfg = S.resolve({"gates": {"privacy_fail": "F"}})
    assert S.grade(95, cfg["bands"], cfg["gates"], privacy_fail=True, integrity_fail=False,
                   privacy_missing=False) == ("F", "A", ["privacy_fail"])


# ----------------------------------------------------------------------------- configuration
@pytest.mark.parametrize("cfg, msg", [
    ({"weights": {"fidelity": 0.5, "utility": 0.5, "privacy": 0.5, "integrity": -0.5}}, "negative"),
    ({"weights": {"fidelity": 0.3, "utility": 0.3, "privacy": 0.3, "integrity": 0.3}}, "sum to 1"),
    ({"weights": {"fidelity": 1.0}}, "missing"),
    ({"weights": {"fidelity": 0.25, "utility": 0.25, "privacy": 0.25, "integrity": 0.2, "speed": 0.05}}, "unknown"),
    ({"weights": {"fidelity": "x", "utility": 0.25, "privacy": 0.25, "integrity": 0.25}}, "number"),
    ({"weights": {"fidelity": math.nan, "utility": 0.25, "privacy": 0.25, "integrity": 0.25}}, "number"),
    ({"bands": {"A": 90, "B": 90, "C": 70, "D": 60, "E": 50}}, "strictly"),
    ({"bands": {"A": 90}}, "each of"),
    ({"bands": {"A": 190, "B": 80, "C": 70, "D": 60, "E": 50}}, "0 to 100"),
    ({"gates": {"privacy_fail": "Z"}}, "grade"),
    ({"gates": {"speed": "C"}}, "unknown"),
    ({"privacy_context": ""}, "context"),
    ({"colour": "red"}, "unknown"),
])
def test_config_validation(cfg, msg):
    with pytest.raises(S.ScoreConfigError, match=msg):
        S.resolve(cfg)


@given(st.lists(st.floats(0, 1), min_size=4, max_size=4).filter(lambda w: sum(w) > 0.01))
def test_any_normalised_weights_accepted(w):
    tot = sum(w)
    S.resolve({"weights": {a: x / tot for a, x in zip(AREAS, w)}})


# ----------------------------------------------------------------------------- the whole score
def test_compute_full_report():
    sc = S.compute(_full(), privacy_passthrough=PRIV)
    assert sc["areas"] == {"fidelity": 75.0, "utility": 100.0, "privacy": 100.0, "integrity": 100.0}
    assert sc["overall"] == pytest.approx(round(75 ** 0.25 * 100 ** 0.75, 1))
    assert sc["grade"] == "A" and sc["gates_applied"] == []
    assert "weighted geometric mean of fidelity 75, utility 100, privacy 100 and integrity 100" in sc["explanation"]
    assert "each weighted 0.25" in sc["explanation"] and "No gate applied" in sc["explanation"]
    assert sc["worst_checks"]["fidelity"][0]["metric"] == "js_distance"
    # 93.1 (A) with equal weights, 89.1 (B) with fidelity at 0.4: the report says the grade moves
    assert len(sc["sensitivity"]) == 4 and not sc["grade_robust"]
    assert [x["grade"] for x in sc["sensitivity"]] == ["B", "A", "A", "A"]


def test_compute_integrity_gate_named():
    checks = _full()[:3] + [_chk("integrity", "fk_integrity", 1.0, 1.0, True, "higher", "fk:a"),
                            _chk("integrity", "rule_violation_rate", 0.01, 0.0, False, cid="rule:b")]
    sc = S.compute(checks, privacy_passthrough=PRIV)
    assert sc["areas"]["integrity"] == 50.0
    assert sc["gate_flags"]["integrity_fail"]
    assert sc["grade"] in ("C", "D", "E", "F")
    if sc["band_grade"] in ("A", "B"):
        assert sc["gates_applied"] == ["integrity_fail"]
        assert "an integrity check failed" in sc["explanation"]


def test_privacy_missing_caps_c_and_is_explained():
    sc = S.compute(_full())
    assert sc["areas"]["privacy"] is None and sc["left_out"] == ["privacy"]
    assert sc["grade"] == "C" and sc["gates_applied"] == ["privacy_missing"]
    assert "Privacy had no checks" in sc["explanation"] and "privacy was not assessed" in sc["explanation"]


def test_quick_check_fail_caps_d_review_does_not():
    base = {"status": "fail", "checks": [
        {"attack": "domias", "metric": "auc", "value": 0.8, "ci": [0.7, 0.9], "limit": 0.65, "status": "fail"}]}
    sc = S.compute(_full(), privacy_passthrough=PRIV, quick_privacy=base)
    assert sc["grade"] == "D" and "privacy_fail" in sc["gates_applied"]
    # (0.65-0.5)/(0.8-0.5) = 0.5 in family quick:auc; dcr 1.0 in its own family -> 75
    assert sc["areas"]["privacy"] == 75.0
    review = {"status": "review", "checks": [{**base["checks"][0], "value": 0.66, "ci": [0.55, 0.77],
                                              "status": "review"}]}
    sc = S.compute(_full(), privacy_passthrough=PRIV, quick_privacy=review)
    assert not sc["gate_flags"]["privacy_fail"] and sc["areas"]["privacy"] < 100
    skipped = S.compute(_full(), privacy_passthrough=PRIV, quick_privacy={"status": "skipped", "reason": "no unit"})
    assert any("skipped" in n for n in skipped["notes"])


def _privacy_report(status="pass", verdict="pass", context="internal"):
    return {"contexts": {context: {"verdict": verdict, "checks": [
        {"criterion": "record_isolation", "attack": "univariate", "value": 0.02, "ci": [0.0, 0.05], "limit": 0.1,
         "status": status},
        {"criterion": "membership", "attack": "domias_auc", "value": 0.55, "ci": [0.5, 0.6], "limit": 0.65,
         "status": "pass"},
        {"criterion": "membership", "attack": "most_vulnerable_record_auc", "value": 0.9, "ci": [0.6, 1.0],
         "limit": 0.85, "status": "info"}]}}}


def test_full_privacy_report_context():
    sc = S.compute(_full(), privacy_report=_privacy_report())
    assert sc["areas"]["privacy"] == 100.0 and sc["grade"] == "A"
    info = [e for e in sc["privacy_checks"] if e["status"] == "info"]
    assert info and info[0]["score"] is None                       # shown, not scored
    sc = S.compute(_full(), privacy_report=_privacy_report(status="fail"))
    assert sc["grade"] == "D"
    # the named context only; a missing context leaves privacy unassessed with a note
    sc = S.compute(_full(), privacy_report=_privacy_report(context="public"))
    assert sc["areas"]["privacy"] is None and any("no context 'internal'" in n for n in sc["notes"])
    sc = S.compute(_full(), privacy_report=_privacy_report(context="public", verdict="blocked"),
                   config={"privacy_context": "public"})
    assert sc["gate_flags"]["privacy_fail"]


def test_sensitivity_detects_grade_move():
    areas_checks = [_chk("fidelity", "w1_raw_sd", 0.0625, 0.05, False), _chk("utility", "tstr_gap", 0.0, 0.05, True),
                    _chk("integrity", "fk_integrity", 1.0, 1.0, True, "higher")]
    sc = S.compute(areas_checks, privacy_passthrough=PRIV)       # fidelity 80
    assert sc["grade"] == "A"                                    # (80*100^3)^.25 = 94.6
    sens = {max(x["weights"], key=x["weights"].get): x for x in sc["sensitivity"]}
    assert sens["fidelity"]["score"] == pytest.approx(round(80 ** 0.4 * 100 ** 0.6, 1))
    assert all(sum(x["weights"].values()) == pytest.approx(1.0) for x in sc["sensitivity"])


def test_custom_weights_used_and_explained():
    w = {"fidelity": 0.4, "utility": 0.2, "privacy": 0.2, "integrity": 0.2}
    sc = S.compute(_full(), privacy_passthrough=PRIV, config={"weights": w})
    assert sc["weights_used"] == w
    assert sc["overall"] == pytest.approx(round(75 ** 0.4 * 100 ** 0.6, 1))
    assert "weighted 0.4, 0.2, 0.2, 0.2" in sc["explanation"]


def test_markdown_and_lines():
    sc = S.compute(_full(), privacy_passthrough=PRIV)
    md = S.to_markdown(sc)
    for part in ("## Score and grade", "Privacy officer view", "Data scientist view", "Sensitivity",
                 "weighted geometric mean", "Distance to closest record"):
        assert part in md
    ln = S.lines(sc)
    assert ln[0].startswith("score: ") and "grade A" in ln[0]


def test_from_scorecard_quick_kind():
    raw = {"scorecard": {"items": [
        {"area": "t", "metric": "marginal_ks", "value": 0.2, "limit": 0.1, "pass": False},
        {"area": "t", "metric": "fk_integrity", "value": 1.0, "limit": 1.0, "pass": True},
        {"area": "t", "metric": "dcr_ratio", "value": 0.8, "limit": 0.5, "pass": True}]}}
    sc = S.from_scorecard(raw)
    assert sc["kind"] == "quick" and sc["areas"]["fidelity"] == 50.0 and sc["areas"]["privacy"] == 100.0
    assert sc["explanation"].startswith("Quick score")
    assert "relsynth evaluate --quality" in S.to_markdown(sc)


# ----------------------------------------------------------------------------- bench: score per seed, mean and range
def test_bench_run_score_and_summary():
    from bench import regress
    from bench.runner import run_score
    rec = {"quality": {"seconds": 1, "score_parts": {"areas": {"fidelity": 81.0, "utility": 64.0, "integrity": 100.0},
                                                     "integrity_fail": False}},
           "privacy": {"seconds": 1, "score_parts": {"privacy_checks": S.privacy_entries(
               report=_privacy_report(), context="internal")[0]}}}
    sc = run_score(rec, {"status": "skipped", "reason": "no unit"})
    assert sc["areas"] == {"fidelity": 81.0, "utility": 64.0, "integrity": 100.0, "privacy": 100.0}
    assert sc["overall"] == pytest.approx(round((81 * 64 * 100 * 100) ** 0.25, 1)) and sc["grade"] == "B"
    assert "score_parts" not in rec["quality"] and "score_parts" not in rec["privacy"]   # aggregates kept only
    assert run_score({"quality": {}}, None) is None
    # no privacy suite and no quick check: privacy not assessed caps C
    sc2 = run_score({"quality": {"score_parts": {"areas": {"fidelity": 95.0, "utility": 95.0, "integrity": 100.0},
                                                 "integrity_fail": False}}}, None)
    assert sc2["grade"] == "C" and sc2["gates_applied"] == ["privacy_missing"]
    # a failed scorecard privacy item of the run sets the privacy gate (CodeRabbit round 1)
    sc3 = run_score({"quality": {"score_parts": {"areas": {"fidelity": 100.0, "utility": 100.0, "integrity": 100.0},
                                                 "integrity_fail": False}}},
                    {"status": "pass", "attacks": {}},
                    [{"area": "t", "metric": "dcr_ratio", "pass": False, "value": 0.25, "limit": 0.5},
                     {"area": "t.c", "metric": "marginal_ks", "pass": True, "value": 0.01, "limit": 0.1}])
    assert sc3["grade"] == "D" and "privacy_fail" in sc3["gates_applied"]
    summ = regress.score_summary([{"score": sc}, {"score": {**sc, "overall": 70.0, "grade": "C"}}, {}])
    assert summ["score"]["mean"] == pytest.approx(round((sc["overall"] + 70.0) / 2, 1))
    assert summ["score"]["min"] == 70.0 and summ["score"]["grades"] == ["B", "C"]
    assert regress.score_summary([{}]) == {}
    assert "70-" in regress._score_cell(summ)


# ----------------------------------------------------------------------------- golden reports (3 bench datasets)
GOLDEN = __import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "score"


@pytest.mark.parametrize("name", ["chinook", "stress_s", "adult"])
def test_golden_reports(name):
    """Score of the checks of a real bench run (seed 1; aggregates only). Regenerate the .score files only
    for an intended change of the score: tests/data/score/README.md."""
    import json
    d = json.loads((GOLDEN / f"{name}.input.json").read_text(encoding="utf-8"))
    sc = S.compute(d["checks"], privacy_passthrough=d["privacy_passthrough"], quick_privacy=d["quick_privacy"])
    want = json.loads((GOLDEN / f"{name}.score.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(sc, sort_keys=True)) == want
    assert S.to_markdown(sc) == (GOLDEN / f"{name}.score.md").read_text(encoding="utf-8")
