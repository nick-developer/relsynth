# SPDX-License-Identifier: Apache-2.0
"""The universal score and grade of a synthetic release (docs/metrics.md, "Score and grade";
Props 1930-1934).

The score is a layer on top of the checks: it reads each check's value, limit and verdict and
changes none of them, so the synthetic data and every check stay as they were.

1. **Check score** s_i in [0, 1] (Prop. 1930): 1 for a check within its limit; beyond it the score
   falls with the overshoot.  For a distance (ideal 0) s = L/T; for a statistic whose ideal is a
   centre c (a detection accuracy or a membership AUC, c = 0.5) s = (L - c)/(T - c); for a signed
   gap s = 1 at or below the limit, else L/T; for a statistic where higher is better s = T/L.
   Identity checks (the integrity area) and limits at the ideal value score 1 or 0.  A check whose
   synthetic side could not be evaluated scores 0.
2. **Area score** A_k = 100 x the mean over the area's check families of the family's mean check
   score (Prop. 1931).  Averaging within a family first keeps a family of hundreds of column pairs
   from outweighing one of three checks (indicator dominance, JRC/OECD Handbook on Constructing
   Composite Indicators, 2008).
3. **Overall score** S = prod_k A_k^{w_k}, a weighted geometric mean with weights that sum to 1,
   0.25 each by default (Prop. 1932).  A weak area pulls S down more than an arithmetic mean
   would, so strength in one area cannot hide weakness in another.  An area without checks is
   left out and the other weights are rescaled to sum to 1.
4. **Grade** from bands (A >= 90, B >= 80, C >= 70, D >= 60, E >= 50, else F), then **gates**
   (Prop. 1933): a failed privacy check caps the grade at D, a failed integrity check at C, and a
   release whose privacy was not assessed at C.  A privacy result of REVIEW (a limit inside the
   confidence interval) lowers the score but does not cap the grade.
5. **Sensitivity** (Prop. 1934): the score again under the four weightings that give one area 0.4
   and the others 0.2, and whether the grade moves.

The privacy area reads every privacy result the caller has: the privacy items of the 1.0
scorecard, the quick membership check of `relsynth run`, and the checks of the full privacy
report (`relsynth privacy`) at one release context (``privacy_context``, default ``internal``).
"""
from __future__ import annotations

import math
from typing import Any, Iterable

AREAS = ("fidelity", "utility", "privacy", "integrity")
GRADES = ("A", "B", "C", "D", "E", "F")
DEFAULTS: dict[str, Any] = {
    "weights": {a: 0.25 for a in AREAS},
    "bands": {"A": 90.0, "B": 80.0, "C": 70.0, "D": 60.0, "E": 50.0},
    "gates": {"privacy_fail": "D", "integrity_fail": "C", "privacy_missing": "C"},
    "privacy_context": "internal",
}
# statistics whose ideal value is a centre rather than 0 (accuracy or AUC of a separating classifier)
CENTRED = {"dda_accuracy": 0.5, "discriminator_auc": 0.5, "auc": 0.5}
WEIGHT_TOL = 1e-6

# plain-language names of the privacy checks (the privacy officer view)
PLAIN = {
    "dcr_ratio": "Distance to closest record: synthetic rows are no closer to the training rows than to "
                 "unseen real rows (a measurement, not a guarantee)",
    "exact_match_rate": "Exact copies: share of synthetic rows that repeat a real row",
    "text_rare_token_leaks": "Rare words copied from the real text",  # nosec B105 - a label, not a password
    "text_rare_ngram_copies": "Rare phrases copied from the real text",
    "text_rare_exact_copies": "Whole rare texts copied from the real data",
    "auc": "Membership: how well an attacker tells people in the training data from unseen people "
           "(0.5 = not at all)",
    "tpr_at_fpr_0.01": "Membership: share of training people caught when only 1% of unseen people are "
                       "wrongly accused",
    "record_isolation": "Singling out: share of people the synthetic data lets an attacker isolate",
    "linkage": "Linkage: share of people whose two partial records the synthetic data links",
    "inference": "Inference: share of people whose hidden attribute is guessed from the synthetic data",
    "membership": "Membership: whether an attacker can tell a person was in the training data",
    "population": "Population: enough people in the data for the tests to mean something",
}


class ScoreConfigError(ValueError):
    """An invalid score configuration (weights, bands, gates or privacy context)."""


# ----------------------------------------------------------------------------- configuration
def resolve(config: dict | None = None) -> dict:
    """DEFAULTS overridden by `config` (the spec's ``synthesis.evaluation.score`` or a CLI value).
    ScoreConfigError for unknown keys, weights that are negative or do not sum to 1, bands that are
    not strictly decreasing within [0, 100], and gates that name no grade."""
    config = dict(config or {})
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ScoreConfigError(f"unknown score settings: {sorted(unknown)}")
    out = {"weights": dict(DEFAULTS["weights"]), "bands": dict(DEFAULTS["bands"]),
           "gates": dict(DEFAULTS["gates"]), "privacy_context": DEFAULTS["privacy_context"]}
    if config.get("weights") is not None:
        w = config["weights"]
        if not isinstance(w, dict):
            raise ScoreConfigError("score weights must be a mapping {area: weight}")
        bad = set(w) - set(AREAS)
        if bad:
            raise ScoreConfigError(f"unknown areas in score weights: {sorted(bad)} (areas: {', '.join(AREAS)})")
        missing = set(AREAS) - set(w)
        if missing:
            raise ScoreConfigError(f"score weights need every area; missing: {sorted(missing)}")
        ws = {}
        for a in AREAS:
            v = w[a]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ScoreConfigError(f"score weight of {a} must be a number, not {v!r}")
            if v < 0:
                raise ScoreConfigError(f"score weight of {a} must not be negative ({v})")
            ws[a] = float(v)
        if abs(sum(ws.values()) - 1.0) > WEIGHT_TOL:
            raise ScoreConfigError(f"score weights must sum to 1 (they sum to {sum(ws.values()):.6g})")
        out["weights"] = ws
    if config.get("bands") is not None:
        b = config["bands"]
        if not isinstance(b, dict) or set(b) != set(GRADES[:-1]):
            raise ScoreConfigError("score bands must give the lowest score of each of A, B, C, D and E")
        vals = []
        for g in GRADES[:-1]:
            v = b[g]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 100:
                raise ScoreConfigError(f"score band {g} must be a number from 0 to 100, not {v!r}")
            vals.append(float(v))
        if any(x <= y for x, y in zip(vals, vals[1:])):
            raise ScoreConfigError("score bands must fall strictly from A to E")
        out["bands"] = dict(zip(GRADES[:-1], vals))
    if config.get("gates") is not None:
        gt = config["gates"]
        if not isinstance(gt, dict):
            raise ScoreConfigError("score gates must be a mapping {gate: highest grade or null}")
        bad = set(gt) - set(DEFAULTS["gates"])
        if bad:
            raise ScoreConfigError(f"unknown score gates: {sorted(bad)} (gates: {', '.join(DEFAULTS['gates'])})")
        for k, v in gt.items():
            if v is not None and v not in GRADES:
                raise ScoreConfigError(f"score gate {k} must be a grade A-F or null (off), not {v!r}")
            out["gates"][k] = v
    if config.get("privacy_context") is not None:
        pc = config["privacy_context"]
        if not isinstance(pc, str) or not pc:
            raise ScoreConfigError("score privacy_context must be the name of a release context")
        out["privacy_context"] = pc
    return out


# ----------------------------------------------------------------------------- check scores
def _num(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def check_score(value, limit, *, direction: str = "lower", center: float = 0.0, identity: bool = False,
                passed: bool | None = None) -> float:
    """The score in [0, 1] of one check (Prop. 1930).  `passed` is the check's own verdict when it
    has one: a passing check scores 1, a failing one never scores 1."""
    if passed is True:
        return 1.0
    v, lim = _num(value), _num(limit)
    if v is None:
        return 0.0                                  # the synthetic side could not be evaluated
    if identity or lim is None:
        ok = passed if passed is not None else False
        return 1.0 if ok else 0.0
    if direction == "higher":
        if v >= lim:
            s = 1.0
        elif lim <= 0 or v <= 0:
            s = 0.0
        else:
            s = v / lim
    else:
        if v <= lim:
            s = 1.0
        elif lim <= center:                          # a limit at the ideal value: identity-like
            s = 0.0
        else:
            s = (lim - center) / (v - center)
    s = min(1.0, max(0.0, s))
    if passed is False and s >= 1.0:
        s = 0.0                                     # failed for a reason other than its limit
    return s


def _metric_center(metric: str) -> float:
    if metric in CENTRED:
        return CENTRED[metric]
    try:
        from .registry import METRICS
        c = METRICS[metric]["center"] if metric in METRICS else 0.0
        return float(c) if isinstance(c, (int, float, str)) else 0.0
    except Exception:  # noqa: BLE001 - registry always importable; defensive for plug-ins
        return 0.0


def score_quality_check(c: dict) -> float:
    """Check score of a check of the quality report (2.0 format, or a 1.0 item placed in an area)."""
    metric = str(c.get("metric", ""))
    return check_score(c.get("value"), c.get("limit"), direction=c.get("direction", "lower"),
                       center=_metric_center(metric), identity=c.get("area") == "integrity",
                       passed=bool(c.get("pass")))


def _privacy_entry(family, name, value, limit, status, score, what, source):
    return {"family": family, "name": name, "value": _num(value), "limit": _num(limit), "status": status,
            "score": round(score, 6), "what": what, "source": source}


def privacy_entries(passthrough: Iterable[dict] = (), quick: dict | None = None, report: dict | None = None,
                    context: str = "internal") -> tuple[list[dict], list[str]]:
    """(privacy entries, notes): one entry per privacy check from the 1.0 scorecard items, the quick
    check and the full privacy report at `context`.  Each entry has a family, plain words, status
    pass|review|fail and a check score; INFO checks and checks without a limit are listed with
    score None and do not count."""
    out, notes = [], []
    for c in passthrough or ():
        m = str(c.get("metric"))
        s = check_score(c.get("value"), c.get("limit"), direction=c.get("direction", "lower"),
                        center=_metric_center(m), passed=bool(c.get("pass")))
        out.append(_privacy_entry(m, m, c.get("value"), c.get("limit"), "pass" if c.get("pass") else "fail", s,
                                  PLAIN.get(m, m), "scorecard"))
    if quick:
        st = quick.get("status")
        if st in ("pass", "review", "fail"):
            for c in quick.get("checks") or ():
                m = str(c.get("metric"))
                s = check_score(c.get("value"), c.get("limit"), center=CENTRED.get(m, 0.0),
                                passed=True if c.get("status") == "pass" else None)
                out.append(_privacy_entry(f"quick:{m}", f"{c.get('attack')} {m}", c.get("value"), c.get("limit"),
                                          c.get("status"), s, PLAIN.get(m, m), "quick check"))
        elif st:
            notes.append(f"quick privacy check {st}: {quick.get('reason', 'no reason given')}")
    if report:
        ctxs = report.get("contexts") or {}
        if context not in ctxs:
            notes.append(f"the privacy report has no context {context!r} "
                         f"(contexts: {', '.join(sorted(ctxs)) or 'none'}); its checks are not scored")
        else:
            ctx = ctxs[context]
            if ctx.get("verdict") == "blocked":
                out.append(_privacy_entry("privacy:blocked", "release context blocked", None, None, "fail", 0.0,
                                          ctx.get("blocked_reason") or "differential privacy required",
                                          f"privacy report ({context})"))
            for c in ctx.get("checks") or ():
                crit, attack, st = str(c.get("criterion")), str(c.get("attack")), c.get("status")
                lim = c.get("limit")
                fam = f"privacy:{crit}"
                if st == "info" or lim is None:
                    out.append({**_privacy_entry(fam, attack, c.get("value"), lim, st, 0.0, c.get("what") or
                                                 PLAIN.get(crit, crit), f"privacy report ({context})"),
                                "score": None})
                    continue
                if crit == "population":
                    s = 1.0 if st == "pass" else 0.0
                else:
                    center = 0.5 if attack.endswith("_auc") else 0.0
                    s = check_score(c.get("value"), lim, center=center, passed=True if st == "pass" else None)
                out.append(_privacy_entry(fam, attack, c.get("value"), lim, st, s,
                                          c.get("what") or PLAIN.get(crit, crit), f"privacy report ({context})"))
    return out, notes


# ----------------------------------------------------------------------------- aggregation
def area_score(entries: list[tuple[str, float]]) -> tuple[float | None, dict]:
    """(A_k in [0, 100] or None without checks, {family: (mean score, checks)}) from (family, score)
    pairs (Prop. 1931)."""
    fam: dict[str, list[float]] = {}
    for f, s in entries:
        if s is not None:
            fam.setdefault(f, []).append(float(s))
    if not fam:
        return None, {}
    means = {f: sum(v) / len(v) for f, v in fam.items()}
    return 100.0 * sum(means.values()) / len(means), {f: (means[f], len(fam[f])) for f in sorted(fam)}


def overall(areas: dict, weights: dict) -> tuple[float | None, dict]:
    """(S, weights used): weighted geometric mean of the areas that have a score, weights rescaled to
    sum to 1 over them (Prop. 1932).  None when no area with positive weight has a score."""
    present = {a: areas[a] for a in AREAS if areas.get(a) is not None}
    tot = sum(weights[a] for a in present)
    if not present or tot <= 0:
        return None, {}
    used = {a: weights[a] / tot for a in present}
    if any(present[a] <= 0 and used[a] > 0 for a in present):
        return 0.0, used
    log_s = sum(used[a] * math.log(present[a]) for a in present if used[a] > 0)
    return min(100.0, math.exp(log_s)), used


def band(score: float, bands: dict) -> str:
    for g in GRADES[:-1]:
        if score >= bands[g] - 1e-9:
            return g
    return "F"


def _worse(a: str, b: str) -> str:
    return a if GRADES.index(a) >= GRADES.index(b) else b


def grade(score: float | None, bands: dict, gates: dict, *, privacy_fail: bool, integrity_fail: bool,
          privacy_missing: bool) -> tuple[str | None, str | None, list[str]]:
    """(final grade, band grade, gates that capped it) (Prop. 1933)."""
    if score is None:
        return None, None, []
    g0 = band(score, bands)
    g, applied = g0, []
    for name, hit in (("privacy_fail", privacy_fail), ("integrity_fail", integrity_fail),
                      ("privacy_missing", privacy_missing)):
        cap = gates.get(name)
        if hit and cap is not None:
            if GRADES.index(cap) > GRADES.index(g):
                applied.append(name)
            g = _worse(g, cap)
    return g, g0, applied


SENSITIVITY_HIGH, SENSITIVITY_LOW = 0.4, 0.2


def sensitivity(areas: dict, cfg: dict, gate_flags: dict, base_grade: str | None) -> list[dict]:
    """The score and grade under the weightings that give one area 0.4 and the others 0.2 (Prop. 1934)."""
    out = []
    for hi in AREAS:
        w = {a: (SENSITIVITY_HIGH if a == hi else SENSITIVITY_LOW) for a in AREAS}
        s, used = overall(areas, w)
        g = grade(s, cfg["bands"], cfg["gates"], **gate_flags)[0]
        out.append({"weights": w, "score": None if s is None else round(s, 1), "grade": g,
                    "grade_moves": g != base_grade})
    return out


# ----------------------------------------------------------------------------- the score
def compute(checks: Iterable[dict], *, privacy_passthrough: Iterable[dict] = (), quick_privacy: dict | None = None,
            privacy_report: dict | None = None, config: dict | None = None, kind: str = "full") -> dict:
    """The score section of a report.

    checks: quality checks in the 2.0 format (fidelity, utility, integrity; 1.0 items already placed
    in an area); privacy_passthrough: the 1.0 privacy items; quick_privacy: the quick check of
    `relsynth run`; privacy_report: the full privacy report (relsynth.privacy); config: weights,
    bands, gates and privacy context (see resolve); kind: "full" (calibrated 2.0 checks) or
    "quick" (the 1.0 scorecard of `relsynth run`)."""
    cfg = resolve(config)
    checks = list(checks)
    per: dict[str, list[tuple[str, float, dict]]] = {a: [] for a in AREAS}
    for c in checks:
        a = c.get("area")
        if a in ("fidelity", "utility", "integrity"):
            per[a].append((str(c.get("metric")), score_quality_check(c), c))
    priv, notes = privacy_entries(privacy_passthrough, quick_privacy, privacy_report, cfg["privacy_context"])
    attacks = [e for e in priv if e["source"] != "scorecard"]
    if priv and not attacks:
        notes.append("no privacy attack (membership, singling out, linkage, inference) ran on this release: the "
                     "privacy area has only the scorecard's copy and distance checks. Run `relsynth privacy` and "
                     "pass its report with --privacy-report for a full privacy assessment")
    areas, families = {}, {}
    for a in ("fidelity", "utility", "integrity"):
        s, fam = area_score([(f, s) for f, s, _ in per[a]])
        areas[a], families[a] = s, fam
    areas["privacy"], families["privacy"] = area_score([(e["family"], e["score"]) for e in priv])
    privacy_fail = any(e["status"] == "fail" for e in priv)
    integrity_fail = any(not c.get("pass") for _f, _s, c in per["integrity"])
    privacy_missing = areas["privacy"] is None
    flags = {"privacy_fail": privacy_fail, "integrity_fail": integrity_fail, "privacy_missing": privacy_missing}
    s, used = overall(areas, cfg["weights"])
    g, g0, applied = grade(s, cfg["bands"], cfg["gates"], **flags)
    sens = sensitivity(areas, cfg, flags, g)
    worst = {}
    for a in ("fidelity", "utility", "integrity"):
        ranked = sorted(((sc, c) for _f, sc, c in per[a] if sc < 1.0), key=lambda x: (x[0], str(x[1].get("id"))))
        worst[a] = [{"id": c.get("id") or f"{c.get('metric')}:{(c.get('scope') or {}).get('name', '')}",
                     "metric": c.get("metric"), "value": c.get("value"), "limit": c.get("limit"),
                     "score": round(sc, 4)} for sc, c in ranked[:5]]
    out = {
        "kind": kind,
        "areas": {a: None if (v := areas[a]) is None else round(v, 1) for a in AREAS},
        "overall": None if s is None else round(s, 1),
        "grade": g, "band_grade": g0, "gates_applied": applied,
        "gate_flags": flags,
        "weights": cfg["weights"], "weights_used": {a: round(w, 6) for a, w in used.items()},
        "left_out": [a for a in AREAS if areas[a] is None],
        "bands": cfg["bands"], "gates": cfg["gates"], "privacy_context": cfg["privacy_context"],
        "formula": "S = prod_k A_k^w_k (weighted geometric mean); A_k = 100 x mean over check families of the "
                   "family mean of s_i; s_i = min(1, L_i/T_i), centred (L_i-0.5)/(T_i-0.5) for accuracies and AUCs, "
                   "T_i/L_i where higher is better, 1/0 for identities (Props 1930-1933)",
        "families": {a: {f: {"score": round(100 * m, 1), "checks": n} for f, (m, n) in fam.items()}
                     for a, fam in families.items()},
        "worst_checks": worst,
        "privacy_checks": priv,
        "sensitivity": sens,
        "grade_robust": all(not x["grade_moves"] for x in sens),
        "notes": notes,
    }
    out["explanation"] = explain(out)
    return out


def from_quality_report(raw: dict, *, quick_privacy: dict | None = None, privacy_report: dict | None = None,
                        config: dict | None = None) -> dict:
    """The full score of a 2.0 quality report (raw dict).  The privacy report embedded whole in the
    quality report is used when `privacy_report` is not given."""
    pr = privacy_report
    emb = raw.get("privacy")
    if isinstance(emb, dict) and isinstance(emb.get("report"), dict):
        emb = emb["report"]                       # the schema's wrapper {schema, report}
    if pr is None and isinstance(emb, dict) and isinstance(emb.get("contexts"), dict) \
            and "checks" in next(iter(emb["contexts"].values()), {}):
        pr = emb
    return compute(raw.get("checks") or [], privacy_passthrough=raw.get("privacy_passthrough") or [],
                   quick_privacy=quick_privacy, privacy_report=pr, config=config, kind="full")


def from_scorecard(raw_1: dict, *, quick_privacy: dict | None = None, privacy_report: dict | None = None,
                   config: dict | None = None) -> dict:
    """The quick score of a 1.0 evaluation report (raw dict of relsynth.evaluate): its scorecard items
    placed in areas as in the 2.0 report, plus the quick privacy check."""
    from .report import _scorecard_checks
    items = _scorecard_checks(raw_1)
    return compute([c for c in items if c["area"] != "privacy"],
                   privacy_passthrough=[c for c in items if c["area"] == "privacy"],
                   quick_privacy=quick_privacy, privacy_report=privacy_report, config=config, kind="quick")


# ----------------------------------------------------------------------------- explanation
GATE_TEXT = {"privacy_fail": "a privacy check failed", "integrity_fail": "an integrity check failed",
             "privacy_missing": "privacy was not assessed"}


def _fmt(x):
    return "n/a" if x is None else f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def explain(sc: dict) -> str:
    """One plain sentence on how the overall score and the grade were derived."""
    if sc["overall"] is None:
        return "No overall score: no area has a check to score."
    used = sc["weights_used"]
    parts = [f"{a} {_fmt(sc['areas'][a])}" for a in AREAS if a in used]
    ws = {round(used[a], 4) for a in used}
    if len(ws) == 1:
        wtxt = f"each weighted {next(iter(ws)):.2g}"
    else:
        wtxt = "weighted " + ", ".join(f"{used[a]:.2g}" for a in AREAS if a in used)
    lead = "Quick score" if sc["kind"] == "quick" else "Overall"
    s = (f"{lead} {_fmt(sc['overall'])} ({sc['grade']}) is the weighted geometric mean of "
         f"{', '.join(parts[:-1])}{' and ' if len(parts) > 1 else ''}{parts[-1]}, {wtxt}.")
    if sc["left_out"]:
        lo = sc["left_out"]
        names = lo[0] if len(lo) == 1 else ", ".join(lo[:-1]) + " and " + lo[-1]
        s += f" {names[0].upper()}{names[1:]} had no checks and {'is' if len(lo) == 1 else 'are'} " \
             "left out; the other weights are rescaled to sum to 1."
    if sc["gates_applied"]:
        s += (f" The band grade {sc['band_grade']} is capped at {sc['grade']} because "
              + " and ".join(GATE_TEXT[g] for g in sc["gates_applied"]) + ".")
    else:
        s += " No gate applied."
    idle = [g for g, hit in sc["gate_flags"].items() if hit and g not in sc["gates_applied"] and sc["gates"].get(g)]
    if idle:
        s += (" Also " + " and ".join(GATE_TEXT[g] for g in idle)
              + f"; the grade is already at or below {'its cap' if len(idle) == 1 else 'those caps'}.")
    return s


def to_markdown(sc: dict) -> str:
    """The score section in Markdown: the headline, the method, the privacy officer view and the data
    scientist view."""
    title = "Quick score" if sc["kind"] == "quick" else "Score and grade"
    L = [f"## {title}", "", f"**{_fmt(sc['overall'])} / 100, grade {sc['grade'] or 'n/a'}**", "", sc["explanation"], ""]
    if sc["kind"] == "quick":
        quick_note = ("This quick score uses the checks of `relsynth run` (the 1.0 scorecard and the quick privacy "
                      "check). Run `relsynth evaluate --quality` for the calibrated score.")
        L += [quick_note, ""]
    L += ["| Area | Score | Weight used |", "|---|---|---|"]
    for a in AREAS:
        L.append(f"| {a} | {_fmt(sc['areas'][a])} | {sc['weights_used'].get(a, 0):.3g} |")
    L += ["", "**How it is computed.** Each check scores 1 within its limit and less the further it is beyond "
          "it: s = L/T for distances and gaps, s = (L - 0.5)/(T - 0.5) for accuracies and AUCs centred on 0.5 "
          "(a detector or attacker at chance), s = T/L where higher is better, and 1 or 0 for identities "
          "(keys, rules, copies). An area's score is 100 times the mean, over its check families, of each family's mean "
          "check score. The overall score is the weighted geometric mean of the area scores. Grades: "
          + ", ".join(f"{g} >= {sc['bands'][g]:g}" for g in GRADES[:-1]) + ", F below. Gates: "
          + ", ".join(f"{GATE_TEXT[k]} -> at most {v}" for k, v in sc["gates"].items() if v) + ".", ""]
    moves = [x for x in sc["sensitivity"] if x["grade_moves"]]
    L.append("**Sensitivity.** With one area weighted 0.4 and the others 0.2: "
             + "; ".join(f"{max(x['weights'], key=x['weights'].get)} heavier -> {_fmt(x['score'])} ({x['grade']})"
                         for x in sc["sensitivity"])
             + (". The grade does not move." if not moves else ". The grade moves under some weightings."))
    L += ["", "### Privacy officer view", ""]
    if not sc["privacy_checks"]:
        L.append("Privacy was not assessed: no privacy check ran.")
    else:
        L += [f"Release context: {sc['privacy_context']}.", "", "| Check | Result | Limit | Status |",
              "|---|---|---|---|"]
        for e in sc["privacy_checks"]:
            L.append(f"| {e['what']} ({e['name']}) | {_fmt(e['value']) if e['value'] is None else round(e['value'], 4)} "
                     f"| {'-' if e['limit'] is None else round(e['limit'], 4)} | {str(e['status']).upper()} |")
    for n in sc["notes"]:
        L.append(f"- Note: {n}")
    L += ["", "### Data scientist view", ""]
    for a in ("fidelity", "utility", "integrity"):
        fam = sc["families"].get(a) or {}
        if not fam:
            L.append(f"- **{a}**: no checks")
            continue
        weak = sorted(((f, v) for f, v in fam.items() if v["score"] < 100), key=lambda kv: (kv[1]["score"], kv[0]))
        full = len(fam) - len(weak)
        L.append(f"- **{a}** ({_fmt(sc['areas'][a])}): {len(fam)} check families, {full} at 100"
                 + ("; below 100: " + ", ".join(f"{f} {v['score']:g} ({v['checks']} checks)" for f, v in weak)
                    if weak else ""))
        for w in sc["worst_checks"].get(a) or []:
            L.append(f"  - worst: `{w['id']}` value {w['value']} limit {w['limit']} score {w['score']}")
    return "\n".join(L) + "\n"


def lines(sc: dict) -> list[str]:
    """Terminal lines: headline, explanation, area scores and gates."""
    lead = "quick score" if sc["kind"] == "quick" else "score"
    out = [f"{lead}: {_fmt(sc['overall'])}/100, grade {sc['grade'] or 'n/a'}",
           "  " + "  ".join(f"{a} {_fmt(sc['areas'][a])}" for a in AREAS),
           "  " + sc["explanation"]]
    if not sc["grade_robust"]:
        out.append("  sensitivity: the grade moves when one area is weighted 0.4 (see the report)")
    return out
