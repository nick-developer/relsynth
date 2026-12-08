# SPDX-License-Identifier: Apache-2.0
"""Generator selection: which generator plug-in models each table's attribute columns
(synthesis.generator_selection; docs/generators.md, "Choosing a generator").

    off    the spec's choice (``synthesis.generator`` and each table's ``generator``); the default
    auto   rules on each table's traits (rows, column kinds, compute), from published comparisons
    trial  fit, sample and score every candidate with ``seeds`` seeds on the real data, keep the best

A table whose spec names a generator keeps it in every mode: the user's choice wins.  Copied
tables and views are not generated and take no part.  Selection reads the real data, so it is
refused in differential privacy mode, where a data-dependent choice would need its own budget.

Trial chooses per table, privacy first, then the quick score (Props. 1845, 1935): each candidate is
fitted for every table it can model, and each table is scored on its own scorecard items: fewer
failed privacy items (distance to closest record, exact matches, rare-text copies), then the higher
mean quick score of the table's items over the seeds (relsynth.quality.score, 0-100), then the
spec's own generator, then the registry's order.  When the tables' choices differ, the combination
is fitted and scored too, and the release takes the combination or the best single candidate,
whichever fails fewer privacy items, then scores higher.  Each candidate is fitted on the same rows
with the same seeds, so the comparison is paired.  The privacy items are always computed for the trial, whatever the run's own
privacy setting.  A candidate that cannot model some tables is tried on the others, which keep the
spec's generator; one that can model none is recorded as such.  Every candidate's result is kept
in the decision record.

Every entry point that fits a model applies the selection through ``apply`` (relsynth run, the
Python API's fit, the model export and verify), so one spec gives one model whatever the path.
"""
from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field

from ..marginals import MODELLED
from .contract import GeneratorError
from .registry import DEFAULT, check, default_registry

log = logging.getLogger("relsynth")

MODES = ("off", "auto", "trial")
MAX_SEEDS = 10
# scorecard metrics that measure disclosure rather than fidelity (relsynth.evaluate)
PRIVACY_METRICS = frozenset({"dcr_ratio", "exact_match_rate", "text_rare_exact_copies", "text_rare_ngram_copies",
                             "text_rare_token_leaks"})
# auto: thresholds of the rules (rows of the table being modelled)
SMALL_ROWS = 1_000
NEURAL_MIN_ROWS = 10_000
DIFFUSION_MIN_ROWS = 50_000
CATEGORICAL_SHARE = 0.5
FAMILY_MIN_FAMILIES = 300     # ctvae: families (anchor rows with rows) to learn a family prior from
FAMILY_MIN_MEAN = 2.0         # ctvae: mean rows per family (families of one row have no joint law)
RARE_SHARE = 0.05             # copula when a categorical column has this share of rows in rare levels


@dataclass
class Selection:
    """A selection decision: the generator chosen per table, and how."""
    mode: str
    chosen: dict = field(default_factory=dict)          # table -> generator name
    reasons: dict = field(default_factory=dict)         # table -> one line
    candidates: list = field(default_factory=list)      # trial: one result per candidate
    seconds: float = 0.0
    traits: dict = field(default_factory=dict)          # auto: table -> table_traits
    combined: dict | None = None                        # trial: the result of a mixed choice
    auto: dict = field(default_factory=dict)            # trial: what auto would choose, table -> generator

    def to_dict(self) -> dict:
        out = {"mode": self.mode, "chosen": dict(self.chosen), "reasons": dict(self.reasons),
               "candidates": [dict(c) for c in self.candidates], "seconds": round(self.seconds, 1)}
        if self.traits:
            out["traits"] = {t: {k: round(x, 4) if isinstance(x, float) else x for k, x in v.items()}
                             for t, v in self.traits.items()}       # rounded for display only
        if self.combined is not None:
            out["combined"] = dict(self.combined)
        if self.auto:
            out["auto"] = dict(self.auto)
        return out


def config(spec: dict) -> dict:
    """synthesis.generator_selection with its defaults."""
    g = (spec.get("synthesis") or {}).get("generator_selection") or {}
    return {"mode": g.get("mode", "off"), "seeds": g.get("seeds", 1), "candidates": g.get("candidates")}


def validate(spec: dict) -> list[str]:
    """Errors of synthesis.generator_selection."""
    raw = (spec.get("synthesis") or {}).get("generator_selection")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        return ["synthesis.generator_selection must be a mapping {mode, seeds, candidates}"]
    errs = []
    unknown = set(raw) - {"mode", "seeds", "candidates"}
    if unknown:
        errs.append(f"synthesis.generator_selection: unknown key(s) {', '.join(sorted(unknown))}")
    g = config(spec)
    if g["mode"] not in MODES:
        errs.append(f"synthesis.generator_selection.mode must be one of {', '.join(MODES)}")
    s = g["seeds"]
    if isinstance(s, bool) or not isinstance(s, int) or not 1 <= s <= MAX_SEEDS:
        errs.append(f"synthesis.generator_selection.seeds must be an integer from 1 to {MAX_SEEDS}")
    c = g["candidates"]
    if c is not None:
        if not isinstance(c, list) or not c or not all(isinstance(x, str) and x for x in c):
            errs.append("synthesis.generator_selection.candidates must be a non-empty list of generator names")
        else:
            known = set(default_registry().names())
            missing = sorted(set(c) - known)
            if missing:
                errs.append(f"synthesis.generator_selection.candidates: unknown generator(s) {', '.join(missing)}"
                            f" (installed: {', '.join(sorted(known))})")
    return errs


def selectable(spec: dict) -> list[str]:
    """Tables whose generator the selection decides: generated tables with modelled columns and no
    generator of their own in the spec."""
    out = []
    for t, T in spec["tables"].items():
        if T.get("role") == "view" or T.get("mode") == "copy" or T.get("generator") is not None:
            continue
        if any(c.get("type") in MODELLED for c in T.get("columns", {}).values()):
            out.append(t)
    return out


def _rows(t, real, stats) -> int:
    if stats and t in stats:
        return int(stats[t].n_rows)
    return len(real[t]) if real is not None and t in real else 0


def _compatible(spec, t, names, pushed) -> list[str]:
    reg = default_registry()
    ok = []
    for n in names:
        try:
            e = reg.entry(n)
        except GeneratorError:
            continue
        if getattr(e.cls, "unavailable", None) and e.cls.unavailable():
            continue
        if not check(e.cls, spec, t, pushed=t in pushed)[0]:
            ok.append(n)
    return ok


def _device(spec, name) -> str:
    """The device the generator would get under the spec's compute settings ('cpu' when unknown)."""
    from ..compute import resolve
    try:
        cls = default_registry().entry(name).cls
        return resolve((spec.get("synthesis") or {}).get("compute"), cls.capabilities.gpu, who=name,
                       base_dir=spec.get("_base_dir")).device
    except Exception:  # noqa: BLE001 - no device information is the CPU case
        return "cpu"


RARE_COUNT = 5            # a level held by fewer rows is rare (the k of k-anonymity's usual floor)


def table_traits(spec: dict, t: str, real: dict | None, stats: dict | None = None) -> dict:
    """Structural traits of table t that the auto rules read (docs/generators.md):

    rows            rows of the table (in-database statistics when fitted by pushdown)
    categorical     share of modelled columns that are categorical or boolean
    family          True for a fact with an anchor: its rows form families (the rows of one anchor row)
    families        anchor rows with at least one row; family_mean, family_max: rows per family
    ordered         the fact has a time column (its families are sequences)
    rare_share      the largest share, over the modelled categorical columns, of non-null rows whose level
                    has fewer than RARE_COUNT rows (rare levels are where copies disclose a person)

    Level and family counts are exact in-database counts for a table fitted from statistics (its loaded
    frame is only a sample), else counts over the loaded rows.
    """
    T = spec["tables"][t]
    cols = {c: cs for c, cs in T.get("columns", {}).items() if cs.get("type") in MODELLED}
    cat_cols = [c for c, cs in cols.items() if cs["type"] in ("categorical", "boolean")]
    out = {"rows": _rows(t, real, stats), "categorical": len(cat_cols) / len(cols) if cols else 0.0,
           "family": False, "families": 0, "family_mean": 0.0, "family_max": 0, "ordered": False,
           "rare_share": 0.0}
    df = real.get(t) if real is not None else None
    fa = T.get("fact") or {}
    if T.get("role") == "fact" and fa.get("anchor"):
        ak = fa.get("anchor_key")
        fk = next((r["child_key"] for r in spec.get("relationships", [])
                   if r["child"] == t and r["parent"] == fa["anchor"] and (ak is None or r["child_key"] == ak)
                   and isinstance(r["child_key"], str)), None)
        out["family"] = fk is not None
        out["ordered"] = bool(fa.get("time_column"))
        sizes = _level_counts(stats, t, fk, df) if fk is not None else None
        if sizes is not None:
            if len(sizes):
                out.update(families=int(len(sizes)), family_mean=float(sizes.mean()),
                           family_max=int(sizes.max()))
    shares = []
    for c in cat_cols:
        vc = _level_counts(stats, t, c, df)
        if vc is not None and vc.sum() > 0:
            shares.append(float(vc[vc < RARE_COUNT].sum()) / float(vc.sum()))
    out["rare_share"] = max(shares) if shares else 0.0     # unrounded: the rules compare it with thresholds
    return out


def _level_counts(stats, t, col, df):
    """Rows per non-null value of col: exact in-database counts when the table is fitted from statistics
    (a pushed table's frame is only a sample, where every level looks rare and every family small), else
    the loaded rows; None when neither has the column."""
    if stats and t in stats:
        try:
            g = stats[t].counts(col)
            g = g[g[col].notna()]
            return g["n"].astype("int64").reset_index(drop=True)
        except Exception as e:  # noqa: BLE001 - a store without the column: fall back to the loaded rows
            log.debug("generator selection: in-database counts of %s.%s unavailable (%s)", t, col, type(e).__name__)
    if df is not None and col in df.columns and len(df):
        return df[col].dropna().value_counts().reset_index(drop=True)
    return None


def auto_rule(spec, t, n_rows, available, device=None, traits: dict | None = None) -> tuple[str | None, str]:
    """(generator, reason) for table t by the documented rules (docs/generators.md; Props. 1845, 1936):

    1. fewer than 1,000 rows: copula (a parametric Bayesian model; flexible learners overfit small
       samples and copy rare values);
    2. a categorical column with at least 5% of its rows in levels of fewer than 5 rows: copula
       (privacy first: rare records are the ones synthetic data exposes, Stadler et al. 2022; the
       Bayesian marginals smooth rare levels, where cart and neural generators can copy them);
    3. a fact whose rows form families (an anchor), with at least 300 families and 2 rows per family
       on average, and the family generator installed: ctvae (draws a family's rows jointly; within-
       family and lag-1 errors fell on four bench datasets, docs/research/context-transformer-vae.md);
    4. 50,000 rows or more, a diffusion generator installed and a GPU: ddpm (TabDDPM, Kotelnikov et
       al. 2023);
    5. at least half the modelled columns categorical or boolean: cart (sequential CART, Reiter 2005;
       synthpop, Nowok et al. 2016; best utility across datasets in Dankar and Ibrahim 2021);
    6. 10,000 rows or more and a variational autoencoder installed: tvae (Xu et al. 2019);
    7. otherwise copula (Gaussian copula, Patki et al. 2016): continuous columns, monotone dependence.

    traits: table_traits of the table (rules 2 and 3 need them; without them they do not apply).
    A rule whose generator is not available (not installed or not able to model the table) is skipped.
    """
    device = device or (lambda name: "cpu")
    cols = [c for c in spec["tables"][t].get("columns", {}).values() if c.get("type") in MODELLED]
    cat = sum(c["type"] in ("categorical", "boolean") for c in cols) / len(cols) if cols else 0.0
    tr = traits or {}
    rare = float(tr.get("rare_share") or 0.0)
    fam = bool(tr.get("family")) and int(tr.get("families") or 0) >= FAMILY_MIN_FAMILIES \
        and float(tr.get("family_mean") or 0.0) >= FAMILY_MIN_MEAN
    rules = [
        (n_rows < SMALL_ROWS, "copula", f"{n_rows:,} rows (< {SMALL_ROWS:,}): a parametric Bayesian model"),
        (rare >= RARE_SHARE, "copula",
         f"{rare:.0%} of a categorical column's rows in levels of fewer than {RARE_COUNT} rows: copula smooths "
         "rare levels (privacy first)"),
        (fam, "ctvae", f"{int(tr.get('families') or 0):,} families of {float(tr.get('family_mean') or 0):.1f} rows on "
                       f"average{' in time order' if tr.get('ordered') else ''}: family generator"),
        (n_rows >= DIFFUSION_MIN_ROWS and device("ddpm") != "cpu", "ddpm",
         f"{n_rows:,} rows and a GPU: tabular diffusion"),
        (cat >= CATEGORICAL_SHARE, "cart", f"{cat:.0%} of modelled columns categorical or boolean: sequential CART"),
        (n_rows >= NEURAL_MIN_ROWS, "tvae", f"{n_rows:,} rows (>= {NEURAL_MIN_ROWS:,}): variational autoencoder"),
        (True, "copula", "mostly numeric columns: Gaussian copula"),
    ]
    for cond, name, why in rules:
        if cond and name in available:
            return name, why
    # no rule's generator can model the table: the spec's own generator when it is allowed, else the first allowed
    own = (spec.get("synthesis") or {}).get("generator", DEFAULT)
    if not available:
        return None, "no allowed generator can model this table: the spec's generator is kept"
    return (own if own in available else available[0]), "no rule's generator can model this table"


def auto(spec, real, stats=None, pushed=()) -> Selection:
    g = config(spec)
    names = g["candidates"] or default_registry().names()
    sel = Selection("auto")
    for t in selectable(spec):
        avail = _compatible(spec, t, names, set(pushed))
        tr = table_traits(spec, t, real, stats)
        sel.traits[t] = tr
        name, why = auto_rule(spec, t, tr["rows"], avail, lambda n: _device(spec, n), traits=tr)
        if name is not None:
            sel.chosen[t] = name
        sel.reasons[t] = why
    return sel


def with_choice(spec: dict, chosen: dict) -> dict:
    """A copy of the spec with each table of `chosen` given that generator."""
    s = copy.deepcopy(spec)
    for t, name in chosen.items():
        s["tables"][t]["generator"] = name
    return s


def item_table(item: dict, tables) -> str | None:
    """The table a scorecard item belongs to: the longest table name that its `area` starts with,
    followed by '.', ':' or nothing (``invoice.total``, ``invoice: total = ...``, ``invoice``)."""
    a = str(item.get("area") or "")
    best = None
    for t in tables:
        if a == t or a.startswith(t + ".") or a.startswith(t + ":"):
            if best is None or len(t) > len(best):
                best = t
    return best


def _quick(items: list) -> tuple[float, int, float]:
    """(quick score 0-100, failed privacy items, arithmetic mean of the area scores) of scorecard items
    (relsynth.quality.score). The quick score is a geometric mean, so one area at 0 (a failed integrity
    item, which scores 0 or 1) makes it 0 for every candidate; the arithmetic mean of the areas still
    separates them and breaks such ties (Prop. 1935)."""
    from ..quality.score import from_scorecard
    norm = [{"area": "", "value": None, "limit": None, **i} for i in items]
    sc = from_scorecard({"scorecard": {"items": norm}}) if items else None
    score = float(sc["overall"]) if sc and sc["overall"] is not None else 0.0     # no item earns nothing
    areas = [float(v) for v in (sc or {}).get("areas", {}).values() if v is not None]
    return (score, sum(1 for i in items if i.get("metric") in PRIVACY_METRICS and not i.get("pass")),
            sum(areas) / len(areas) if areas else 0.0)


def _score(spec, real, stats, seeds, fit_sample_evaluate, tables=()) -> dict:
    """Mean quick score and most failed privacy items over the seeds, for the whole scorecard and for
    each of `tables` on its own items (items of no table count for every table)."""
    whole: list[float] = []
    whole_mean: list[float] = []
    priv: list[int] = []
    failed: list[float] = []
    per: dict[str, tuple[list[float], list[int], list[float]]] = {t: ([], [], []) for t in tables}
    base = int(spec["synthesis"].get("seed", 0))
    names = list(spec["tables"])
    for k in range(seeds):
        s = copy.deepcopy(spec)
        s["synthesis"]["seed"] = base + k
        rep = fit_sample_evaluate(s, real, stats)
        sc = rep.get("scorecard") or {}
        items = list(sc.get("items") or [])
        total = sc.get("total") or len(items)
        passed = sc.get("passed") or 0
        sw, pw, mw = _quick(items)
        whole.append(sw if total else 0.0)
        whole_mean.append(mw if total else 0.0)
        priv.append(pw)
        failed.append(total - passed)
        owner = [item_table(i, names) for i in items]
        for t in tables:
            st, pt, mt = _quick([i for i, o in zip(items, owner) if o in (t, None)])
            per[t][0].append(st)
            per[t][1].append(pt)
            per[t][2].append(mt)
    return {"score": round(sum(whole) / len(whole), 3), "privacy_failed": max(priv),
            "area_mean": round(sum(whole_mean) / len(whole_mean), 3),
            "failed": round(sum(failed) / len(failed), 2),
            "per_table": {t: {"score": round(sum(v[0]) / len(v[0]), 3), "privacy_failed": max(v[1]),
                              "area_mean": round(sum(v[2]) / len(v[2]), 3)}
                          for t, v in per.items()}}


def trial(spec, real, stats=None, pushed=(), fit_sample_evaluate=None) -> Selection:
    """Fit, sample and score each candidate on every selectable table it can model, choose per table by
    the ranking of the module docstring, and check a mixed choice against the best single candidate.
    fit_sample_evaluate(spec, real, stats) -> the raw evaluation report (relsynth.evaluate); the
    pipeline passes its own."""
    g = config(spec)
    tables = selectable(spec)
    sel = Selection("trial")
    if not tables:
        return sel
    names = g["candidates"] or default_registry().names()
    own = (spec.get("synthesis") or {}).get("generator", DEFAULT)
    order = {n: i for i, n in enumerate(names)}
    results = []
    for name in names:
        fits = [t for t in tables if name in _compatible(spec, t, [name], set(pushed))]
        if not fits:
            results.append({"generator": name, "error": "cannot model any table"})
            continue
        t0 = time.time()
        log.info("generator selection: trying %s on %d of %d table(s) with %d seed(s)", name, len(fits),
                 len(tables), g["seeds"])
        try:
            r = _score(with_choice(spec, dict.fromkeys(fits, name)), real, stats, g["seeds"], fit_sample_evaluate,
                       fits)
        except Exception as e:  # noqa: BLE001 - a candidate that fails is a result, not a crash
            results.append({"generator": name, "error": type(e).__name__ + ": " + str(e)[:300]})
            continue
        results.append({"generator": name, **r, "tables": fits, "seconds": round(time.time() - t0, 1)})
    ok = [r for r in results if "error" not in r]
    if not ok:
        raise GeneratorError("generator selection: no candidate could be fitted: "
                             + "; ".join(f"{r['generator']}: {r['error']}" for r in results))
    sel.candidates = results
    try:
        # what auto would choose among the same candidates: costs no fit, recorded for the agreement report
        a = auto(spec, real, stats, pushed)
        sel.auto, sel.traits = dict(a.chosen), dict(a.traits)
    except Exception as e:  # noqa: BLE001 - the record is informative; the trial's choice does not use it
        log.warning("generator selection: the auto choice could not be recorded (%s)", type(e).__name__)

    def rank(r, t=None):
        x = r if t is None else r["per_table"][t]
        return (x["privacy_failed"], -x["score"], -x.get("area_mean", 0.0), r["generator"] != own,
                order[r["generator"]])
    per_choice = {}
    for t in tables:
        cands = [r for r in ok if t in r["tables"]]
        if not cands:
            sel.reasons[t] = "no candidate can model this table: the spec's generator is kept"
            continue
        b = min(cands, key=lambda r: rank(r, t))
        per_choice[t] = b
        x = b["per_table"][t]
        sel.chosen[t] = b["generator"]
        sel.reasons[t] = (f"trial: {x['privacy_failed']} privacy item(s) of this table failed, quick score "
                          f"{x['score']:.1f} over {g['seeds']} seed(s)")
    best = min(ok, key=rank)
    picked = set(sel.chosen.values())
    comb = None
    if len(picked) > 1:
        # a mixed choice: score the combination, keep it only if it is at least as good as the best single
        log.info("generator selection: scoring the combination %s", sel.chosen)
        try:
            comb = _score(with_choice(spec, sel.chosen), real, stats, g["seeds"], fit_sample_evaluate)
            comb.pop("per_table", None)
        except Exception as e:  # noqa: BLE001 - a combination that fails falls back to the best single
            comb = {"error": type(e).__name__ + ": " + str(e)[:300]}
        sel.combined = {"chosen": dict(sel.chosen), **comb}
    elif picked and picked != {best["generator"]}:
        # every table preferred one generator g that is not the best on the whole scorecard: the choice is
        # g's own configuration, already scored, so it is compared with the best at no extra cost
        comb = next(r for r in ok if r["generator"] in picked)
    if comb is not None:
        kept = "error" not in comb and \
            (comb["privacy_failed"], -comb["score"], -comb.get("area_mean", 0.0)) <= \
            (best["privacy_failed"], -best["score"], -best.get("area_mean", 0.0))
        if sel.combined:
            sel.combined["kept"] = kept
        if not kept:
            why = (f"trial: the per-table choice scored below {best['generator']} on the whole scorecard "
                   f"({best['privacy_failed']} privacy item(s) failed, quick score {best['score']:.1f})")
            sel.chosen = {}
            for t in tables:
                if t in best["tables"]:
                    sel.chosen[t], sel.reasons[t] = best["generator"], why
                else:
                    sel.reasons[t] = f"{why}; {best['generator']} cannot model this table: the spec's generator is kept"
    for t in tables:
        if t not in sel.chosen and "kept" not in sel.reasons.get(t, ""):
            sel.reasons[t] = sel.reasons.get(t, "") + "; the spec's generator is kept"
    return sel


def evaluate_candidate(spec, real, stats):
    """Fit, draw and evaluate one candidate, privacy items included (the trial ranks on them)."""
    from ..data import coerce
    from ..engine import Synthesizer
    from ..evaluate import evaluate
    cand = Synthesizer(spec).fit(real, stats=stats)
    drawn = {t: coerce(df, spec["tables"][t]) for t, df in cand.sample(index=0).items()}
    return evaluate(spec, real, drawn, privacy=True, sample_log=cand.sample_log, real_stats=stats)


def apply(spec, real, stats=None) -> tuple[dict, Selection | None]:
    """(spec with the chosen generators, the decision) for the spec's mode; (spec, None) when off.
    Tables fitted from in-database statistics (the keys of `stats`) are checked as pushed down."""
    if config(spec)["mode"] == "off":
        return spec, None
    stats = stats or {}
    sel = select(spec, real, stats, set(stats), fit_sample_evaluate=evaluate_candidate)
    if sel is None:                                  # not reached: the mode is not off
        return spec, None
    return with_choice(spec, sel.chosen), sel


def select(spec, real, stats=None, pushed=(), fit_sample_evaluate=None) -> Selection | None:
    """The selection the spec asks for, or None when its mode is off."""
    mode = config(spec)["mode"]
    if mode == "off":
        return None
    t0 = time.time()
    sel = (auto(spec, real, stats, pushed) if mode == "auto"
           else trial(spec, real, stats, pushed, fit_sample_evaluate or evaluate_candidate))
    sel.seconds = time.time() - t0
    for t, name in sel.chosen.items():
        log.info("generator selection (%s): %s -> %s (%s)", mode, t, name, sel.reasons[t])
    return sel
