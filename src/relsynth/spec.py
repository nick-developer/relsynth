# SPDX-License-Identifier: Apache-2.0
"""Model specification: loading, defaults and validation.

The specification ("spec") is one YAML file that carries the technical model
(tables, columns, keys, foreign keys) and the business model (roles, hierarchies,
rules, privacy, scale).  See docs/input-spec.md for the reference.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

COLUMN_TYPES = {"id", "integer", "float", "categorical", "boolean", "date",
                "datetime", "text", "pii", "constant", "lookup", "binary", "sequence"}
TABLE_ROLES = {"entity", "fact", "view"}
REL_KINDS = {"many_to_one", "self_reference", "derived"}   # derived: internal (offset keys)
RULE_TYPES = {"check", "derive", "aggregate", "cumulative", "soft"}   # soft: internal (derive with holds < 1)
SOFT_VIOLATIONS = {"offset", "model"}
AGGREGATES = {"count", "sum", "min", "max", "mean", "exists", "count_distinct"}
PII_GENERATORS = {"email", "person_name", "phone", "uuid", "pattern"}

# G3 defaults (docs/proofs/sec_g3_smalldims.tex): prior rows of the table marginal in each
# segment marginal of an entity table, and the near-copy guard
SEGMENT_PRIOR_ROWS = 0.0      # off (2.1 output) by default (owner, 2026-11-16); auto = empirical Bayes (Prop. 1725)
SEGMENT_FLOOR_ROWS = 0.0      # privacy floor in rows of mass per segment (Prop. 1726); off by default (owner, 2026-11-15)
NEAR_COPY = "off"


DEFAULT_SYNTHESIS = {
    "seed": 7,
    # one posterior draw of every parameter per dataset (mode draw), or posterior
    # means (mode mean); datasets > 1 writes that many independent datasets
    "posterior": {"mode": "draw", "datasets": 1, "sample_seed": None},
    "scale": {"default": 1.0, "tables": {}},
    # what-if scenarios applied while a dataset is sampled (relsynth.scenarios, docs/scenarios.md):
    # the name of the scenario sampled (None: the fitted model as it is) and the definitions
    "scenario": None,
    "scenarios": {},
    "segments": {"default_cap": 8, "min_rows_per_segment": 20, "tables": {},
                 "stratify": "auto", "stratify_max_levels": 20, "stratify_max_cells": 5e7,
                 "attribute_strata": "auto", "tie_headers": True, "copied_budget_cells": 2e7},
    "gibbs": {"iterations": 120, "final_iterations": 30, "max_final_iterations": 120, "rhat_target": 1.1,
              "chains": 1, "merge": True},
    "copula": {"mode": "rank", "sample_rows": 1500, "iterations": 120, "max_iterations": 3000, "rhat_target": 1.1,
               "burn_in": 60, "lkj_eta": 2.0, "grid": 64, "min_rows": 80, "pooled_cells": 1e6,
               "mh_steps": 15, "mcse_z": 0.01},
    "marginals": {"bayesian_bootstrap": True, "dirichlet_prior": 0.25,
                  "max_levels": 200, "tail_trim": 0.0, "point_mass_knots": False, "min_dependence_rows": 5, "fd_bf": 100.0,
                  "joint_max_levels": 64, "joint_min_cramers_v": 0.3, "same_value_pairs": 0.0,
                  "discrete_int_max": 30, "max_obs": 20000,
                  "fd_sample_rows": 50000, "segment_prior_rows": SEGMENT_PRIOR_ROWS,
                  "segment_floor_rows": SEGMENT_FLOOR_ROWS, "segment_prior_mode": "shape"},
    "facts": {"min_group_rows": 30, "frailty": "auto", "frailty_threshold": 1.5,
              "pairs": "auto", "multiplicity": "auto", "count_model": "auto", "count_model_bf": 100.0,
              "group_fallback": "auto", "link_degree": "auto", "orphans": "drop", "orphans_min_rows": 30, "null_anchor": "drop",
              "link_degree_min_rows": 50.0, "frailty_min_rows": 30, "occupancy_z": -4.0, "occupancy_min_expected": 10.0,
              "dp_count_sweeps": 30,
              # G4: parent-segment totals of a count-model link follow the count law (Prop. 1783)
              "segment_totals": "auto", "segment_total_sweeps": 4, "dp_count_start": "draw",
              # rows whose partner key is NULL: modelled as a null level given the anchor (Prop. 1843)
              "null_partner": "auto",
              # role-playing extra links drawn jointly (Prop. 1870)
              "joint_links": "auto", "joint_links_bf": 100.0, "joint_links_max_levels": 4096},
    "structure": {"structural_prior": 0.9, "structural_pooling": 3.0, "beta_prior": 0.5,
                  "conditional_inclusion": "auto", "inclusion_min_expected": 10.0, "inclusion_fk_levels": True,
                  "inclusion_max_levels": 50, "inclusion_multiplicity": "bonferroni",
                  "participation": "auto", "participation_unique": True,
                  # links to small copied code lists drawn with the row's attributes or by segment
                  "code_links": "segments", "code_links_max_levels": 64,
                  # link_affinity matches as a hidden row attribute (Prop. 1871) or a share reached afterwards
                  "link_affinity": "rows"},
    "uniqueness": {"mh_sweeps": 20, "grain": "auto", "rake_rounds": 3, "free_parent_repair": "auto", "stratum_relabel": "on"},
    "trees": {"max_depth": "auto", "frailty": "auto"},
    "text": {"order": 3, "min_token_rows": 3, "max_copy_ngram": 8,  # nosec B105 - token counts, not passwords
             "backoff_strength": 2.0, "max_retries": 30},
    "rules": {"max_rejection_rounds": 25, "rake_max_levels": 50, "rake_max_cells": 2000, "balance_floor": "auto",
              "late": "enforce", "categorical_repair": "on", "donor_fill": "off", "derived_link_rules": "on",
              "scope_any_relabel": "on"},
    # effort spent repairing a draw before it is kept as it is (relsynth 1.0 constants)
    "repair": {"pair_tries": 200, "constraint_rounds": 200, "thin_rounds": 200, "tree_redraws": 40,
               "unique_code_rounds": 50, "participation_rounds": 4, "occupancy_rounds": 20},
    # thresholds that detect a structure in the source
    "detection": {"group_effect_share": 0.95, "scd_stable_share": 0.99, "scd_wellformed_share": 0.99,
                  "scd_max_versions": 50},
    # the scorecard: fixed tolerances (relsynth.evaluate.THRESHOLDS, overridable per key) and the
    # rows the association and discriminator metrics use
    "evaluation": {"thresholds": {}, "assoc_max_rows": 20000, "discriminator_rows": 5000,
                   # the quick DOMIAS check of `relsynth run` (relsynth.privacy.quick) and its sample of people
                   "privacy_check": True, "privacy_check_people": 3000,
                   # the universal score and grade (relsynth.quality.score; docs/metrics.md): null weights,
                   # bands and gates take the defaults (0.25 each; A>=90 ... E>=50; privacy fail -> D,
                   # integrity fail -> C, privacy not assessed -> C); the privacy report's context it judges
                   "score": {"weights": None, "bands": None, "gates": None, "privacy_context": "internal"}},
    # per-table settings {table: {copula: {...}, marginals: {...}, text: {...}}} (relsynth.settings)
    "per_table": {},
    # a settings file merged under this block (relsynth.settings; relative to the spec)
    "settings_file": None,
    # dp: differential privacy mode (relsynth.dp, docs/dp.md); None = off
    # near_copy (G3, relsynth.nearcopy): redraw entity rows closer to a real row than
    # its nearest distinct real neighbour (a distance rule, not a privacy guarantee)
    # binary columns (relsynth.binary, G4; default placeholder, approved by Cod3r 2026-11-13): none
    # keeps them NULL (2.1); placeholder writes a
    # valid tiny file of the source's MIME type padded to a length from the source's length
    # law; random writes random bytes of such a length.  Source bytes are never copied.
    "binary": {"generator": "placeholder"},
    "privacy": {"suppress_small_counts": 5, "dp": None, "near_copy": NEAR_COPY, "near_copy_ratio": 1.0,
                "near_copy_rounds": 20, "near_copy_max_rows": 20_000},
    # fit large fact tables from statistics computed in the database and a bounded
    # uniform sample (relsynth.pushdown); auto: facts with at least min_rows rows
    "pushdown": {"mode": "auto", "min_rows": 1_000_000, "sample_rows": 500_000},
    # generator plug-in of the attribute columns (relsynth.generators) and the
    # devices plug-ins may use (relsynth.compute); the default engine is CPU-only
    "generator": "copula",
    # generator selection (relsynth.generators.selection): off keeps the spec's choice (the
    # default, chosen by Cod3r 2026-11-21); auto picks per table by documented rules; trial fits,
    # samples and scores every candidate with `seeds` seeds and keeps the best (privacy first)
    "generator_selection": {"mode": "off", "seeds": 1, "candidates": None},
    "compute": {"preset": "cpu", "file": None, "overrides": {}},
    # processes the fit, the sample and the assessment may use (relsynth.parallel): auto is the
    # CPUs this process may run on (affinity and container limit); the output never depends on it
    "workers": "auto",
    # random streams: keyed (2.4 default, Cod3r 2026-12-08) gives every independent job (a table's
    # attribute fit, a segment's copula, a partition of a fact) its own stream keyed by labels that
    # name it, so jobs run in parallel with the same output for any worker count; sequential is the
    # single fitting stream of 2.3 and earlier (with runtime.executor none, the 2.3 draws byte for byte)
    "streams": "keyed",
    # where the facts of a dataset are generated (relsynth.runtime): auto (2.4 default) generates
    # them in partitions of about partition_rows rows, in this process with one worker and in a
    # pool of processes with more (the same output either way); none keeps the single-process
    # sampler of 1.0 to 2.3; local, process and spark choose the executor
    "runtime": {"executor": "auto", "workers": None, "partition_rows": 1_000_000, "start": None, "master": None},
}


class SpecError(ValueError):
    """The specification is invalid (CLI exit code 2)."""
    exit_code = 2


class _SpecLoader(yaml.SafeLoader):
    """yaml.SafeLoader without anchors and aliases: a few lines of aliases expand
    to billions of nodes (an alias bomb), and no spec needs them."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            ev = self.peek_event()
            raise SpecError(f"yaml aliases are not allowed in a spec (*{ev.anchor} at line {ev.start_mark.line + 1})")
        return super().compose_node(parent, index)


def read_yaml(path) -> dict:
    """A spec file (or any YAML the tools read back), aliases refused."""
    # _SpecLoader is a yaml.SafeLoader subclass that also refuses aliases
    try:
        return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_SpecLoader)  # noqa: S506  # nosec B506 - a SafeLoader subclass
    except yaml.YAMLError as e:
        raise SpecError(f"{path} is not valid YAML: {e}") from None


def read_spec(path) -> dict:
    """A spec file as a 1.0 spec mapping: an IR 2.0 document (it has `ir_version`)
    is lowered to the 1.0 spec the engine reads (relsynth.ir.v1)."""
    return from_ir(read_yaml(path))


def from_ir(doc):
    """doc itself when it is a 1.0 spec, else the 1.0 spec of an IR document."""
    from .ir import IRError, is_ir
    if not is_ir(doc):
        return doc
    from .ir.v1 import lower_for_engine
    try:
        return lower_for_engine(doc)
    except IRError as e:
        raise SpecError("Spec has errors:\n  - " + "\n  - ".join(e.errors)) from None


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_spec(path_or_dict) -> dict:
    from .ir import is_ir
    if isinstance(path_or_dict, dict):
        # an in-memory normalised spec passed back keeps the IR version it was read from
        ir_version = path_or_dict.get("ir_version") if is_ir(path_or_dict) else path_or_dict.get("_ir_version")
        path_or_dict = from_ir(path_or_dict)
        # private keys of an in-memory spec (a normalised spec passed back) are dropped
        raw = copy.deepcopy({k: v for k, v in path_or_dict.items() if not str(k).startswith("_")})
        # a normalised spec passed back keeps the folder its relative paths are read from
        base = Path(path_or_dict["_base_dir"]) if path_or_dict.get("_base_dir") else Path(".")
        errs = []
    else:
        p = Path(path_or_dict)
        doc = read_yaml(p)
        ir_version = doc.get("ir_version") if is_ir(doc) else None
        raw = from_ir(doc)
        base = p.parent
        if not isinstance(raw, dict):
            raise SpecError(f"Spec has errors:\n  - {p}: the spec must be a mapping")
        errs = [f"spec: key '{k}' is internal and cannot be set in a spec file" for k in raw if str(k).startswith("_")]
        raw = {k: v for k, v in raw.items() if not str(k).startswith("_")}
    from .settings import SettingsError, apply_file
    try:
        # the settings file (synthesis.settings_file or RELSYNTH_SETTINGS) under the spec's own block
        raw = apply_file(raw, base)
    except SettingsError as e:
        raise SpecError(str(e)) from None
    try:
        spec = normalise(raw)
    except SpecError as e:
        raise SpecError("Spec has errors:\n  - " + "\n  - ".join(errs + [str(e)])) from None
    spec["_base_dir"] = str(base.resolve())
    if ir_version is not None:
        # generators check the IR version they support (registry.check)
        spec["_ir_version"] = str(ir_version)
    errs += validate(spec)
    if errs:
        raise SpecError("Spec has errors:\n  - " + "\n  - ".join(errs))
    return spec


def normalise(raw: dict) -> dict:
    spec = copy.deepcopy(from_ir(raw))
    spec.setdefault("version", 1)
    spec.setdefault("relationships", [])
    spec.setdefault("rules", [])
    if not isinstance(spec["rules"], list) or not all(isinstance(r, dict) for r in spec["rules"]):
        raise SpecError("rules must be a list of mappings")
    for r in spec["rules"]:
        # a derive rule that holds on a share of rows only (an age computed to one
        # reference date on 99 % of rows) is a soft rule: a Bayesian mixture of the
        # identity and a violation model, and its column stays modelled
        if r.get("type") == "derive" and r.get("holds") is not None and float(r["holds"]) < 1:
            r["type"] = "soft"
    if not isinstance(spec.get("synthesis") or {}, dict):
        raise SpecError(f"synthesis must be a mapping, not {type(spec['synthesis']).__name__}")
    spec["synthesis"] = deep_merge(DEFAULT_SYNTHESIS, spec.get("synthesis") or {})
    pdm = spec["synthesis"].get("pushdown")
    if isinstance(pdm, dict) and isinstance(pdm.get("mode"), bool):
        # YAML 1.1 reads an unquoted on / off as true / false
        pdm["mode"] = "on" if pdm["mode"] else "off"
    gsm = spec["synthesis"].get("generator_selection")
    if isinstance(gsm, dict) and gsm.get("mode") is False:
        gsm["mode"] = "off"                          # the same YAML 1.1 reading of an unquoted off
    sr = spec["synthesis"].get("rules")
    if isinstance(sr, dict) and isinstance(sr.get("categorical_repair"), bool):
        sr["categorical_repair"] = "on" if sr["categorical_repair"] else "off"   # unquoted on / off
    if isinstance(sr, dict) and isinstance(sr.get("derived_link_rules"), bool):
        sr["derived_link_rules"] = "on" if sr["derived_link_rules"] else "off"   # unquoted on / off
    su = (spec.get("synthesis") or {}).get("uniqueness")
    if isinstance(su, dict) and isinstance(su.get("stratum_relabel"), bool):
        su["stratum_relabel"] = "on" if su["stratum_relabel"] else "off"   # unquoted on / off
    if isinstance(sr, dict) and isinstance(sr.get("scope_any_relabel"), bool):
        sr["scope_any_relabel"] = "on" if sr["scope_any_relabel"] else "off"   # unquoted on / off
    if isinstance(sr, dict) and isinstance(sr.get("donor_fill"), bool):
        sr["donor_fill"] = "on" if sr["donor_fill"] else "off"   # unquoted on / off
    sf = spec["synthesis"].get("facts")
    if isinstance(sf, dict) and sf.get("joint_links") is False:
        sf["joint_links"] = "off"
    for t_ in (spec.get("tables") or {}).values() if isinstance(spec.get("tables"), dict) else ():
        fa = t_.get("fact") if isinstance(t_, dict) else None
        if isinstance(fa, dict) and fa.get("joint_links") is False:
            fa["joint_links"] = "off"
    if not isinstance(spec.get("tables") or {}, dict):
        raise SpecError("tables must be a mapping {table name: table}")
    if not isinstance(spec["relationships"], list) or not all(isinstance(r, dict) for r in spec["relationships"]):
        raise SpecError("relationships must be a list of mappings")
    for tname, t in spec.get("tables", {}).items():
        if not isinstance(t, dict):
            raise SpecError(f"tables.{tname} must be a mapping (role, columns, ...), not {type(t).__name__}")
        t.setdefault("role", "entity")
        t.setdefault("columns", {})
        g = t.get("generator")
        if isinstance(g, dict) and set(g) == {"name"}:
            t["generator"] = g["name"]          # {name: cart} and cart are the same choice
        if not isinstance(t["columns"], dict):
            raise SpecError(f"tables.{tname}.columns must be a mapping {{column: type}}")
        for cname, c in list(t["columns"].items()):
            if isinstance(c, str):
                if c.startswith("lookup:"):
                    t["columns"][cname] = c = {"type": "lookup", "lookup": c[len("lookup:"):].strip()}
                else:
                    t["columns"][cname] = c = {"type": c}
            if not isinstance(c, dict):
                raise SpecError(f"tables.{tname}.columns.{cname}: a column is a type name (integer) or a mapping "
                                f"{{type: integer, ...}}, not a {type(c).__name__} ({c!r})")
            c.setdefault("nullable", True)
        u = t.get("unique") or []
        if u and all(isinstance(x, str) for x in u):
            u = [u]
        # full keys: lists of columns; partial keys (a filtered unique index):
        # {columns: [...], where: "<rule expression>"}
        t["partial_unique"] = [{"columns": list(x["columns"]), "where": str(x["where"])}
                               for x in list(t.get("partial_unique") or []) + list(u)
                               if isinstance(x, dict) and x.get("where")]
        t["unique"] = [list(x["columns"] if isinstance(x, dict) else x) for x in u
                       if not (isinstance(x, dict) and x.get("where"))]
        if t["role"] == "fact":
            t.setdefault("fact", {})
        if t.get("group_effects"):
            # one value per group shared by its rows: {column, by: [columns or fk.col paths]}
            t["group_effects"] = [{"column": g.get("column"),
                                   "by": [g["by"]] if isinstance(g.get("by"), str) else list(g.get("by") or [])}
                                  for g in t["group_effects"]]
        if t.get("unknown_members") is not None and not isinstance(t["unknown_members"], list):
            t["unknown_members"] = [t["unknown_members"]]
        if t.get("link_affinity"):
            # two links that point at matching parents more often than by chance
            t["link_affinity"] = [{"match": list(x.get("match") or []),
                                   **({"share": float(x["share"])} if x.get("share") is not None else {}),
                                   **({"model": x["model"]} if x.get("model") is not None else {})}
                                  for x in t["link_affinity"]]
        if t.get("dimensions"):
            t["dimensions"] = [{"key": d["key"], "columns": list(d.get("columns") or []),
                                **({"anchor": d["anchor"]} if d.get("anchor") else {})} for d in t["dimensions"]]
    for r in spec["relationships"]:
        r.setdefault("kind", "self_reference" if r.get("child") == r.get("parent") else "many_to_one")
        if isinstance(r.get("within"), str):
            # the parent row belongs to the row's own key: {own column: parent column}
            r["within"] = {r["within"]: r["within"]}
        ck = r.get("child_key")
        if isinstance(ck, (list, tuple)):
            r["child_key"] = list(ck)
            r["composite"] = True
            r.setdefault("parent_key", list(ck))
            r["parent_key"] = list(r["parent_key"]) if isinstance(r["parent_key"], (list, tuple)) else [r["parent_key"]]
            r.setdefault("name", f"{r.get('child')}.({'+'.join(ck)})->{r.get('parent')}")
        else:
            r["composite"] = False
            if r.get("parent") in spec.get("tables", {}):
                r.setdefault("parent_key", spec["tables"][r["parent"]].get("primary_key"))
            r.setdefault("name", f"{r.get('child')}.{ck}->{r.get('parent')}")
    # fact.anchor / fact.partner may name a relationship or a foreign-key column
    # instead of a table: needed when one table plays two roles (order date and ship
    # date both into the calendar).  Stored as the table plus the key column.
    for tname, t in spec.get("tables", {}).items():
        f = t.get("fact") if isinstance(t.get("fact"), dict) else None
        if not f:
            continue
        for k in ("anchor", "partner"):
            v = f.get(k)
            if v is None or v in spec.get("tables", {}):
                continue
            r = next((r for r in spec["relationships"] if r.get("child") == tname and not r.get("composite")
                      and v in (r.get("name"), r.get("child_key"))), None)
            if r is not None:
                f[k], f[f"{k}_key"] = r["parent"], r["child_key"]
    return spec


def null_path_link(spec, t, c):
    """The relationship that draws lookup key t.c on rows whose path key is null
    (`on_null_path: link`), or None."""
    cs = spec["tables"][t]["columns"].get(c) or {}
    if cs.get("type") != "lookup" or cs.get("on_null_path") != "link" or not isinstance(cs.get("lookup"), str):
        return None
    return next((r for r in spec.get("relationships", []) if r.get("child") == t and r.get("child_key") == c
                 and r.get("kind", "many_to_one") == "many_to_one" and not r.get("composite")), None)


def _validate_on_null_path(spec, tname, cname, c):
    v = c.get("on_null_path")
    if v is None or v == "null":
        return []
    where = f"{tname}.{cname}: on_null_path"
    if v != "link":
        return [f"{where} must be null or link"]
    if c.get("type") != "lookup" or not isinstance(c.get("lookup"), str):
        return [f"{where} needs a lookup column with a path 'fk.col' (not a keyed lookup)"]
    if c.get("map") is not None:
        return [f"{where} cannot be used with map (mapped values are not keys of a parent)"]
    if null_path_link(spec, tname, cname) is None:
        return [f"{where} link needs a relationship from {tname}.{cname} to the table its keys point at"]
    if str(c["lookup"]).split(".")[0] == cname:
        return [f"{where}: the lookup path cannot start at the column itself"]
    return []


def _validate_within(spec, tname):
    errs = []
    for r in spec.get("relationships", []):
        w = r.get("within")
        if r.get("child") != tname or w is None:
            continue
        where = f"{r.get('name', tname)}: within"
        if not isinstance(w, dict) or len(w) != 1:
            errs.append(f"{where} must be a column of {tname} or one {{column: parent column}} pair")
            continue
        if r.get("composite") or r.get("kind") != "many_to_one":
            errs.append(f"{where} needs a single-column many-to-one link")
            continue
        (own, pcol), = w.items()
        if not isinstance(own, str) or not isinstance(pcol, str):
            errs.append(f"{where}: both sides of the pair must be column names")
            continue
        pt = spec["tables"].get(r.get("parent"), {}).get("columns", {})
        if own not in spec["tables"][tname]["columns"] or own == r.get("child_key"):
            errs.append(f"{where}: {own} is not another column of {tname}")
        elif pcol not in pt:
            errs.append(f"{where}: {pcol} is not a column of {r.get('parent')}")
        else:
            # the redraw runs before keys are derived: a key computed from others would undo it
            # (a lookup or an offset key), and a computed own key would be compared stale
            cols = spec["tables"][tname]["columns"]
            for c, what in ((r["child_key"], "link"), (own, "own key")):
                cs = cols.get(c)
                if isinstance(cs, dict) and cs.get("type") == "lookup" or isinstance(cs, str) and cs.startswith("lookup"):
                    errs.append(f"{where}: the {what} {c} is a lookup column; within needs columns drawn as links")
            if r.get("offset_from") is not None:
                errs.append(f"{where}: {r['child_key']} is an offset key (offset_from); within cannot move it")
            # targets of derive rules (the left side of 'col = expr'; a malformed rule is reported elsewhere)
            derived = {x["expr"].split("=", 1)[0].strip() for x in spec.get("rules", [])
                       if x.get("table") == tname and x.get("type") == "derive" and isinstance(x.get("expr"), str)
                       and "=" in x["expr"]}
            for c, what in ((r["child_key"], "link"), (own, "own key")):
                cs = cols.get(c)
                if c in derived or isinstance(cs, dict) and any(cs.get(k) for k in ("offset_from", "ratio_of")):
                    errs.append(f"{where}: the {what} {c} is computed (derive rule, offset_from or ratio_of); "
                                "within needs columns drawn as links")
            # another within link of the table moves the own key after this one is checked
            if any(x is not r and x.get("child") == tname and x.get("within") and x.get("child_key") == own
                   for x in spec.get("relationships", [])):
                errs.append(f"{where}: the own key {own} is itself moved by another within link; chained "
                            "within links are not supported")
            uq = spec["tables"][tname].get("unique") or []
            uq = [uq] if uq and all(isinstance(x, str) for x in uq) else uq
            if any(isinstance(k, (list, tuple)) and r["child_key"] in k for k in uq):
                errs.append(f"{where}: {r['child_key']} is part of a unique key, which the redraw could break")
            h = (spec["tables"][tname].get("fact") or {}).get("header")
            if isinstance(h, dict):
                hc = set(h.get("columns") or []) | {h.get("key")}
                if (r["child_key"] in hc) != (own in hc):
                    errs.append(f"{where}: {r['child_key']} and {own} must both be fact.header columns or both "
                                "line columns")
    return errs


def simple_fks(spec, t):
    """Single-column many-to-one relationships of table t."""
    return [r for r in spec.get("relationships", [])
            if r.get("child") == t and r.get("kind") == "many_to_one" and not r.get("composite")]


def path_fks(spec, t):
    """Single-column references of table t that lookup paths can follow: modelled
    many-to-one links and keys derived from another key (offsets)."""
    return [r for r in spec.get("relationships", [])
            if r.get("child") == t and r.get("kind") in ("many_to_one", "derived") and not r.get("composite")]


def resolve_path(spec, t, path):
    """Follow 'fk.col' or 'fk.fk2.col' from table t.  Returns [(table, fk relationship), ...]
    and the final (table, column), or raises SpecError."""
    parts = path.split(".")
    hops, cur = [], t
    for fk in parts[:-1]:
        r = next((r for r in path_fks(spec, cur) if r["child_key"] == fk), None)
        if r is None:
            raise SpecError(f"{t}: '{path}': {fk} is not a foreign key of {cur}")
        hops.append(r)
        cur = r["parent"]
    col = parts[-1]
    if col not in spec["tables"][cur]["columns"]:
        raise SpecError(f"{t}: '{path}': {cur} has no column {col}")
    return hops, (cur, col)


def table_edges(spec):
    """(child, parent) pairs between different tables, composite keys and facts included."""
    return [(r["child"], r["parent"]) for r in spec.get("relationships", [])
            if r.get("kind") == "many_to_one" and r.get("child") in spec["tables"]
            and r.get("parent") in spec["tables"] and r["child"] != r["parent"]]



def _order_type(spec, t, c, depth=0):
    """The type of a scoped rule's order column; a lookup (a header column carried onto its lines
    when a header is split) has the type of the column it reads."""
    cs = spec["tables"][t]["columns"][c]
    ty = cs.get("type")
    if ty == "lookup" and isinstance(cs.get("lookup"), str) and depth < 8:
        try:
            _, (pt, pc) = resolve_path(spec, t, cs["lookup"])
        except (KeyError, ValueError, SpecError):
            return ty
        if pc in spec["tables"].get(pt, {}).get("columns", {}):
            return _order_type(spec, pt, pc, depth + 1)
    return ty

def validate(spec: dict, keys: bool = True) -> list[str]:
    from .schema import check_keys
    # unknown keys (typos) are errors, with the closest valid key as a hint; the
    # engine re-validates its internal plan (which adds private keys) with keys=False
    errs = check_keys(spec) if keys else []
    if keys:
        from .settings import validate as validate_settings
        errs += validate_settings(spec.get("synthesis") or {})
    user = keys
    tables = spec.get("tables") or {}
    if not tables:
        errs.append("no tables declared")
    rels = spec.get("relationships", [])
    errs += _validate_io(spec)
    for tname in tables:
        bad = _bad_name(tname)
        if bad:
            errs.append(f"table name {tname!r}: {bad} (table names become file names)")
    for tname, t in tables.items():
        if t.get("mode", "synthesize") not in ("synthesize", "copy"):
            errs.append(f"{tname}: mode must be synthesize or copy")
        if t.get("mode") == "copy":
            if t["role"] != "entity":
                errs.append(f"{tname}: only entity (reference) tables can be copied")
            for r in rels:
                if r.get("child") == tname and r.get("parent") in tables and r["parent"] != tname \
                        and tables[r["parent"]].get("mode") != "copy":
                    errs.append(f"{tname}: a copied table can only reference copied tables ({r['parent']} is synthesised)")
        if t["role"] not in TABLE_ROLES:
            errs.append(f"{tname}: role must be one of {sorted(TABLE_ROLES)}")
        pk = t.get("primary_key")
        referenced = any(r.get("parent") == tname and r.get("child") != tname for r in rels)
        if t["role"] == "entity" and not pk and not (t.get("mode") == "copy" and not referenced):
            errs.append(f"{tname}: entity tables need a primary_key (a copied reference table without one "
                        "may be read by keyed lookups but not referenced by foreign keys)")
        if t["role"] == "view":
            errs += _validate_view(spec, tname, t)
        if t.get("key_order") is not None:
            if t["role"] != "entity" or t["key_order"] not in t["columns"]:
                errs.append(f"{tname}: key_order must name a column of an entity table")
        for g in t.get("group_effects", []):
            c = g.get("column")
            if c not in t["columns"] or t["columns"][c]["type"] in ("id", "lookup", "pii", "text", "binary"):
                errs.append(f"{tname}: group_effects column {c} must be a modelled column (not a key, lookup or text)")
            if not g["by"]:
                errs.append(f"{tname}: group_effects on {c} needs 'by' (the columns that define a group)")
            for b in g["by"]:
                if "." in str(b):
                    try:
                        resolve_path(spec, tname, str(b))
                    except (SpecError, KeyError) as e:
                        errs.append(f"{tname}: group_effects by {b}: {e}")
                elif b not in t["columns"]:
                    errs.append(f"{tname}: group_effects by {b} is not a column of {tname}")
                elif b == c:
                    errs.append(f"{tname}: group_effects column {c} cannot group by itself")
        for la in t.get("link_affinity", []):
            m = la["match"]
            if len(m) != 2 or "." not in str(m[1]):
                errs.append(f"{tname}: link_affinity match needs two paths, the second through the link to move "
                            "(e.g. [CustomerKey.GeoAreaKey, StoreKey.GeoAreaKey])")
                continue
            for x in m:
                if "." in str(x):
                    try:
                        resolve_path(spec, tname, str(x))
                    except (SpecError, KeyError) as e:
                        errs.append(f"{tname}: link_affinity {x}: {e}")
                elif x not in t["columns"]:
                    errs.append(f"{tname}: link_affinity {x} is not a column of {tname}")
            if str(m[1]).count(".") != 1:
                errs.append(f"{tname}: link_affinity {m[1]} must be a column of a direct parent (one link)")
            if la.get("share") is not None and not 0 <= la["share"] <= 1:
                errs.append(f"{tname}: link_affinity share must be in [0, 1]")
            if la.get("model") is not None and la["model"] not in ("rows", "share"):
                errs.append(f"{tname}: link_affinity model must be rows or share")
        br = t.get("bridge")
        if br is not None:
            if not isinstance(br, dict) or br.get("group") not in t["columns"] or br.get("weight") not in t["columns"]:
                errs.append(f"{tname}: bridge needs group (the column whose rows share the weights) and weight "
                            "(a number column of the table)")
            elif t["columns"][br["weight"]]["type"] not in ("float", "integer"):
                errs.append(f"{tname}: bridge weight {br['weight']} must be a number column")
        if t.get("unknown_members"):
            if t["role"] != "entity" or not pk:
                errs.append(f"{tname}: unknown_members need an entity table with a primary key")
        for cname, c in t["columns"].items():
            d = c.get("distribution")
            if d is None:
                continue
            need = {"fixed": ["value"], "categorical": ["probabilities"], "uniform": ["min", "max"],
                    "normal": ["mean", "sd"], "lognormal": ["mean", "sd"], "poisson": ["mean"],
                    "date_range": ["start", "end"], "sequence": [], "empirical": []}
            if not isinstance(d, dict) or d.get("kind") not in need:
                errs.append(f"{tname}.{cname}: distribution needs kind: one of {sorted(need)}")
                continue
            miss = [k for k in need[d["kind"]] if d.get(k) is None]
            if miss:
                errs.append(f"{tname}.{cname}: distribution {d['kind']} needs {miss}")
            if d["kind"] == "categorical" and isinstance(d.get("probabilities"), dict) and \
                    (any(float(p) < 0 for p in d["probabilities"].values()) or sum(map(float, d["probabilities"].values())) <= 0):
                errs.append(f"{tname}.{cname}: categorical probabilities must be >= 0 with a positive sum")
            if c["type"] in ("id", "lookup", "pii", "text", "binary", "sequence"):
                errs.append(f"{tname}.{cname}: a distribution can be set on modelled columns only, not {c['type']}")
        sc = t.get("scd")
        if sc is not None:
            if t["role"] != "entity" or not isinstance(sc, dict):
                errs.append(f"{tname}: scd is supported on entity (dimension) tables, as a mapping")
            else:
                if sc.get("type", 2) != 2:
                    errs.append(f"{tname}: scd type {sc.get('type')} is not supported (type 2 is; types 0 and 1 need "
                                "no setting: one row per key)")
                for k in ("natural_key", "valid_from"):
                    if sc.get(k) not in t["columns"]:
                        errs.append(f"{tname}: scd {k} must name a column")
                if sc.get("valid_to") is not None and sc["valid_to"] not in t["columns"]:
                    errs.append(f"{tname}: scd valid_to must name a column")
                if isinstance(sc.get("stable"), list):
                    for c in sc["stable"]:
                        if c not in t["columns"]:
                            errs.append(f"{tname}: scd stable column {c} is not a column")
                cur = sc.get("current")
                if cur is not None and (not isinstance(cur, dict) or cur.get("column") not in t["columns"]):
                    errs.append(f"{tname}: scd current must be {{column, value, other}} with a column of {tname}")
                elif isinstance(cur, dict) and set(cur) - {"column", "value", "other"}:
                    errs.append(f"{tname}: unknown scd current keys {sorted(set(cur) - {'column', 'value', 'other'})} "
                                "(allowed: column, value, other)")
                bad = set(sc) - {"type", "natural_key", "valid_from", "valid_to", "stable", "current"}
                if bad:
                    errs.append(f"{tname}: unknown scd keys {sorted(bad)}")
        for d in t.get("dimensions", []):
            if t["role"] != "entity":
                errs.append(f"{tname}: dimensions are supported on entity tables")
            for c in [d.get("key")] + d["columns"]:
                if c not in t["columns"]:
                    errs.append(f"{tname}: dimension column {c} is not a column")
            is_link = any(r.get("child") == tname and r.get("child_key") == d.get("key") for r in rels)
            if d.get("key") == pk or (is_link and d.get("anchor") != d.get("key")):
                # a link may be the key only when self-anchored: the link is drawn as usual and
                # the columns it determines (another link, a code) are read from its observed rows
                errs.append(f"{tname}: dimension key {d.get('key')} must be a plain column, or a link with "
                            f"anchor: {d.get('key')} (not the primary key)")
            if not d["columns"]:
                errs.append(f"{tname}: dimension {d.get('key')} needs the columns it determines")
            if d.get("anchor") is not None and d["anchor"] not in d["columns"] and d["anchor"] != d.get("key"):
                errs.append(f"{tname}: dimension anchor {d['anchor']} must be one of its columns or its key")
        if pk and pk not in t["columns"]:
            errs.append(f"{tname}: primary_key {pk} is not a declared column")
        for pu in t.get("partial_unique", []):
            if t["role"] != "fact":
                errs.append(f"{tname}: partial unique keys (with 'where') are supported on fact tables")
            for c in pu["columns"]:
                if c not in t["columns"]:
                    errs.append(f"{tname}: unique key column {c} is not a declared column")
            try:
                from .expr import names_in
                for nme in names_in(pu["where"]):
                    if "." in nme:
                        resolve_path(spec, tname, nme)
                    elif nme not in t["columns"]:
                        errs.append(f"{tname}: unique-key filter uses {nme}, not a column")
            except (SpecError, ValueError, SyntaxError) as e:
                errs.append(f"{tname}: unique-key filter: {e}")
        for u in t.get("unique", []):
            for c in u:
                if c not in t["columns"]:
                    errs.append(f"{tname}: unique key column {c} is not a declared column")
        for cname, c in t["columns"].items():
            if c.get("type") not in COLUMN_TYPES:
                errs.append(f"{tname}.{cname}: type {c.get('type')!r} not in {sorted(COLUMN_TYPES)}")
            if c.get("type") == "pii":
                g = (c.get("pii") or {}).get("generator")
                if g not in PII_GENERATORS:
                    errs.append(f"{tname}.{cname}: pii.generator must be one of {sorted(PII_GENERATORS)}")
            if c.get("binary") is not None:
                bo = c["binary"]
                if c.get("type") != "binary":
                    errs.append(f"{tname}.{cname}: binary options apply to binary columns only")
                elif not isinstance(bo, dict):
                    errs.append(f"{tname}.{cname}: binary must be a mapping {{generator, mime}}")
                else:
                    if bo.get("generator", "none") not in ("none", "placeholder", "random"):
                        errs.append(f"{tname}.{cname}: binary.generator must be one of none, placeholder, random")
                    if bo.get("mime") is not None and not isinstance(bo["mime"], str):
                        errs.append(f"{tname}.{cname}: binary.mime must be a MIME type such as image/png")
            if c.get("type") == "text":
                to = c.get("text") or {}
                cond = to.get("condition_on")
                for cc in ([cond] if isinstance(cond, str) else list(cond or [])):
                    if cc not in t["columns"]:
                        errs.append(f"{tname}.{cname}: text.condition_on {cc} is not a column")
                if to.get("method", "ngram") not in ("ngram", "lm", "pe"):
                    errs.append(f"{tname}.{cname}: text.method must be ngram, lm or pe")
                dpc = (to.get("dp") or {}).get("unit_column")
                if to.get("dp") and dpc not in t["columns"]:
                    errs.append(f"{tname}.{cname}: text.dp.unit_column {dpc} is not a column")
                if to.get("method") == "pe" and not to.get("dp"):
                    errs.append(f"{tname}.{cname}: text.method pe needs text.dp")
            if c.get("type") == "lookup" and isinstance(c.get("lookup"), dict):
                errs += _validate_keyed(spec, tname, cname, c["lookup"])
            elif c.get("type") == "lookup":
                if not c.get("lookup") or "." not in str(c.get("lookup")):
                    errs.append(f"{tname}.{cname}: lookup needs a path like 'fk_column.parent_column'")
                else:
                    try:
                        resolve_path(spec, tname, c["lookup"])
                    except SpecError as e:
                        errs.append(f"{tname}.{cname}: {e}")
        errs += _validate_within(spec, tname)
        for cname, c in t["columns"].items():
            errs += _validate_on_null_path(spec, tname, cname, c)
            if c.get("map") is not None and (c.get("type") != "lookup" or not isinstance(c["map"], dict)):
                errs.append(f"{tname}.{cname}: map needs a lookup column and a mapping {{value: mapped value}}")
            if c.get("offset_from") is not None:
                # the base is a column of the table, or a path through its foreign keys to a
                # parent's column (an order line's ship date from its order's date); a base that
                # is itself an offset chains (receipt = ship + gap, ship = order date + gap): the
                # derive rules are applied in dependency order and a cycle is refused
                of = str(c["offset_from"])
                b, path_err = None, None
                if "." in of:
                    try:
                        _, (bt, bc) = resolve_path(spec, tname, of)
                        b = spec["tables"][bt]["columns"][bc]
                    except SpecError as e:
                        path_err = str(e)
                    except KeyError as e:
                        # a relationship on the path names a table the spec does not declare
                        # (reported again by the relationship checks)
                        path_err = f"'{of}' passes through undeclared table {e.args[0]}"
                else:
                    b = t["columns"].get(of)
                if path_err is not None:
                    errs.append(f"{tname}.{cname}: offset_from: {path_err}")
                elif c.get("type") not in ("date", "datetime", "integer", "float"):
                    errs.append(f"{tname}.{cname}: offset_from needs a date, datetime or number column")
                elif of == cname or b is None or b.get("type") not in ("date", "datetime", "integer", "float",
                                                                         "lookup"):
                    errs.append(f"{tname}.{cname}: offset_from {of} must be another date or number column of "
                                f"{tname} or a path 'fk.column' to one in a parent table")
            if c.get("offset_fallback") is not None:
                fb = str(c["offset_fallback"])
                fcol = None
                try:
                    if "." in fb:
                        _, (ft, fc) = resolve_path(spec, tname, fb)
                        fcol = spec["tables"][ft]["columns"][fc]
                    else:
                        fcol = t["columns"].get(fb)
                except (SpecError, KeyError):
                    fcol = None
                if c.get("offset_from") is None or c.get("type") not in ("date", "datetime"):
                    errs.append(f"{tname}.{cname}: offset_fallback needs a date or datetime column with offset_from")
                elif fb == cname or fcol is None or fcol.get("type") not in ("date", "datetime", "integer", "float",
                                                                              "lookup"):
                    errs.append(f"{tname}.{cname}: offset_fallback {fb} must be another date or number column of "
                                f"{tname} or a path 'fk.column' to one in a parent table")
            if c.get("offset_base") is not None and (c.get("offset_base") not in ("auto", "year", "days")
                                                     or c.get("offset_from") is None):
                errs.append(f"{tname}.{cname}: offset_base must be auto, year or days, on a column with offset_from")
            if c.get("ratio_of") is not None:
                if c.get("type") not in ("float", "integer"):
                    errs.append(f"{tname}.{cname}: ratio_of needs a number column")
                ro = str(c["ratio_of"])
                if "." in ro:
                    try:
                        resolve_path(spec, tname, ro)
                    except SpecError as e:
                        errs.append(f"{tname}.{cname}: ratio_of: {e}")
                elif ro not in t["columns"] or ro == cname:
                    errs.append(f"{tname}.{cname}: ratio_of {ro} is not another column of {tname}")
                sa = c.get("ratio_same_as")
                if sa is not None and (sa not in t["columns"] or t["columns"][sa].get("ratio_of") is None
                                       or t["columns"][sa].get("ratio_same_as") is not None):
                    errs.append(f"{tname}.{cname}: ratio_same_as {sa} must be a ratio column of {tname} "
                                "with its own factor")
            if c.get("type") == "sequence" and c.get("start") is not None and not isinstance(c["start"], int):
                errs.append(f"{tname}.{cname}: sequence start must be an integer (0 or 1)")
            if c.get("type") == "sequence":
                if t["role"] != "fact":
                    errs.append(f"{tname}.{cname}: sequence columns (1..n within a key) are supported on facts")
                if c.get("within") not in t["columns"]:
                    errs.append(f"{tname}.{cname}: a sequence needs 'within: <column>' (e.g. the order number)")
        if t["role"] == "fact" and t["fact"].get("header"):
            h = t["fact"]["header"]
            if not isinstance(h, dict) or h.get("key") not in t["columns"]:
                errs.append(f"{tname}: fact.header needs 'key: <column>' (the order or document number)")
            else:
                hc = list(h.get("columns") or [])
                if not hc:
                    errs.append(f"{tname}: fact.header needs 'columns: [...]' (values shared by all rows of a key)")
                for c in hc + ([h["line_number"]] if h.get("line_number") else []):
                    if c not in t["columns"]:
                        errs.append(f"{tname}: fact.header column {c} is not a column")
                if h["key"] in hc or (h.get("line_number") and h["line_number"] in hc):
                    errs.append(f"{tname}: fact.header.columns must not contain the key or the line number")
                if any(r.get("child") == tname and r.get("composite") for r in rels):
                    errs.append(f"{tname}: a fact with a header cannot itself be nested in another fact")
        if t["role"] == "fact":
            f = t["fact"]
            dims = [r["parent"] for r in rels if r.get("child") == tname]
            if not dims:
                errs.append(f"{tname}: fact table has no many_to_one relationships")
            if f.get("anchor") and f["anchor"] not in dims:
                errs.append(f"{tname}: fact.anchor {f['anchor']} is not one of its parents {dims}")
            for k in ("anchor", "partner") if user else ():
                # anchor_key / partner_key: set by normalise from a key column or relationship name
                if f.get(f"{k}_key") is not None and not any(
                        r.get("child") == tname and r.get("parent") == f.get(k) and r.get("child_key") == f[f"{k}_key"]
                        for r in rels):
                    errs.append(f"{tname}: fact.{k}_key {f[f'{k}_key']} is not a key of {tname} that references "
                                f"fact.{k} {f.get(k)} (name the key column in fact.{k} instead)")
            tc = f.get("time_column")
            if tc and tc not in t["columns"]:
                errs.append(f"{tname}: fact.time_column {tc} is not a column")
            if f.get("time_bucket", "month") not in ("day", "week", "month", "quarter", "year"):
                errs.append(f"{tname}: fact.time_bucket must be day/week/month/quarter/year")
            for k, allowed in (("pairs", ("auto", "poisson", "occupancy")),
                               ("multiplicity", ("auto", "none", "partner", "anchor", "block")),
                               ("count_model", ("auto", "poisson", "dp")),
                               ("group_fallback", ("auto", "anchor", "partner")),
                               ("link_degree", ("auto", "segment", "dp")),
                               ("joint_links", ("auto", "off")),
                               ("orphans", ("drop", "keep")),
                               ("null_anchor", ("drop", "keep"))):
                if k in f and f[k] not in allowed:
                    errs.append(f"{tname}: fact.{k} must be one of {list(allowed)}")
    seen_fk = set()
    for r in rels:
        c, p = r.get("child"), r.get("parent")
        if c not in tables or p not in tables:
            errs.append(f"relationship {r.get('name')}: unknown table")
            continue
        if r["kind"] not in REL_KINDS:
            errs.append(f"relationship {r['name']}: kind must be one of {sorted(REL_KINDS)}")
        if r.get("composite"):
            if r["kind"] != "many_to_one":
                errs.append(f"relationship {r['name']}: composite keys are only supported for many_to_one")
            if len(r["child_key"]) != len(r["parent_key"]):
                errs.append(f"relationship {r['name']}: child_key and parent_key need the same length")
            for ck in r["child_key"]:
                if "." in ck:
                    try:
                        resolve_path(spec, c, ck)
                    except SpecError as e:
                        errs.append(f"relationship {r['name']}: {e}")
                elif ck not in tables[c]["columns"]:
                    errs.append(f"relationship {r['name']}: child_key {ck} is not a column of {c}")
            for pk_ in r["parent_key"]:
                if pk_ not in tables[p]["columns"]:
                    errs.append(f"relationship {r['name']}: parent_key {pk_} is not a column of {p}")
            keys = [[tables[p].get("primary_key")]] + tables[p].get("unique", [])
            if sorted(r["parent_key"]) not in [sorted(k) for k in keys if k and k[0]]:
                errs.append(f"relationship {r['name']}: parent_key {r['parent_key']} must be the primary key "
                            f"or a declared unique key of {p}")
            if tables[c]["role"] != "fact":
                errs.append(f"relationship {r['name']}: composite references are supported from fact tables")
        else:
            if r.get("child_key") not in tables[c]["columns"]:
                errs.append(f"relationship {r['name']}: child_key {r.get('child_key')} is not a column of {c}")
            ppk = tables[p].get("primary_key")
            if r.get("parent_key") not in (None, ppk):
                errs.append(f"relationship {r['name']}: parent_key {r.get('parent_key')} is not the primary key "
                            f"{ppk} of {p}; single-column links join on the parent's primary key (declare a "
                            "composite link with lists for other keys)")
            if r.get("offset_from") is not None:
                # the base key is on the same table, or (internal model) on its order header
                owners = {c} | ({x for x, tx in tables.items() if tx.get("virtual_header_of") == c}
                                if r.get("via_header") else set())
                base = next((x for x in rels if x.get("child") in owners and x.get("child_key") == r["offset_from"]
                             and not x.get("composite")), None)
                if base is None or base.get("parent") != p:
                    errs.append(f"relationship {r['name']}: offset_from {r['offset_from']} must be another key of "
                                f"{c} that references {p}")
                if base is not None and base.get("offset_from") is not None:
                    errs.append(f"relationship {r['name']}: offset_from {r['offset_from']} is itself an offset key; "
                                "use the base key")
                if r.get("order_by") not in tables[p]["columns"]:
                    errs.append(f"relationship {r['name']}: an offset key needs order_by: a column of {p} "
                                "(one value per row, e.g. the calendar date)")
            if tables[p]["role"] == "view":
                errs.append(f"relationship {r['name']}: parent {p} is a view; reference its base table")
            elif tables[p]["role"] != "entity":
                errs.append(f"relationship {r['name']}: parent {p} is a fact; reference it with a composite key "
                            f"(child_key: [..], parent_key: a unique key of {p})")
        if r["kind"] == "self_reference" and c != p:
            errs.append(f"relationship {r['name']}: self_reference needs child == parent")
        if tables[c]["role"] == "fact" and r["kind"] == "self_reference":
            errs.append(f"relationship {r['name']}: facts cannot self-reference")
        key = (c, str(r.get("child_key")))
        if key in seen_fk:
            errs.append(f"relationship {r['name']}: {c}.{r.get('child_key')} is used by two relationships")
        seen_fk.add(key)
    for tname, t in tables.items():
        nested = [r for r in rels if r.get("child") == tname and r.get("composite")]
        if len(nested) > 1:
            errs.append(f"{tname}: at most one composite (nested) parent per fact is supported")
        if nested and t["role"] == "fact" and t["fact"].get("anchor") not in (None, nested[0]["parent"]):
            errs.append(f"{tname}: a fact nested under {nested[0]['parent']} must use it as anchor")
    trees = [r for r in rels if r.get("kind") == "self_reference"]
    if len({r["child"] for r in trees}) < len(trees):
        errs.append("at most one self_reference per table is supported")
    try:
        topo_order(list(tables), table_edges(spec))
    except SpecError as e:
        errs.append(str(e))
    for i, rule in enumerate(spec.get("rules", [])):
        if rule.get("type") not in RULE_TYPES:
            errs.append(f"rule {i}: type must be one of {sorted(RULE_TYPES)}")
        t = rule.get("table")
        if t not in tables:
            errs.append(f"rule {i}: unknown table {t}")
            continue
        tol = rule.get("tolerance")
        if tol is not None and not (isinstance(tol, (int, float)) and tol >= 0):
            errs.append(f"rule {i}: tolerance must be a number >= 0")
        if rule.get("type") == "soft":
            h = rule.get("holds")
            if not (isinstance(h, (int, float)) and 0 < h < 1):
                errs.append(f"rule {i}: holds must be a share between 0 and 1")
            if rule.get("violation", "offset") not in SOFT_VIOLATIONS:
                errs.append(f"rule {i}: violation must be one of {sorted(SOFT_VIOLATIONS)}")
        if rule.get("type") in ("check", "derive", "soft"):
            expr = str(rule.get("expr", ""))
            try:
                from .expr import names_in, split_assignment
                if rule["type"] in ("derive", "soft"):
                    lhs, rhs = split_assignment(expr)
                    if lhs not in tables[t]["columns"]:
                        errs.append(f"rule {i}: derived column {lhs} is not a column of {t}")
                    used = names_in(rhs)
                else:
                    used = names_in(expr)
                for nme in used:
                    if "." in nme:
                        try:
                            resolve_path(spec, t, nme)
                        except KeyError as e:
                            raise SpecError(f"'{nme}' passes through undeclared table {e.args[0]}") from None
                    elif nme not in tables[t]["columns"]:
                        errs.append(f"rule {i}: {nme} is not a column of {t}")
            except (SpecError, ValueError, SyntaxError) as e:
                errs.append(f"rule {i}: {e}")
        if rule.get("scope") is not None or rule.get("type") == "check" and (rule.get("by") or rule.get("order")):
            # a check on one row of each group (relsynth.scoped, Prop. 1911)
            from .scoped import SCOPES
            if rule.get("type") != "check":
                errs.append(f"rule {i}: scope applies to check rules only")
            elif rule.get("scope") not in SCOPES:
                errs.append(f"rule {i}: scope must be one of {list(SCOPES)} (with by, and order for first/last)")
            else:
                by = rule.get("by")
                by = [by] if isinstance(by, str) else by
                if not by or not isinstance(by, list) or not all(isinstance(c, str) for c in by):
                    errs.append(f"rule {i}: a scoped rule needs by: a column or a list of columns of {t}")
                    by = []
                if not isinstance(rule.get("order"), str) and (rule["scope"] != "any" or rule.get("order") is not None):
                    errs.append(f"rule {i}: a scoped rule needs order: a date or number column of {t}")
                for c in [*by, *([rule["order"]] if isinstance(rule.get("order"), str) else [])]:
                    if c not in tables[t]["columns"]:
                        errs.append(f"rule {i}: scope column {c} is not a column of {t}")
                    elif tables[t]["columns"][c].get("type") in ("text", "pii"):
                        errs.append(f"rule {i}: scope column {c} is a generated text column")
                    elif c == rule.get("order") and _order_type(spec, t, c) not in (
                            "date", "datetime", "integer", "float", "id", "sequence"):
                        errs.append(f"rule {i}: order column {c} must be a date, datetime or number column")
        if rule.get("type") == "cumulative":
            for o in ("opening", "floor"):
                if rule.get(o) is not None and not isinstance(rule[o], (int, float)):
                    errs.append(f"rule {i}: cumulative rule {o} must be a number")
            by = rule.get("by")
            by = [by] if isinstance(by, str) else list(by or [])
            for c in [rule.get("column"), rule.get("order")] + by:
                if c not in tables[t]["columns"]:
                    errs.append(f"rule {i}: cumulative rule column {c} is not a column of {t}")
            try:
                from .expr import names_in
                for nme in names_in(str(rule.get("step", ""))):
                    if "." in nme:
                        resolve_path(spec, t, nme)
                    elif nme not in tables[t]["columns"]:
                        errs.append(f"rule {i}: step uses {nme}, not a column of {t}")
            except (SpecError, ValueError, SyntaxError) as e:
                errs.append(f"rule {i}: step: {e}")
        if rule.get("type") == "aggregate":
            if rule.get("column") not in tables[t]["columns"]:
                errs.append(f"rule {i}: aggregate column {rule.get('column')} is not a column of {t}")
            if rule.get("agg", "count") not in AGGREGATES:
                errs.append(f"rule {i}: agg must be one of {sorted(AGGREGATES)}")
            src = rule.get("from")
            if src not in tables:
                errs.append(f"rule {i}: aggregate needs 'from: <child table>'")
            else:
                links = [r for r in rels if r.get("child") == src and r.get("parent") == t
                         and (rule.get("via") in (None, r["name"]))]
                if len(links) != 1:
                    errs.append(f"rule {i}: need exactly one relationship from {src} to {t} (set 'via' to its name)")
                of = rule.get("of")
                if rule.get("agg", "count") not in ("count", "exists") and of is None:
                    errs.append(f"rule {i}: aggregate '{rule.get('agg')}' needs 'of: <column or expression of {src}>'")
                elif of is not None and of not in tables[src]["columns"]:
                    from .expr import names_in
                    try:
                        for nme in names_in(of):
                            if "." in nme:
                                resolve_path(spec, src, nme)
                            elif nme not in tables[src]["columns"]:
                                errs.append(f"rule {i}: 'of' uses {nme}, which is not a column of {src}")
                    except (SpecError, ValueError, SyntaxError) as e:
                        errs.append(f"rule {i}: 'of': {e}")
    if not errs:
        cyc = computed_cycle(spec)
        if cyc:
            errs.append("computed columns depend on each other in a cycle: " + " -> ".join(cyc)
                        + " (keep one direction: a lookup from the parent or an aggregate of the children)")
    sc = spec["synthesis"]["scale"] if isinstance(spec["synthesis"].get("scale"), dict) else {}
    for tn, v in (sc.get("tables") or {}).items():
        if tn not in tables:
            errs.append(f"synthesis.scale.tables: unknown table {tn}")
        elif tables[tn]["role"] == "fact":
            errs.append(f"synthesis.scale.tables.{tn}: facts are not scaled directly; scale their parents")
        if not (isinstance(v, (int, float)) and v > 0):
            errs.append(f"synthesis.scale.tables.{tn}: must be > 0")
    return errs


SOURCE_KINDS = ("csv", "files", "parquet", "iceberg", "delta", "sqlite", "postgresql", "mssql", "oracle", "mysql", "mariadb",
                "databricks", "fabric", "snowflake", "bigquery", "sqlalchemy")
TARGET_KINDS = SOURCE_KINDS
WAREHOUSE_KINDS = ("databricks", "fabric", "snowflake", "bigquery")
LAKE_KINDS = ("iceberg", "delta")
SERVER_KINDS = ("postgresql", "mssql", "oracle", "mysql", "mariadb", "databricks", "fabric", "snowflake", "bigquery",
                "sqlalchemy")
TARGET_STRUCTURES = ("auto", "clone", "infer", "existing")
IF_EXISTS = ("replace", "append", "truncate", "fail")


def _bad_name(name):
    """Why a table name cannot be a file name, or None."""
    n = str(name)
    if not n.strip():
        return "empty"
    if any(ch in n for ch in "/\\") or any(ord(ch) < 32 or ord(ch) == 127 for ch in n):
        return "contains '/', '\\', NUL or a control character"
    if n in (".", ".."):
        return "is a '.' or '..' path component"
    return None


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_io(spec):
    """source, target and the types of the synthesis settings."""
    errs = []
    for key, kinds in (("source", SOURCE_KINDS), ("target", TARGET_KINDS)):
        x = spec.get(key)
        if x is None:
            continue
        if not isinstance(x, dict):
            errs.append(f"{key} must be a mapping {{kind, path or url, ...}}")
            continue
        if x.get("kind", "csv") not in kinds:
            errs.append(f"{key}.kind must be one of {', '.join(kinds)}, not {x.get('kind')!r}")
        for k in ("path", "url", "schema", "url_env", "password_env", "format"):
            if x.get(k) is not None and not isinstance(x[k], str):
                errs.append(f"{key}.{k} must be a string")
        if x.get("engine") is not None and x["engine"] not in ("auto", "duckdb", "pandas"):
            errs.append(f"{key}.engine must be auto, duckdb or pandas")
        if x.get("duckdb") is not None and (not isinstance(x["duckdb"], dict) or
                                            set(x["duckdb"]) - {"memory_limit", "threads", "temp_directory"}):
            errs.append(f"{key}.duckdb must be a mapping of memory_limit, threads and temp_directory")
        for k in ("connect_args", "engine_options", "auth", "guards", "bulk"):
            if x.get(k) is not None and not isinstance(x[k], dict):
                errs.append(f"{key}.{k} must be a mapping")
        if any(x.get(k) is not None for k in ("auth", "guards", "bulk")) and x.get("kind") not in WAREHOUSE_KINDS:
            errs.append(f"{key}: auth, guards and bulk are for the cloud warehouses ({', '.join(WAREHOUSE_KINDS)})")
        if x.get("kind", "csv") in SERVER_KINDS and not (x.get("url") or x.get("url_env")):
            errs.append(f"{key}: kind {x.get('kind')} needs `url` or `url_env`")
        lake_keys = [k for k in ("catalog", "storage", "storage_env", "snapshot", "as_of", "partition_by")
                     if x.get(k) is not None]
        if lake_keys and x.get("kind") not in LAKE_KINDS:
            errs.append(f"{key}: {', '.join(lake_keys)}: only for the lakehouse kinds ({', '.join(LAKE_KINDS)})")
        for k in ("catalog", "storage", "storage_env", "partition_by"):
            if x.get(k) is not None and not isinstance(x[k], dict):
                errs.append(f"{key}.{k} must be a mapping")
        if x.get("snapshot") is not None and key == "target":
            errs.append("target.snapshot: versions are pinned when reading; a target writes a new version")
        if x.get("kind") == "delta" and not x.get("path"):
            errs.append(f"{key}: kind delta needs `path`")
        if x.get("kind") == "iceberg" and not (x.get("path") or x.get("catalog")):
            errs.append(f"{key}: kind iceberg needs `catalog` or a local `path`")
        if x.get("format") is not None and x["format"] not in ("csv", "parquet"):
            errs.append(f"{key}.format must be csv or parquet")
        nv = x.get("null_values")
        if nv is not None and not (isinstance(nv, list) and all(isinstance(v, str) for v in nv)):
            errs.append(f"{key}.null_values must be a list of strings (e.g. ['', 'NULL'])")
    tgt = spec.get("target")
    if isinstance(tgt, dict) and tgt.get("if_exists", "replace") not in IF_EXISTS:
        errs.append(f"target.if_exists must be one of {', '.join(IF_EXISTS)}, not {tgt.get('if_exists')!r}")
    if isinstance(tgt, dict) and tgt.get("structure", "auto") not in TARGET_STRUCTURES:
        errs.append(f"target.structure must be one of {', '.join(TARGET_STRUCTURES)}, not {tgt.get('structure')!r}")
    from .schema import FREE
    syn = spec.get("synthesis") or {}

    def blocks(d, defaults, pre):
        for k, dv in defaults.items():
            if k not in d or f"{pre}{k}" in FREE:
                continue
            if isinstance(dv, dict):
                if not isinstance(d[k], dict):
                    errs.append(f"synthesis.{pre}{k} must be a mapping, not {d[k]!r}")
                else:
                    blocks(d[k], dv, f"{pre}{k}.")
    blocks(syn, DEFAULT_SYNTHESIS, "")
    rt = syn.get("runtime") if isinstance(syn.get("runtime"), dict) else {}
    if rt.get("executor", "auto") not in ("auto", "none", "local", "process", "spark"):
        errs.append(f"synthesis.runtime.executor must be auto, none, local, process or spark, not {rt.get('executor')!r}")
    w = syn.get("workers", "auto")
    if not (w == "auto" or (_is_int(w) and w >= 1)):
        errs.append(f"synthesis.workers must be auto or an integer >= 1, not {w!r}")
    if syn.get("streams", "keyed") not in ("keyed", "sequential"):
        errs.append(f"synthesis.streams must be keyed or sequential, not {syn.get('streams')!r}")
    for k in ("workers", "partition_rows"):
        if rt.get(k) is not None and not (_is_int(rt[k]) and rt[k] >= 1):
            errs.append(f"synthesis.runtime.{k} must be an integer >= 1")
    if rt.get("start") is not None and rt["start"] not in ("fork", "spawn", "forkserver"):
        errs.append("synthesis.runtime.start must be fork, spawn or forkserver")
    if not _is_int(syn.get("seed")):
        errs.append(f"synthesis.seed must be an integer, not {syn.get('seed')!r}")
    pc = syn.get("posterior") if isinstance(syn.get("posterior"), dict) else {}
    if not (_is_int(pc.get("datasets", 1)) and pc.get("datasets", 1) >= 1):
        errs.append(f"synthesis.posterior.datasets must be a positive integer, not {pc.get('datasets')!r}")
    if pc.get("mode", "draw") not in ("draw", "mean"):
        errs.append(f"synthesis.posterior.mode must be draw or mean, not {pc.get('mode')!r}")
    if pc.get("sample_seed") is not None and not _is_int(pc["sample_seed"]):
        errs.append("synthesis.posterior.sample_seed must be an integer")
    st = syn.get("structure") if isinstance(syn.get("structure"), dict) else {}
    v = st.get("structural_prior", 0.9)
    if not (_is_num(v) and 0 <= v < 1):
        errs.append(f"synthesis.structure.structural_prior must be in [0, 1), not {v!r}")
    v = st.get("structural_pooling", 3.0)
    if not (_is_num(v) and v >= 0):
        errs.append(f"synthesis.structure.structural_pooling must be a number >= 0, not {v!r}")
    cp = syn.get("copula") if isinstance(syn.get("copula"), dict) else {}
    v = cp.get("pooled_cells", 1e6)
    if not (_is_num(v) and v > 0):
        errs.append(f"synthesis.copula.pooled_cells must be a number > 0, not {v!r}")
    pd_ = syn.get("pushdown") if isinstance(syn.get("pushdown"), dict) else {}
    if pd_.get("mode", "auto") not in ("auto", "on", "off"):
        errs.append(f"synthesis.pushdown.mode must be auto, on or off, not {pd_.get('mode')!r}")
    for k, lo in (("min_rows", 0), ("sample_rows", 1)):
        v = pd_.get(k, DEFAULT_SYNTHESIS["pushdown"][k])
        if not (_is_int(v) and v >= lo):
            errs.append(f"synthesis.pushdown.{k} must be an integer >= {lo}, not {v!r}")
    if syn.get("compute") is not None:
        if isinstance(syn["compute"], dict) and isinstance(syn["compute"].get("overrides") or {}, dict):
            from .compute import validate as validate_compute
            errs += validate_compute(syn["compute"], spec.get("_base_dir"))
        else:
            errs.append("synthesis.compute must be a mapping {preset, file, overrides} with overrides a mapping")
    errs += _validate_generators(spec)
    from .generators.selection import config as selection_config, validate as validate_selection
    sel_errs = validate_selection(spec)
    errs += sel_errs
    ev = syn.get("evaluation")
    sc_cfg = ev.get("score") if isinstance(ev, dict) else None    # a non-mapping block is reported above
    if sc_cfg is not None:
        from .quality.score import ScoreConfigError, resolve as resolve_score
        if not isinstance(sc_cfg, dict):
            errs.append("synthesis.evaluation.score must be a mapping {weights, bands, gates, privacy_context}")
        else:
            try:
                resolve_score(sc_cfg)
            except ScoreConfigError as e:
                errs.append(f"synthesis.evaluation.score: {e}")
    from .dp.config import section as dp_section
    if not sel_errs and selection_config(spec)["mode"] != "off" and dp_section(spec) is not None:
        errs.append("synthesis.generator_selection: a choice made from the real data is not covered by the "
                    "privacy budget; set its mode to off in differential privacy mode and name the generator")
    errs += _validate_sequences(spec)
    from .scenarios import validate as validate_scenarios
    errs += validate_scenarios(spec)
    return errs


def _validate_sequences(spec):
    """tables.<t>.sequence: an entity foreign key and a time column of t."""
    errs = []
    rels = spec.get("relationships") or []
    for tname, t in (spec.get("tables") or {}).items():
        sq = t.get("sequence")
        if sq is None:
            continue
        where = f"{tname}.sequence"
        if not isinstance(sq, dict):
            errs.append(f"{where} must be a mapping {{entity, time}}")
            continue
        cols = t.get("columns") or {}
        ent, tc = sq.get("entity"), sq.get("time")
        if t.get("role") not in ("entity", "fact"):
            errs.append(f"{where}: only entity and fact tables have sequences")
        if ent not in cols or not any(r.get("child") == tname and r.get("child_key") == ent for r in rels):
            errs.append(f"{where}.entity {ent} must be a foreign key column of {tname}")
        cs = cols.get(tc)
        if not isinstance(cs, dict):
            errs.append(f"{where}.time {tc} is not a column of {tname}")
        elif cs.get("type") not in ("date", "datetime") and not (
                cs.get("type") == "lookup" and isinstance(cs.get("lookup"), str) and cs["lookup"].count(".") == 1):
            errs.append(f"{where}.time {tc} must be a date or datetime column, or a lookup fk.col")
        w = sq.get("window", "auto")
        if not (w in ("auto", "none") or isinstance(w, dict)):
            errs.append(f"{where}.window must be auto, none or {{start, end}}")
        if sq.get("bucket", "month") not in ("day", "week", "month", "quarter", "year"):
            errs.append(f"{where}.bucket must be day/week/month/quarter/year")
        if sq.get("hourly", "auto") not in ("auto", True, False):
            errs.append(f"{where}.hourly must be auto, true or false")
        for k in ("redraws", "min_entities"):
            if k in sq and (not isinstance(sq[k], int) or isinstance(sq[k], bool) or sq[k] < 0):
                errs.append(f"{where}.{k} must be a non-negative integer")
        if "shrinkage" in sq and (not isinstance(sq["shrinkage"], (int, float)) or sq["shrinkage"] <= 0):
            errs.append(f"{where}.shrinkage must be a positive number")
        if sq.get("calendar", "auto") not in ("auto", "pooled", "segment"):
            errs.append(f"{where}.calendar must be auto, pooled or segment")
        if "calendar_bf" in sq and (isinstance(sq["calendar_bf"], bool) or not isinstance(sq["calendar_bf"], (int, float))
                                    or not sq["calendar_bf"] >= 1):
            errs.append(f"{where}.calendar_bf must be a number of at least 1")
        if not isinstance(sq.get("calendar_draw", False), bool):
            errs.append(f"{where}.calendar_draw must be true or false")
        if sq.get("process", "renewal") not in ("renewal", "hawkes"):
            errs.append(f"{where}.process must be renewal or hawkes")
        st = sq.get("states")
        if st is not None:
            sc = st if isinstance(st, str) else st.get("column") if isinstance(st, dict) else None
            if not isinstance(sc, str):
                errs.append(f"{where}.states must be a column name or {{column: <name>, prior}}")
            elif (cols.get(sc).get("type") if isinstance(cols.get(sc), dict) else cols.get(sc)) not in (
                    "categorical", "boolean", "integer"):
                errs.append(f"{where}.states {sc} must be a categorical, boolean or integer column of {tname}")
            elif sc in (ent, tc):
                errs.append(f"{where}.states {sc} cannot be the entity or the time column")
            pr = st.get("prior", 1.0) if isinstance(st, dict) else 1.0
            if not isinstance(pr, (int, float)) or isinstance(pr, bool) or pr <= 0:
                errs.append(f"{where}.states.prior must be a positive number")
            if sq.get("process", "renewal") == "hawkes":
                errs.append(f"{where}: states use the semi-Markov bridge; use process renewal with states")
    for tname, t in (spec.get("tables") or {}).items():
        se = t.get("series")
        if se is None:
            continue
        where = f"{tname}.series"
        if not isinstance(se, dict):
            errs.append(f"{where} must be a mapping {{entity, time, values}}")
            continue
        cols = t.get("columns") or {}
        if t.get("sequence"):
            errs.append(f"{where}: a table has a sequence or a series, not both")
        if t.get("role") != "fact":
            errs.append(f"{where}: series tables have role fact")
        ent, tc = se.get("entity"), se.get("time")
        if ent not in cols or not any(r.get("child") == tname and r.get("child_key") == ent for r in rels):
            errs.append(f"{where}.entity {ent} must be a foreign key column of {tname}")
        if (cols.get(tc) or {}).get("type") not in ("date", "datetime"):
            errs.append(f"{where}.time {tc} must be a date or datetime column")
        for c in se.get("values") or []:
            if (cols.get(c) or {}).get("type") not in ("float", "integer"):
                errs.append(f"{where}.values: {c} must be a number column")
        if any(r.get("parent") == tname for r in rels):
            errs.append(f"{where}: a series table cannot be referenced by other tables")
        if any(r.get("table") == tname for r in spec.get("rules") or []):
            errs.append(f"{where}: rules on series tables are not supported")
    return errs


def _validate_generators(spec):
    """Generator choices: known names, pins they satisfy, tables they can model."""
    from .generators.contract import GeneratorError
    from .generators.registry import check, default_registry, table_choice
    errs = []
    syn = spec.get("synthesis") or {}
    if not isinstance(syn.get("generator", "copula"), str):
        errs.append("synthesis.generator must be a generator name")
        return errs
    reg = default_registry()
    for tname, t in (spec.get("tables") or {}).items():
        g = t.get("generator")
        if g is not None and not isinstance(g, (str, dict)):
            errs.append(f"{tname}: generator must be a name or a mapping {{name, version, options}}")
            continue
        if isinstance(g, dict) and not isinstance(g.get("options") or {}, dict):
            errs.append(f"{tname}: generator.options must be a mapping")
            continue
        if t.get("role") == "view" or t.get("mode") == "copy":
            if g is not None:
                errs.append(f"{tname}: a {'view' if t.get('role') == 'view' else 'copied table'} is not generated; "
                            "remove its generator")
            continue
        ch = table_choice(spec, tname)
        try:
            e = reg.entry(ch["name"], ch["version"])
        except GeneratorError as ex:
            errs.append(f"{tname}: {ex}")
            continue
        errs += check(e.cls, spec, tname, ir_version=str(spec.get("_ir_version", "1.0")))[0]
    return errs


def _validate_view(spec, tname, t):
    """A view is its base table's rows with the base's columns of the same names,
    columns looked up through its links, and derived columns."""
    errs = []
    tables = spec["tables"]
    b = t.get("view_of")
    if b not in tables or tables[b]["role"] == "view":
        return [f"{tname}: a view needs view_of: <a table that is not a view>"]
    derived = {r["expr"].split("=")[0].strip() for r in spec.get("rules", [])
               if r.get("table") == tname and r.get("type") == "derive"}
    for c, cs in t["columns"].items():
        bc = cs.get("base_column", c)
        if cs.get("type") != "lookup" and c not in derived and bc not in tables[b]["columns"]:
            errs.append(f"{tname}.{c}: a view column must be a column of {b} (or name one with base_column), "
                        "a lookup or a derived column")
    for r in spec.get("rules", []):
        if r.get("table") == tname and r.get("type") not in ("derive", "check"):
            errs.append(f"{tname}: views take derive and check rules only")
        if r.get("type") == "aggregate" and r.get("from") == tname:
            errs.append(f"aggregate {r.get('table')}.{r.get('column')}: aggregate the base table {b}, not the view")
    for r in spec.get("relationships", []):
        if r.get("child") == tname and (r.get("composite") or r.get("kind") != "many_to_one"):
            errs.append(f"relationship {r.get('name')}: a view's links must be single-column many_to_one")
    return errs


def _validate_keyed(spec, tname, cname, lk):
    errs = []
    R = lk.get("table")
    if R not in spec["tables"] and R not in (spec.get("_refs") or {}):
        return [f"{tname}.{cname}: keyed lookup table {R} is not a table"]
    rcols = spec["tables"][R]["columns"] if R in spec["tables"] else spec["_refs"][R]
    if lk.get("value") not in rcols:
        errs.append(f"{tname}.{cname}: keyed lookup value {lk.get('value')} is not a column of {R}")
    match = lk.get("match")
    if not isinstance(match, dict) or not match:
        return errs + [f"{tname}.{cname}: keyed lookup needs match: {{column of {R}: expression of {tname}}}"]
    from .expr import names_in
    for rc, e in match.items():
        if rc not in rcols:
            errs.append(f"{tname}.{cname}: keyed lookup matches {rc}, not a column of {R}")
        try:
            for nme in names_in(str(e)):
                if "." in nme:
                    resolve_path(spec, tname, nme)
                elif nme not in spec["tables"][tname]["columns"]:
                    errs.append(f"{tname}.{cname}: keyed lookup reads {nme}, not a column of {tname}")
        except (SpecError, ValueError, SyntaxError) as ex:
            errs.append(f"{tname}.{cname}: keyed lookup: {ex}")
    return errs


def computed_inputs(spec) -> dict:
    """{'t.c': {'t2.c2', ...}}: the columns each computed column (lookup, offset,
    derive, aggregate) reads, following paths through foreign keys."""
    from .expr import names_in, split_assignment
    T = spec["tables"]
    deps = {}

    def path_cols(t, path):
        out = set()
        try:
            hops, (pt, pc) = resolve_path(spec, t, path)
        except SpecError:
            return out
        cur = t
        for h in hops:
            out.add(f"{cur}.{h['child_key']}")
            cur = h["parent"]
        out.add(f"{pt}.{pc}")
        return out

    def expr_cols(t, expr):
        out = set()
        for nme in names_in(expr):
            out |= path_cols(t, nme) if "." in nme else {f"{t}.{nme}"}
        return out
    for t, ts in T.items():
        for c, cs in ts["columns"].items():
            if cs.get("type") == "lookup":
                lk = cs.get("lookup")
                if isinstance(lk, str):
                    deps[f"{t}.{c}"] = path_cols(t, lk)
                elif isinstance(lk, dict):
                    d = {f"{lk['table']}.{lk['value']}"} | {f"{lk['table']}.{k}" for k in lk.get("match", {})}
                    for v in lk.get("match", {}).values():
                        if isinstance(v, str) and not v.startswith("'"):
                            d |= path_cols(t, v) if "." in v else {f"{t}.{v}"}
                    deps[f"{t}.{c}"] = d
            of = cs.get("offset_from")
            if of is not None:
                # an offset reads its base (a column of the table or a parent's, through keys)
                deps[f"{t}.{c}"] = path_cols(t, str(of)) if "." in str(of) else {f"{t}.{of}"}
                fb = cs.get("offset_fallback")
                if fb is not None:
                    deps[f"{t}.{c}"] |= path_cols(t, str(fb)) if "." in str(fb) else {f"{t}.{fb}"}
    for r in spec.get("rules", []):
        if r.get("type") == "derive":
            lhs, rhs = split_assignment(r["expr"])
            deps[f"{r['table']}.{lhs}"] = deps.get(f"{r['table']}.{lhs}", set()) | expr_cols(r["table"], rhs)
        elif r.get("type") == "aggregate" and r.get("from") in T:
            deps[f"{r['table']}.{r['column']}"] = expr_cols(r["from"], r["of"]) if r.get("of") else set()
    return deps


def computed_cycle(spec):
    """A cycle among computed columns (each needs the other to be computed first),
    as a list of 't.c' names, or None."""
    deps = computed_inputs(spec)
    state, stack = {}, []

    def visit(n):
        state[n] = 1
        stack.append(n)
        for m in deps.get(n, ()):
            if m not in deps:
                continue
            if state.get(m) == 1:
                return stack[stack.index(m):] + [m]
            if m not in state:
                cyc = visit(m)
                if cyc:
                    return cyc
        state[n] = 2
        stack.pop()
        return None
    for n in deps:
        if n not in state:
            cyc = visit(n)
            if cyc:
                return cyc
    return None


def inherit_scale(spec, sc, skip=()) -> dict:
    """The scale section with every entity's factor: its own when set, else that of
    the first parent it links to that has one (orders follow their customers, and
    their lines follow them as facts), else the default.  Copied tables never pass
    a factor on; tables in `skip` are left to the caller."""
    sc = {"default": sc.get("default", 1.0), "tables": dict(sc.get("tables", {}) or {})}
    T = spec["tables"]
    for t in topo_order(list(T), table_edges(spec)):
        if t in sc["tables"] or t in skip or T[t].get("role") != "entity" or T[t].get("mode") == "copy":
            continue
        for r in spec["relationships"]:
            p = r["parent"]
            if r["child"] == t and p != t and r.get("kind", "many_to_one") == "many_to_one" \
                    and p in sc["tables"] and T.get(p, {}).get("mode") != "copy":
                sc["tables"][t] = sc["tables"][p]
                break
    return sc


def topo_order(nodes, edges):
    """Parents before children. edges are (child, parent)."""
    parents = {n: set() for n in nodes}
    for c, p in edges:
        if c != p:
            parents[c].add(p)
    order, done = [], set()
    while len(order) < len(nodes):
        ready = [n for n in nodes if n not in done and parents[n] <= done]
        if not ready:
            raise SpecError("relationships contain a cycle between different tables: "
                            + ", ".join(sorted(set(nodes) - done)))
        for n in ready:
            order.append(n)
            done.add(n)
    return order


def dump_spec(spec: dict, path):
    clean = {k: v for k, v in spec.items() if not k.startswith("_")}
    Path(path).write_text(yaml.safe_dump(clean, sort_keys=False, width=100))


def spec_hash(spec: dict) -> str:
    import hashlib
    clean = {k: v for k, v in spec.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]
