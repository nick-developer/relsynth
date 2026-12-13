# SPDX-License-Identifier: Apache-2.0
"""Reparametrisations between the user's spec and the engine's internal model.

Two lossless rewrites let the engine generate structures that the user states
on one table:

* **Order headers** (`fact.header`).  A fact whose rows share header values per
  document number (an order: customer, dates, territory, currency) satisfies the
  functional dependency key -> header columns.  By Heath's theorem (1971) the
  table is the lossless join of H(key, header columns) and L(key, line columns),
  because the shared attribute is a key of H.  The engine generates H as an
  entity (one row per order, linked to its own parents) and L as a fact anchored
  on H (lines per order), then joins H back: every order has one header, and
  line numbers are 1..n by construction.

* **Computed keys.**  A foreign key declared as a lookup (the territory of the
  customer's geography) is computed from that path; its link is kept for lookups
  through it but is not modelled as a separate choice of parent.

* **Offset keys** (`offset_from` on a relationship).  Two keys into the same
  ordered parent (order date and ship date into a calendar) are reparametrised as
  the base key and the difference of the parent's order column (ship date minus
  order date, in days).  Given the base key the map offset <-> key is a bijection
  on the parent rows, so modelling the offset as an attribute loses nothing, and
  the gap distribution (always 7 days, never negative) is kept exactly instead of
  drawing two calendar rows independently.

* **Implied dimensions** (`dimensions` on an entity).  A code column k that
  determines other columns of its table (GeoAreaKey -> State, Country,
  Continent) is the same decomposition one level down: the table is the
  lossless join of D(k, determined columns) and the rest, so D (the observed
  combinations, copied like a code list) becomes a parent and the determined
  columns lookups through k.  Exact at any number of levels, where a joint
  categorical would pool rare combinations.  An optional anchor (a coarse
  determined column such as the country) stays a modelled attribute and the
  link is conditioned on it, so the other attributes keep their dependence on
  the dimension.

* **Column offsets** (`offset_from` on a date or number column) and **ratio
  columns** (`ratio_of`): y = x + gap and y = x * factor, with the gap or the
  factor modelled as an attribute (x may be a parent's column through foreign
  keys, `fk.column`, and an offset may be the base of another) (a categorical over the factors the source
  uses, chosen at the coarsest precision that reproduces the stored values) and
  y derived.  The gap distribution (delivery 0 days in store, 1-7 online) and
  the price structure (unit price = list price x one of 16 factors) are kept
  exactly, including y = x on every row where the gap is 0.

* **Reference tables** (`mode: copy` without a primary key) and **views**
  (`role: view`).  A reference table that nothing links to (exchange rates by
  date and currency pair) is copied and read by keyed lookups; a view (a sales
  table that is the join of order lines and orders) is rebuilt from its base
  table's synthetic rows, so it equals the join exactly.

`Plan(spec)` builds the internal spec; `to_internal(tables)` and
`to_external(out)` convert source and synthetic tables.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .expr import names_in, prefix_paths, split_assignment
from .scoped import is_scoped, scope_columns
from .prepare import _keystr
from .pushdown.loader import canonical_order
from .spec import SpecError, inherit_scale, null_path_link

EPOCH = pd.Timestamp("1970-01-01")
OFFSET_PREFIX = "__offset__"


def _base_type(spec, table, base, depth=0):
    """Column type of an offset's base (a column of the table or a path through keys),
    following lookup columns to the column they read; None when it cannot be resolved."""
    from .spec import resolve_path
    try:
        if "." in base:
            _, (bt, bc) = resolve_path(spec, table, base)
        else:
            bt, bc = table, base
        cs = spec["tables"][bt]["columns"][bc]
    except (KeyError, SpecError, ValueError):
        return None
    if cs.get("type") == "lookup" and isinstance(cs.get("lookup"), str) and depth < 8:
        return _base_type(spec, bt, cs["lookup"], depth + 1)
    return cs.get("type")


def _looks_like_years(values) -> bool:
    """Whole numbers between 1000 and 3000 (calendar years), at least one set."""
    v = pd.to_numeric(pd.Series(np.asarray(values, dtype=object)), errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return bool(len(v)) and bool(np.all(v == np.round(v))) and bool(((v >= 1000) & (v <= 3000)).all())


def offset_base_days(o, base):
    """Day numbers of a date offset's base values: the dates themselves, or 1 January
    of each year for a year base."""
    from .expr import _days, _year_start
    if o.get("year_base"):
        return _year_start(pd.to_numeric(pd.Series(np.asarray(base, dtype=object)), errors="coerce")
                           .to_numpy(dtype=float))
    return _days(np.asarray(base, dtype=object))


def _day_target(o) -> bool:
    """A date column (whole days, integer offset) offset from a base that may carry a time of day."""
    return o.get("unit") == "day" and o.get("type") == "integer"


def offset_days(o, read):
    """Day numbers of a date offset's base for each row: its offset_from base, and where that is
    null its offset_fallback base (read(path) gives a base column's values).  For a date column the
    base is taken at its calendar day (Prop. 2000): a datetime base keeps its day, so a date drawn
    as base + whole days never moves to the day before when the base is late in the day."""
    b = np.asarray(offset_base_days(o, read(o["base"])), dtype=float)
    fb = o.get("fallback")
    if fb is not None:
        b2 = np.asarray(offset_base_days({"year_base": o.get("fallback_year")}, read(fb)), dtype=float)
        b = np.where(np.isfinite(b), b, b2)
    return np.floor(b) if _day_target(o) else b


def offset_base_expr(o):
    """The derive rule's base: its offset_from base, or with offset_fallback the first set of the two;
    the calendar day of that base for a date column (Prop. 2000)."""
    bx = o.get("base_expr", o["base"])
    if o.get("fallback") is not None:
        fx = f"year_start({o['fallback']})" if o.get("fallback_year") else o["fallback"]
        bx = f"coalesce(days({bx}), days({fx}))"
    return f"floor(days({bx}))" if _day_target(o) else bx


RATIO_PREFIX = "__ratio__"
HIDDEN_PREFIXES = (OFFSET_PREFIX, RATIO_PREFIX)


def _order_numbers(vals, unit):
    s = pd.Series(np.asarray(vals, dtype=object))
    if unit == "day":
        d = pd.to_datetime(s, errors="coerce", format="mixed")
        return ((d - EPOCH) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def _row_index(keys, pkeys):
    ix = pd.Index(_keystr(pd.Series(np.asarray(pkeys, dtype=object))).to_numpy(dtype=object))
    if ix.has_duplicates:
        ix = ix.drop_duplicates()
    return ix.get_indexer(_keystr(pd.Series(np.asarray(keys, dtype=object))).to_numpy(dtype=object))


def offset_values(base, target, pkeys, porder, unit):
    """order(target row) - order(base row) for each row; NaN when either is missing."""
    num = _order_numbers(porder, unit)
    pk = pd.Series(np.asarray(pkeys, dtype=object)).drop_duplicates()
    num = num[pk.index.to_numpy()]
    bi, ti = _row_index(base, pk), _row_index(target, pk)
    bv = np.where(bi >= 0, num[np.maximum(bi, 0)], np.nan)
    tv = np.where(ti >= 0, num[np.maximum(ti, 0)], np.nan)
    return tv - bv


def offset_keys(base, offsets, pkeys, porder, unit):
    """Key of the parent row whose order value is order(base row) + offset (exact
    match on the parent's order column); None when there is no such row."""
    pkeys = pd.Series(np.asarray(pkeys, dtype=object)).reset_index(drop=True)
    num = _order_numbers(porder, unit)
    bi = _row_index(base, pkeys)
    bv = np.where(bi >= 0, num[np.maximum(bi, 0)], np.nan)
    tv = bv + pd.to_numeric(pd.Series(np.asarray(offsets, dtype=object)), errors="coerce").to_numpy(dtype=float)
    ix = pd.Index(np.round(num, 6))
    keep = ~ix.duplicated() & np.isfinite(num)
    ix2 = pd.Index(np.round(num[keep], 6))
    vals = pkeys.to_numpy(dtype=object)[keep]
    j = ix2.get_indexer(np.where(np.isfinite(tv), np.round(tv, 6), np.inf))
    return np.array([vals[q] if q >= 0 else None for q in j], dtype=object)


def header_table_name(spec, f, key):
    name = f"{f}__{key}"
    while name in spec["tables"]:
        name += "_"
    return name


class Plan:
    """Internal spec plus the conversions of tables in and out of it."""

    def __init__(self, spec):
        self.user = spec
        self.headers = {}
        self.offsets = []
        self.dims = {}
        self.col_offsets = []
        self.ratios = []
        self.views = {t: T["view_of"] for t, T in spec["tables"].items() if T["role"] == "view"}
        self.refs = [t for t, T in spec["tables"].items() if T["role"] != "view" and T.get("mode") == "copy"
                     and not T.get("primary_key")]
        self.ref_frames = {}
        self.log = {}
        # unknown members (a row with key -1 'Unknown' that facts point at when the
        # real member is missing): kept out of the model, references read as null
        self.unknown = {t: [_keystr(pd.Series([k])).iloc[0] for k in T["unknown_members"]]
                        for t, T in spec["tables"].items() if T.get("unknown_members")}
        self.unknown_rows, self.unknown_refs = {}, {}
        ispec = copy.deepcopy(spec)
        gone = set(self.views) | set(self.refs)
        ispec["_refs"] = {t: copy.deepcopy(spec["tables"][t]["columns"]) for t in self.refs}
        for t in gone:
            del ispec["tables"][t]
        ispec["relationships"] = [r for r in ispec["relationships"] if r["child"] not in gone and r["parent"] not in gone]
        ispec["rules"] = [r for r in ispec["rules"] if r["table"] not in gone]
        sc = ispec["synthesis"]["scale"]
        sc["tables"] = {k: v for k, v in (sc.get("tables") or {}).items() if k not in gone}
        for f, T in spec["tables"].items():
            if T["role"] == "fact" and T.get("fact", {}).get("header"):
                self._split_header(ispec, f)
        for e, T in spec["tables"].items():
            if T["role"] == "entity" and T.get("dimensions") and T.get("mode") != "copy":
                self._dimensions(ispec, e)
        self._offsets(ispec)
        self._column_offsets(ispec)
        self._ratios(ispec)
        self._group_effects(ispec)
        self._order_derives(ispec)
        for T in ispec["tables"].values():
            T.pop("key_order", None) if T.get("key_order") not in T["columns"] else None
        self.orphans, self.orphan_src = {}, {}
        self._orphan_tables(spec, ispec)
        self.spec = ispec

    # ------------------------------------------------------------------ orphan rows
    ORPHAN_ROW = "orphan_row"

    @staticmethod
    def orphan_flag(ck):
        return f"orphan_link_{ck}"

    def _orphan_tables(self, spec, ispec):
        """fact.orphans: keep.  A fact's rows whose foreign key names a row missing from its
        parent (votes on deleted posts) are left out of the relational model, which draws
        every key from a parent row.  Each such fact gets an internal entity table
        <fact>__orphans holding those rows' own columns plus, per foreign key, whether it was
        set (valid), missing (names no parent row) or null, so the generator models the
        attributes and the key pattern of these rows jointly; its size follows the fact's
        anchor.  Check and derive rules on those columns alone come along.  to_external
        turns its rows back into fact rows (orphans_external).  fact.null_anchor: keep sends the
        rows whose anchor key is null to the same table (Prop. 1902).  Facts with an order header,
        nested (composite) links or offset keys keep dropping such rows."""
        U = spec["tables"]
        cfg = (spec.get("synthesis") or {}).get("facts") or {}
        for f, T in U.items():
            if T.get("role") != "fact" or f not in ispec["tables"]:
                continue
            keep_orph = (T.get("fact") or {}).get("orphans", cfg.get("orphans", "drop")) == "keep"
            keep_null = (T.get("fact") or {}).get("null_anchor", cfg.get("null_anchor", "drop")) == "keep"
            if not (keep_orph or keep_null):
                continue
            rels = [r for r in spec["relationships"] if r["child"] == f]
            why = None
            if (T.get("fact") or {}).get("header"):
                why = "it has an order header"
            elif any(r.get("composite") or not isinstance(r.get("child_key"), str) for r in rels):
                why = "it has a composite link"
            elif any(r.get("offset_column") or r.get("offset_from") for r in rels):
                why = "it has offset keys"
            if why:
                self.log_notes = getattr(self, "log_notes", {})
                self.log_notes[f"{f}.orphans"] = f"keep not applied ({why}): rows with a key naming no parent " \
                    "or a null anchor are dropped"
                continue
            fks = [r for r in rels if r["parent"] in U and U[r["parent"]].get("primary_key")]
            keys = {r["child_key"] for r in fks}
            # the default anchor is the first modelled link: a key that is a lookup through another
            # link (the patient read through the admission) is derived, not modelled, as in the engine
            modelled = [r for r in fks if (T["columns"].get(r["child_key"]) or {}).get("type") != "lookup"] or fks
            anchor = (T.get("fact") or {}).get("anchor") or (modelled[0]["parent"] if modelled else None)
            null_key = None
            if keep_null:
                # the anchor's key column: fact.anchor_key when the anchor names a key or a link
                ak = (T.get("fact") or {}).get("anchor_key")
                null_key = ak if ak in keys else next((r["child_key"] for r in modelled + fks if r["parent"] == anchor), None)
                if null_key is None:
                    self.log_notes = getattr(self, "log_notes", {})
                    self.log_notes[f"{f}.null_anchor"] = "keep not applied: the anchor has no key column with a " \
                        "parent primary key; rows with a null anchor are dropped"
                    if not keep_orph:
                        continue
            cols = {c: copy.deepcopy(cs) for c, cs in T["columns"].items()
                    if cs.get("type") not in ("id", "lookup", "sequence") and c != T.get("primary_key")
                    and c not in keys}
            self._orphan_column_refs(f, cols)
            # generated names never take the name of a column of the fact or of another table
            taken = set(T["columns"]) | set(cols)
            row = self._unused(self.ORPHAN_ROW, taken)
            taken.add(row)
            flags = {}
            for r in fks:
                flags[r["child_key"]] = self._unused(self.orphan_flag(r["child_key"]), taken)
                taken.add(flags[r["child_key"]])
                cols[flags[r["child_key"]]] = {"type": "categorical"}
            name = header_table_name(ispec, f, "orphans")
            ispec["tables"][name] = {"role": "entity", "primary_key": row,
                                     "columns": {row: {"type": "id"}, **cols}}
            if any(cs.get("offset_from") is not None for cs in cols.values()):
                # same-row offsets kept by _orphan_column_refs: the side table's own offset columns
                # and derive rules (their values are read in to_internal, after _split_orphans)
                sub = {"tables": {name: ispec["tables"][name]}, "rules": ispec["rules"]}
                self._column_offsets(sub)
                ispec["rules"] = sub["rules"]
            for r in list(ispec["rules"]):
                if r.get("table") != f or r.get("type") not in ("check", "derive"):
                    continue
                if r["type"] == "derive":
                    lhs, rhs = split_assignment(r["expr"])
                    used = names_in(rhs) | {lhs.strip()}
                else:
                    used = names_in(r["expr"]) | (set(scope_columns(r)) if is_scoped(r) else set())
                if used <= set(cols):
                    ispec["rules"].append({**copy.deepcopy(r), "table": name})
            if any(cs.get("offset_from") is not None for cs in cols.values()):
                # after the copied derives, so an offset reads the derive of its base
                self._order_derives(ispec)
            self.orphans[f] = {"table": name, "row": row, "flags": flags,
                               "fks": [(r["child_key"], r["parent"], U[r["parent"]]["primary_key"]) for r in fks],
                               "anchor": anchor, "orphans": keep_orph,
                               # fact.null_anchor: keep (Prop. 1902): rows whose anchor key is null join the table
                               "null_key": null_key}

    @staticmethod
    def _unused(name, taken):
        while name in taken:
            name += "_"
        return name

    def _orphan_column_refs(self, f, cols):
        """Offset and ratio options of the orphan table's columns.  The table is added after the plan has
        turned those options into derive rules on the fact.  An offset from another column of the same
        rows (a transfer's out time from its in time) is kept: the caller turns it into the side table's
        own offset column and derive rule, so the gap keeps its law on those rows.  An offset or ratio
        through a foreign key (fk.col) cannot reach a missing parent, and ratios are left out with it;
        those columns are modelled on their own values (their joint law with the other columns of those
        rows is kept by the generator), with a note.  Sequence columns (1..n within a fact's key) were
        left out with the keys."""
        dropped = []
        for c, cs in cols.items():
            base = cs.get("offset_from")
            if isinstance(base, str) and "." not in base and base in cols and base != c:
                fb = cs.get("offset_fallback")
                if fb is not None and not (isinstance(fb, str) and "." not in fb and fb in cols):
                    dropped.append(f"{c}.offset_fallback {fb}")
                    cs.pop("offset_fallback", None)
            else:
                if base is not None:
                    dropped.append(f"{c}.offset_from {base}")
                cs.pop("offset_from", None)
                cs.pop("offset_base", None)
                cs.pop("offset_fallback", None)
            for opt in ("ratio_of", "ratio_same_as"):
                if cs.get(opt) is not None:
                    dropped.append(f"{c}.{opt} {cs[opt]}")
                cs.pop(opt, None)
        if dropped:
            self.log_notes = getattr(self, "log_notes", {})
            self.log_notes[f"{f}.orphans columns"] = "modelled on their own values in the orphan rows: " + \
                ", ".join(dropped)

    # ------------------------------------------------------------------ spec
    def _split_header(self, s, f):
        T = s["tables"][f]
        h = dict(T["fact"]["header"])
        key, hc, line = h["key"], list(h["columns"]), h.get("line_number")
        H = header_table_name(s, f, key)
        hset = set(hc)
        rels = s["relationships"]
        # header columns that are lookups must start from a header key
        for c in hc:
            cs = T["columns"][c]
            if cs["type"] == "lookup" and cs["lookup"].split(".")[0] not in hset:
                raise SpecError(f"{f}: header column {c} is a lookup through {cs['lookup'].split('.')[0]}, "
                                "which is not a header column")
        hcols = {key: {"type": "id", "nullable": False}}
        hcols.update({c: copy.deepcopy(T["columns"][c]) for c in hc})
        s["tables"][H] = {"role": "entity", "primary_key": key, "columns": hcols, "unique": [],
                          "partial_unique": [], "virtual_header_of": f}
        for r in rels:
            if r["child"] == f and not r.get("composite") and r["child_key"] in hset:
                r["child"] = H
        for c, cs in T["columns"].items():
            # a line column offset from a parent through a key that moves to the header
            # (ship date from order_id.orderdate) now reaches it through the header key
            for opt in ("offset_from", "offset_fallback"):
                of = cs.get(opt)
                if c not in hset and isinstance(of, str) and "." in of and of.split(".")[0] in hset:
                    cs[opt] = f"{key}.{of}"
        for c in hc:
            T["columns"][c] = {"type": "lookup", "lookup": f"{key}.{c}", "nullable": True}
        T["columns"][key] = {"type": "id", "nullable": False}
        if line:
            T["columns"][line] = {"type": "sequence", "within": key, "nullable": False}
        rels.append({"child": f, "child_key": key, "parent": H, "parent_key": key, "kind": "many_to_one",
                     "composite": False, "name": f"{f}.{key}->{H}"})
        fact = dict(T["fact"])
        user_anchor = fact.get("anchor")
        fact.pop("header", None)
        fact["anchor"] = H
        line_parents = {r["parent"] for r in rels if r["child"] == f and not r.get("composite") and r["parent"] != H}
        if fact.get("partner") not in line_parents:
            fact.pop("partner", None)
        if fact.get("time_column") in hset:
            fact.pop("time_column", None)
            fact.pop("time_bucket", None)
        if isinstance(fact.get("condition_on_parents"), list):
            fact["condition_on_parents"] = [x for x in fact["condition_on_parents"] if x.split(".")[0] in line_parents]
        T["fact"] = fact
        seq = T.get("sequence")
        if isinstance(seq, dict) and seq.get("time") in hset and seq.get("entity") in hset:
            s["tables"][H]["sequence"] = T.pop("sequence")     # one time per order, on its header
        keep_u = []
        for u in T.get("unique", []):
            if set(u) <= hset | {key} and key not in u:
                s["tables"][H]["unique"].append(list(u))
            elif not (set(u) == {key}):
                keep_u.append(u)
        T["unique"] = keep_u
        # rules: header-only rules move to the header table
        for r in s["rules"]:
            if r["type"] in ("check", "derive") and r["table"] == f:
                used = {n.split(".")[0] for n in names_in(split_assignment(r["expr"])[1]
                                                         if r["type"] == "derive" else r["expr"])}
                used |= set(scope_columns(r)) if is_scoped(r) else set()    # a scope reads its group and order
                lhs = split_assignment(r["expr"])[0] if r["type"] == "derive" else None
                if used <= hset and (lhs is None or lhs in hset):
                    r["table"] = H
                elif lhs in hset:
                    raise SpecError(f"{f}: derive rule '{r['expr']}' defines header column {lhs} from line columns")
                else:
                    # a line rule reading a parent through a header key (ship_date.d_date -
                    # sold_date.d_date) now reaches it through the header
                    if r["type"] == "derive":
                        rhs = split_assignment(r["expr"])[1]
                        new = prefix_paths(rhs, hset, key)
                        if new != rhs:
                            r["expr"] = f"{lhs} = {new}"
                    else:
                        r["expr"] = prefix_paths(r["expr"], hset, key)
            elif r["type"] == "aggregate" and r.get("from") == f:
                via = next((x for x in rels if x["child"] == H and x["parent"] == r["table"]
                            and r.get("via") in (None, x["name"])), None)
                if via is not None:
                    of = r.get("of")
                    if of is not None and not {n.split(".")[0] for n in names_in(of)} <= hset:
                        raise SpecError(f"aggregate {r['table']}.{r['column']}: it reads line columns of {f} "
                                        "through a header key; aggregate a header column instead")
                    if r.get("agg", "count") in ("count", "exists") and of is None:
                        raise SpecError(f"aggregate {r['table']}.{r['column']}: counting rows of {f} through a "
                                        "header key is ambiguous (orders or lines); use count_distinct of the key")
                    r["from"] = H
        # scale: orders follow the parent the fact was anchored on (customers)
        hparents = [r["parent"] for r in rels if r["child"] == H and r.get("kind") == "many_to_one"
                    and not r.get("offset_from")]
        scale_from = user_anchor if user_anchor in hparents else next(
            (p for p in hparents if s["tables"][p].get("mode") != "copy"), None)
        self.headers[f] = {"table": H, "key": key, "columns": hc, "line": line, "scale_from": scale_from}

    def _dimensions(self, s, e):
        T = s["tables"][e]
        for d in T.pop("dimensions"):
            key, cols = d["key"], list(d["columns"])
            D = header_table_name(s, e, key)
            s["tables"][D] = {"role": "entity", "mode": "copy", "primary_key": key,
                              "columns": {key: {"type": "id", "nullable": False},
                                          **{c: copy.deepcopy(T["columns"][c]) for c in cols}},
                              "unique": [], "partial_unique": [], "virtual_dimension_of": e}
            for r in s["rules"]:
                if r["table"] == e and r["type"] == "derive" and split_assignment(r["expr"])[0] in cols:
                    raise SpecError(f"{e}: {split_assignment(r['expr'])[0]} is derived and also determined by "
                                    f"dimension {key}")
            anchor = d.get("anchor")
            if anchor == key:
                # self-anchored (no label to anchor on): the code stays a modelled attribute
                # with its dependence on the other columns, and the columns it determines are
                # read from the dimension by the code's value (keyed lookups)
                for c in cols:
                    T["columns"][c] = {"type": "lookup", "nullable": True,
                                       "lookup": {"table": D, "match": {key: key}, "value": c}}
                T["unique"] = [u for u in T.get("unique", []) if not set(u) & set(cols)]
                # a determined link (genre of a track, fixed by its album) is read, not drawn
                s["relationships"] = [r for r in s["relationships"]
                                      if not (r["child"] == e and r.get("child_key") in cols)]
                self.dims.setdefault(e, []).append({"table": D, "key": key, "columns": cols})
                continue
            for c in cols:
                if c != anchor:
                    T["columns"][c] = {"type": "lookup", "lookup": f"{key}.{c}", "nullable": True}
            if anchor:
                # the anchor (a country) stays a modelled attribute, so the entity's other
                # attributes (latitude) keep their dependence on it, and the link is
                # conditioned on it: k is drawn among the dimension rows of that country
                s["rules"].append({"table": e, "type": "check", "expr": f"{key}.{anchor} == {anchor}",
                                   "anchor_link": key})
            T["columns"][key] = {"type": "id", "nullable": True}
            T["unique"] = [u for u in T.get("unique", []) if not set(u) & set(cols)]
            s["relationships"].append({"child": e, "child_key": key, "parent": D, "parent_key": key,
                                       "kind": "many_to_one", "composite": False, "name": f"{e}.{key}->{D}",
                                       **({"anchor": anchor} if anchor else {})})
            self.dims.setdefault(e, []).append({"table": D, "key": key, "columns": cols})

    def _column_offsets(self, s):
        for t, T in s["tables"].items():
            for c, cs in list(T["columns"].items()):
                base = cs.get("offset_from")
                if base is None or cs["type"] == "lookup":
                    continue
                unit = "day" if cs["type"] in ("date", "datetime") else "number"
                # a date offset from a year column (an admission in the patient's anchor year,
                # a sale in the model year) starts from 1 January of that year
                # (a candidate here; to_internal keeps it only when the source values are years)
                # offset_base: year or days names a number base's unit; auto reads it as years when its
                # source values are whole numbers 1000-3000
                ob = cs.pop("offset_base", None) or "auto"
                year = unit == "day" and ob != "days" and _base_type(s, t, str(base)) in ("integer", "float")
                bexpr = f"year_start({base})" if year else str(base)
                # offset_fallback: the base of rows whose offset_from base is null (an event with no
                # admission starts from the patient's anchor year)
                fb = cs.pop("offset_fallback", None) if unit == "day" else None
                fyear = fb is not None and _base_type(s, t, str(fb)) in ("integer", "float")
                oc = OFFSET_PREFIX + c
                T["columns"][oc] = {"type": "integer" if cs["type"] in ("date", "integer") else "float",
                                    "nullable": True}
                # unit and type as in col_offsets, so this first rule takes a date's calendar-day base too
                o_ = {"base": str(base), "base_expr": bexpr, "fallback": None if fb is None else str(fb),
                      "fallback_year": fyear, "unit": unit, "type": T["columns"][oc]["type"]}
                rule = {"table": t, "type": "derive", "expr": f"{c} = add_days({offset_base_expr(o_)}, {oc})"
                        if unit == "day" else f"{c} = {base} + {oc}"}
                s["rules"].append(rule)
                cs.pop("offset_from")
                self.col_offsets.append({"table": t, "column": c, "base": base, "offset": oc, "unit": unit,
                                         "type": T["columns"][oc]["type"], "rule": rule, "year_base": year,
                                         "base_expr": bexpr, "base_unit": ob, "fallback": o_["fallback"],
                                         "fallback_year": fyear, "year_cand": year, "fallback_cand": fyear})

    def _ratios(self, s):
        for t, T in s["tables"].items():
            for c, cs in list(T["columns"].items()):
                of = cs.get("ratio_of")
                if of is None or cs["type"] == "lookup":
                    continue
                same = cs.get("ratio_same_as")
                rc = RATIO_PREFIX + (same or c)
                if not same:
                    T["columns"][rc] = {"type": "categorical", "nullable": True}
                s["rules"].append({"table": t, "type": "derive", "expr": f"{c} = {of} * {rc}"})
                cs.pop("ratio_of")
                cs.pop("ratio_same_as", None)
                self.ratios.append({"table": t, "column": c, "of": of, "factor": rc, "own": not same})

    def _group_effects(self, s):
        """A group effect on a ratio column (unit price = list price x factor) is a
        group effect on its factor; on a header column it moves to the header."""
        for t, T in list(s["tables"].items()):
            keep = []
            for g in T.get("group_effects", []):
                g = dict(g)
                rat = next((r for r in self.ratios if r["table"] == t and r["column"] == g["column"]), None)
                if rat is not None:
                    g["column"] = rat["factor"]
                cs = T["columns"].get(g["column"], {})
                if cs.get("type") == "lookup" and t in self.headers and \
                        cs["lookup"] == f"{self.headers[t]['key']}.{g['column']}":
                    hd = self.headers[t]
                    if not all(b in hd["columns"] for b in g["by"]):
                        raise SpecError(f"{t}: group_effects on header column {g['column']} must group by header "
                                        "columns")
                    s["tables"][hd["table"]].setdefault("group_effects", []).append(g)
                    continue
                keep.append(g)
            if "group_effects" in T:
                T["group_effects"] = keep
            if T.get("link_affinity") and t in self.headers:
                hd = self.headers[t]
                stay = []
                for la in T["link_affinity"]:
                    heads = {str(x).split(".")[0] for x in la["match"]}
                    if heads <= set(hd["columns"]):
                        s["tables"][hd["table"]].setdefault("link_affinity", []).append(la)
                    else:
                        stay.append(la)
                T["link_affinity"] = stay

    @staticmethod
    def _order_derives(s):
        """Derive rules of a table ordered so that each comes after the rules that
        define the columns it reads (the engine applies them in list order)."""
        rules = s["rules"]
        der = [i for i, r in enumerate(rules) if r["type"] == "derive"]
        lhs = {i: (rules[i]["table"], split_assignment(rules[i]["expr"])[0]) for i in der}
        defined = {v: i for i, v in lhs.items()}
        deps = {i: {defined[(rules[i]["table"], n)] for n in names_in(split_assignment(rules[i]["expr"])[1])
                    if (rules[i]["table"], n) in defined and defined[(rules[i]["table"], n)] != i} for i in der}
        order, done = [], set()
        while len(order) < len(der):
            ready = [i for i in der if i not in done and deps[i] <= done]
            if not ready:
                cyc = [f"{rules[i]['table']}: {rules[i]['expr']}" for i in der if i not in done]
                raise SpecError("derived columns depend on each other in a cycle (ratio_of, offset_from and derive "
                                "rules included): " + "; ".join(cyc[:4]))
            for i in ready:
                order.append(i)
                done.add(i)
        it = iter(order)
        s["rules"] = [rules[next(it)] if r["type"] == "derive" else r for r in rules]

    def _offsets(self, s):
        for r in s["relationships"]:
            if r.get("kind") == "many_to_one" and not r.get("composite") and r["child"] in s["tables"] and \
                    s["tables"][r["child"]]["columns"].get(r["child_key"], {}).get("type") == "lookup":
                # a key that is a lookup (territory of the customer's geography) is
                # computed, not chosen: its link is kept for paths but not modelled.  With
                # on_null_path: link the link stays modelled: its drawn key is kept on the rows
                # whose path key is null (prepare.lookup_column)
                if null_path_link(s, r["child"], r["child_key"]) is None:
                    r["kind"] = "derived"
                continue
            if r.get("offset_from") is None:
                continue
            t, c, p = r["child"], r["child_key"], r["parent"]
            base = next((x for x in s["relationships"] if x["child"] == t and x["child_key"] == r["offset_from"]
                         and not x.get("composite")), None)
            if base is None:
                # a line key offset from a key of its order header (a line's ship date from the
                # order's date): the base is the header column, read on the line as a lookup
                hd = self.headers.get(t)
                base = next((x for x in s["relationships"] if hd and x["child"] == hd["table"]
                             and x["child_key"] == r["offset_from"] and not x.get("composite")), None)
                if base is None:
                    raise SpecError(f"{r['name']}: offset_from {r['offset_from']} is not a key of {t} "
                                    "or of its order header")
                if base["parent"] != p:
                    raise SpecError(f"{r['name']}: offset_from {r['offset_from']} references {base['parent']}, "
                                    f"not {p}")
                r["via_header"] = True
            otype = s["tables"][p]["columns"][r["order_by"]]["type"]
            unit = "day" if otype in ("date", "datetime") else "number"
            r["kind"] = "derived"
            r["unit"] = unit
            r["offset_column"] = OFFSET_PREFIX + c
            s["tables"][t]["columns"][r["offset_column"]] = {
                "type": "integer" if otype in ("date", "integer") else "float", "nullable": True}
            self.offsets.append({"table": t, "rel": r})

    # ---------------------------------------------------------------- tables
    def to_internal(self, tables, headers=None, sampled=()):
        """Internal tables from source tables.  headers maps a fact given as a sample
        (pushdown) to its header rows and header violations, computed over all rows
        (relsynth.pushdown.stats.TableStats.first_rows)."""
        headers = headers or {}
        out = {t: df for t, df in tables.items() if t not in self.views}
        self.log, self.notes = {}, {}
        self._unknown_hit = {}
        for t, ks in self.unknown.items():
            if t not in out:
                continue
            pk = self.user["tables"][t].get("primary_key")
            m = _keystr(out[t][pk]).isin(ks).to_numpy()
            self.unknown_rows[t] = out[t][m].copy()
            out[t] = out[t][~m].reset_index(drop=True)
            for r in self.user["relationships"]:
                if r["parent"] != t or r.get("composite") or r["child"] not in out:
                    continue
                ck = r["child_key"]
                v = _keystr(out[r["child"]][ck])
                hit = v.isin(ks).to_numpy()
                self.unknown_refs[(r["child"], ck, t)] = {
                    "counts": np.array([float((v == k).sum()) for k in ks]), "null": float(v.isna().sum()),
                    "rows": float(len(v))}
                self._unknown_hit[(r["child"], ck)] = hit
                if hit.any():
                    df = out[r["child"]].copy()
                    df[ck] = df[ck].astype(object).where(~hit, None)
                    out[r["child"]] = df
        self.ref_frames = {t: tables[t] for t in self.refs if t in tables}
        for k, v in getattr(self, "log_notes", {}).items():
            self.notes[k] = v
        for f, o in list(self.orphans.items()):
            if f in sampled:
                # a fact read through statistics (pushdown) is modelled from its counts, which
                # cannot tell its orphan rows apart: they stay out as with drop
                self.notes[f"{f}.orphans"] = "keep not applied (fact read through statistics): orphan rows" + \
                    (" and rows with a null anchor" if o.get("null_key") is not None else "") + " dropped"
                self._drop_orphan_table(f, o)
                continue
            out = self._split_orphans(f, o, out)
        for f, h in self.headers.items():
            if f in headers:
                H, diff = headers[f]
                self.log[f] = {"header_rows": len(H), "header_violations": diff}
                out[h["table"]] = canonical_order(H, h["key"])
                continue
            df = out[f]
            cols = [h["key"]] + h["columns"]
            sub = df[cols]
            H = sub.drop_duplicates(h["key"]).reset_index(drop=True)
            # cells that differ from their key's header row (the first row): FD violations
            from .pushdown.stats import first_row_differences
            diff = first_row_differences(sub.reset_index(drop=True), [h["key"]], list(h["columns"]))
            self.log[f] = {"header_rows": len(H), "header_violations": diff}
            out[h["table"]] = canonical_order(H, h["key"])     # in key order, as computed in a database
        for e, ds in self.dims.items():
            df = out[e]
            for d in ds:
                sub = df[[d["key"]] + d["columns"]]
                sub = sub[sub[d["key"]].notna()]
                D = sub.drop_duplicates(d["key"]).reset_index(drop=True)
                first = sub.groupby(_keystr(sub[d["key"]]).to_numpy(dtype=object), sort=False).transform("first")
                diff = sum(int((~((sub[c].astype(object) == first[c].astype(object)) |
                                  (sub[c].isna() & first[c].isna()))).sum()) for c in d["columns"])
                self.notes[f"{e}.{d['key']}"] = {"dimension_rows": len(D), "violations": diff}
                out[d["table"]] = D
        for o in self.offsets:
            r = o["rel"]
            t = o["table"]
            df = out[t].copy()
            par = out[r["parent"]]
            pk = self.spec["tables"][r["parent"]]["primary_key"]
            off = offset_values(df[r["offset_from"]], df[r["child_key"]], par[pk], par[r["order_by"]], r["unit"])
            if self.spec["tables"][t]["columns"][r["offset_column"]]["type"] == "integer":
                off = pd.array(np.where(np.isfinite(off), np.round(off), np.nan), dtype="Float64").astype("Int64")
            df[r["offset_column"]] = off
            out[t] = df
        from .expr import _days
        from .prepare import make_resolver
        for o in self.col_offsets:
            df = out[o["table"]].copy()
            # a base through foreign keys (an order line's ship date from its order's date)
            # is read from the parent's source row; a row without a parent has no gap
            res_ = make_resolver(self.spec, o["table"], df, out)

            def read(p, df=df, res_=res_):
                return res_(p) if "." in p else df[p]
            base = read(o["base"])
            if o["unit"] == "day":
                # decided afresh on each source from the declared candidates, so a refit on other
                # data (or the next partition) is not bound by an earlier source's values
                year = bool(o.get("year_cand", o.get("year_base")))
                if year and o.get("base_unit") != "year" and not _looks_like_years(base):
                    # a number base that holds no calendar years (day numbers, serial dates)
                    # stays a day number, as before year bases were read
                    year = False
                o["year_base"] = year
                o["base_expr"] = f"year_start({o['base']})" if year else str(o["base"])
                if year:
                    self.notes[f"{o['table']}.{o['column']}"] = {"offset_from_year": o["base"]}
                elif self.notes.get(f"{o['table']}.{o['column']}") == {"offset_from_year": o["base"]}:
                    del self.notes[f"{o['table']}.{o['column']}"]
                fcand = bool(o.get("fallback_cand", o.get("fallback_year")))
                o["fallback_year"] = fcand and _looks_like_years(read(o["fallback"]))
                a = _days(np.asarray(df[o["column"]], dtype=object))
                if _day_target(o):
                    # a date column may hold a time of day (coerce keeps it): its calendar day, like the
                    # base's, so a same-day pair has gap 0 (Prop. 2000)
                    a = np.floor(a)
                b = offset_days(o, read)
            else:
                a = pd.to_numeric(df[o["column"]], errors="coerce").to_numpy(dtype=float)
                b = pd.to_numeric(pd.Series(np.asarray(base, dtype=object)), errors="coerce").to_numpy(dtype=float)
            off = a - b
            if o["unit"] == "day":
                # the date stays within its source range: a + gap is capped at the latest
                # source date (right-censoring at the extract date: a late base leaves little
                # room), the bound its own marginal kept before it was drawn as an offset;
                # rows within the range are unchanged
                hi = float(np.nanmax(a)) if np.isfinite(a).any() else None
                bx = offset_base_expr(o)
                o["rule"]["expr"] = (f"{o['column']} = add_days({bx}, {o['offset']})" if hi is None else
                                     f"{o['column']} = add_days({bx}, minimum({o['offset']}, "
                                     f"{hi!r} - days({bx})))")
            if o["type"] == "integer":
                off = pd.array(np.where(np.isfinite(off), np.round(off), np.nan), dtype="Float64").astype("Int64")
            df[o["offset"]] = off
            out[o["table"]] = df
        for o in sorted(self.ratios, key=lambda o: not o["own"]):
            out[o["table"]] = self._ratio_factor(o, out[o["table"]], out)
        return out

    def _ratio_factor(self, o, df, out):
        """Factor y / x of each row at the coarsest precision (2..8 decimals) that
        reproduces the stored y on at least 99.9% of rows, round(x * f, d) = y with
        d the stored decimals of y; factors seen in fewer than 5 rows (or beyond
        the 200 most common) are snapped to the nearest common factor."""
        from .prepare import make_resolver
        from .profiling import decimals
        df = df.copy()
        t, c, of = o["table"], o["column"], o["of"]
        x = pd.to_numeric(pd.Series(np.asarray(make_resolver(self.spec, t, df, out)(of) if "." in of else df[of],
                                               dtype=object)), errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y) & (x != 0)
        if not o["own"]:
            f = pd.to_numeric(df[o["factor"]], errors="coerce").to_numpy(dtype=float)
            d = decimals(df[c])
            rep_ = np.isclose(np.round(x * f, d if d is not None else 9), y, atol=0.5 * 10.0 ** -(d or 9) + 1e-12)
            self.notes[f"{t}.{c}"] = {"factor": o["factor"], "reproduced": round(float(rep_[ok].mean()) if ok.any() else 1.0, 6)}
            return df
        r = np.where(ok, y / np.where(ok, x, 1.0), np.nan)
        d = decimals(df[c])
        dd = d if d is not None else 9
        best = None
        for k in range(2, 9):
            rk = np.round(r, k)
            share = float(np.mean(np.isclose(np.round(x[ok] * rk[ok], dd), y[ok], atol=0.5 * 10.0 ** -dd + 1e-12))) \
                if ok.any() else 1.0
            if best is None or share > best[1] + 1e-12:
                best = (k, share, rk)
            if share >= 0.999:
                best = (k, share, rk)
                break
        k, share, rk = best
        vals, cnt = np.unique(rk[ok], return_counts=True)
        keep = cnt >= 5
        if keep.sum() > 200:
            keep = np.zeros(len(cnt), bool)
            keep[np.argsort(-cnt)[:200]] = True
        common = np.sort(vals[keep]) if keep.any() else vals
        snapped = rk.copy()
        if len(common):
            pos = np.clip(np.searchsorted(common, rk[ok]), 1, max(len(common) - 1, 1))
            lo, hi = common[pos - 1], common[np.minimum(pos, len(common) - 1)]
            snapped[ok] = np.where(np.abs(rk[ok] - lo) <= np.abs(hi - rk[ok]), lo, hi) if len(common) > 1 \
                else common[0]
        df[o["factor"]] = pd.Series(np.where(ok, snapped, np.nan), index=df.index).astype(object).where(ok, None)
        self.notes[f"{t}.{c}"] = {"factor": o["factor"], "decimals": k, "levels": int(len(common)),
                                "reproduced": round(share, 6), "snapped_rows": int(np.sum(snapped[ok] != rk[ok]))}
        return df

    def _split_orphans(self, f, o, out):
        """The rows of fact f with a key naming no row of its parent (orphans: keep), or with a null
        anchor key in the source (null_anchor: keep), go to f's orphan table (_orphan_tables), with
        the state of each foreign key; f keeps the other rows.  When
        no row is an orphan, the table is taken out of the model."""
        name = o["table"]
        cols = [c for c in self.spec["tables"][name]["columns"] if c != o["row"]]
        df = out.get(f, pd.DataFrame(columns=[k for k, _, _ in o["fks"]]))
        state, miss = {}, np.zeros(len(df), bool)
        keep_orph = o.get("orphans", True)
        src = {"rows": float(len(df)), "keys": {}}
        for ck, parent, pk in o["fks"]:
            v = _keystr(df[ck])
            known = set(_keystr(out[parent][pk]).dropna()) if parent in out else set()
            known |= set(self.unknown.get(parent, []))
            isn = v.isna().to_numpy()
            m = ~isn & ~v.isin(known).to_numpy()
            state[ck] = np.where(isn, "null", np.where(m, "missing", "valid"))
            if not keep_orph:
                continue           # null_anchor only: rows naming no parent are dropped as before
            miss |= m
            if m.any():
                src["keys"][ck] = v[m].value_counts().to_numpy(dtype=np.int64)
        n_missing = int(miss.sum())
        if o.get("null_key") is not None and o["null_key"] in df.columns:
            # rows whose anchor key is null in the source (fact.null_anchor: keep); a reference to an
            # unknown member was nulled by to_internal and is not one of them
            nulla = df[o["null_key"]].isna().to_numpy().copy()
            hit = getattr(self, "_unknown_hit", {}).get((f, o["null_key"]))
            if hit is not None and len(hit) == len(nulla):
                nulla &= ~hit
            if not keep_orph:
                # orphans: drop: a null-anchor row that also names a missing parent is dropped as before
                for ck in state:
                    nulla &= state[ck] != "missing"
            miss |= nulla
            # keys the anchor determines (a lookup through the anchor key, the patient of a visit),
            # held by these rows: how many rows each value has, so the returned rows keep that
            # clumping (orphans_external) instead of one borrowed value per row
            held = {}
            for ck in state:
                cs = (self.user["tables"][f]["columns"].get(ck) or {})
                if ck != o["null_key"] and cs.get("type") == "lookup" and \
                        str(cs.get("lookup", "")).split(".")[0] == o["null_key"]:
                    hv = _keystr(df[ck])[nulla & (state[ck] == "valid")]
                    if len(hv):
                        held[ck] = hv.value_counts().to_numpy(dtype=np.int64)
            if held:
                src["held"] = held
        lo = int(((self.user.get("synthesis") or {}).get("facts") or {}).get("orphans_min_rows", 30))
        if miss.sum() < max(lo, 1):
            if miss.any():
                self.notes[f"{f}.orphans"] = (f"keep not applied: {int(miss.sum())} rows with a key naming no parent "
                                              f"row or a null anchor, fewer than facts.orphans_min_rows {lo}; "
                                              "dropped")
            self._drop_orphan_table(f, o)
            return out
        orph = df[miss]
        frame = {o["row"]: np.arange(1, int(miss.sum()) + 1)}
        for c in cols:
            ck = next((k for k, _, _ in o["fks"] if o["flags"][k] == c), None)
            if ck is not None:
                frame[c] = state[ck][miss]
            elif c in orph.columns:
                frame[c] = orph[c].to_numpy()
            else:
                # the side table's own offset columns, read from its rows after the split
                frame[c] = np.full(int(miss.sum()), np.nan)
        out[name] = pd.DataFrame(frame)
        out[f] = df[~miss].reset_index(drop=True)
        src["orphans"] = float(miss.sum())
        self.orphan_src[f] = src
        if miss.any():
            n_null = int(miss.sum()) - n_missing
            self.notes[f"{f}.orphans"] = (f"{n_missing} rows with a key naming no parent row kept "
                                          f"(modelled as {name}, returned with new dangling keys)"
                                          if o.get("null_key") is None else
                                          f"{n_missing} rows with a key naming no parent row and {n_null} rows with "
                                          f"a null anchor kept (modelled as {name}; dangling keys are new, null "
                                          "anchors stay null)")
        return out

    def _drop_orphan_table(self, f, o):
        """Nothing to keep: the internal table and its rules leave the model (in place, as the
        synthesizer holds this spec), so the draws are those of drop."""
        self.spec["tables"].pop(o["table"], None)
        self.spec["rules"][:] = [r for r in self.spec["rules"] if r.get("table") != o["table"]]
        self.col_offsets[:] = [c for c in self.col_offsets if c["table"] != o["table"]]
        self.orphans.pop(f, None)

    def orphans_external(self, res, out, rng):
        """The rows of each orphan table back as rows of their fact: a fact row drawn at
        random from the synthetic fact supplies the columns the orphan table does not model
        (keys that are set, and what is read through them), the orphan row its own columns;
        a key marked null is null, and a key marked missing gets a new value that names no
        synthetic parent row, the rows spread over new keys with the source's rows per
        missing key (a Bayesian bootstrap of those counts).  Lookups that start from a null
        or missing key are null.  New primary keys continue the fact's."""
        U = self.user["tables"]
        self._kept_null = {}
        for f, o in self.orphans.items():
            name = o["table"]
            od = out.get(name)
            res.pop(name, None)
            if od is None or not len(od) or f not in res:
                continue
            df, k = res[f], len(od)
            if len(df):
                # each orphan row takes a fact row whose keys are set where its own are valid
                need = np.column_stack([od[o["flags"][ck]].astype(str).to_numpy() == "valid"
                                        for ck, _, _ in o["fks"]]) if o["fks"] else np.zeros((k, 0), bool)
                have = np.column_stack([df[ck].notna().to_numpy() for ck, _, _ in o["fks"]]) if o["fks"] \
                    else np.zeros((len(df), 0), bool)
                pick = np.zeros(k, np.int64)
                pats, inv = np.unique(need, axis=0, return_inverse=True)
                for j, pat in enumerate(pats):
                    rows = np.flatnonzero(np.asarray(inv).reshape(-1) == j)
                    cand = np.flatnonzero(have[:, pat].all(1)) if pat.any() else np.arange(len(df))
                    cand = cand if len(cand) else np.arange(len(df))
                    pick[rows] = cand[rng.integers(0, len(cand), size=len(rows))]
                pick = self._held_groups(f, o, od, df, pick, need, have, rng)
                new = df.iloc[pick].reset_index(drop=True).copy()
            else:
                # no synthetic fact row to borrow from: the rows keep their own columns, and their
                # set keys are drawn from the synthetic parents below
                new = pd.DataFrame({c: pd.Series([None] * k, dtype=object) for c in df.columns})
            for c in od.columns:
                if c in new.columns and c != o["row"]:
                    new[c] = od[c].to_numpy()
            dead = set()
            for ck, parent, pk in o["fks"]:
                flag = od[o["flags"][ck]].astype(str).to_numpy()
                col = new[ck].astype(object).to_numpy(copy=True)
                col[flag == "null"] = None
                mi = np.flatnonzero(flag == "missing")
                if len(mi):
                    col[mi] = self._dangling_keys(len(mi), self.orphan_src.get(f, {}).get("keys", {}).get(ck),
                                                  res.get(parent), pk, rng)
                lost = np.flatnonzero((flag == "valid") & pd.isna(col))
                par = res.get(parent)
                if len(lost) and par is not None and pk in par.columns and len(par):
                    # a key set in the orphan row whose borrowed row has it null (no synthetic fact row
                    # sets every key the row needs): a synthetic parent row drawn uniformly
                    pv = par[pk].dropna().to_numpy(dtype=object)
                    if len(pv):
                        col[lost] = pv[rng.integers(0, len(pv), size=len(lost))]
                new[ck] = col
                dead |= {ck} if (flag != "valid").any() else set()
            for c, cs in U[f]["columns"].items():
                # a key drawn where its path is null (on_null_path: link, Prop. 1900), and on rows with
                # a null anchor a key whose own state the table models (Prop. 1902), keeps the value
                # its borrowed fact row holds
                if cs.get("type") == "lookup" and c in new.columns and cs.get("on_null_path") != "link":
                    first = str(cs.get("lookup", "")).split(".")[0]
                    if first in dead:
                        fc = od[o["flags"][first]].astype(str).to_numpy()
                        clear = np.asarray(fc != "valid").copy()
                        nk = o.get("null_key")
                        if nk is not None and c in o["flags"]:
                            # only on the rows whose anchor is null, not on dangling ones
                            clear &= od[o["flags"][nk]].astype(str).to_numpy() != "null"
                        v = new[c].astype(object).to_numpy(copy=True)
                        v[clear] = None
                        new[c] = v
            pkc = U[f].get("primary_key")
            if isinstance(pkc, str) and pkc in df.columns:
                num = pd.to_numeric(df[pkc], errors="coerce")
                if num.notna().all() and len(num):
                    new[pkc] = np.arange(int(num.max()) + 1, int(num.max()) + 1 + k)
                else:
                    new[pkc] = self._fresh_keys("O", k, set(df[pkc].dropna().astype(str)))
            new = new.drop(columns=[c for c in new.columns if c not in df.columns])
            res[f] = pd.concat([df, new], ignore_index=True) if len(df) else new
            nk = o.get("null_key")
            if nk is not None and nk in o["flags"]:
                # the rows returned with a genuine null anchor: unknown_external must not turn them
                # into references to an unknown member
                kept = od[o["flags"][nk]].astype(str).to_numpy() == "null"
                self._kept_null[(f, nk)] = np.concatenate([np.zeros(len(df), bool), kept])
        return res

    @staticmethod
    def _key_groups(m, counts, rng):
        """m rows spread over as many keys as the source's rows per key give (a Bayesian
        bootstrap of those counts): the key index of each row, and the number of keys."""
        counts = np.asarray(counts if counts is not None and len(counts) else [1], dtype=float)
        n_keys = max(1, int(round(m / counts.mean())))
        w = rng.choice(counts, size=n_keys) * rng.dirichlet(np.ones(n_keys))
        return rng.choice(n_keys, size=m, p=w / w.sum()), n_keys

    def _held_groups(self, f, o, od, df, pick, need, have, rng):
        """Rows with a null anchor (null_anchor: keep) that hold a key the anchor determines
        (the patient of an emergency visit) share its values as in the source: the rows are
        cut into groups whose sizes are drawn from the source's rows per value, and the rows of one group
        borrow fact rows that hold the same value, so what is read through it stays consistent.
        A row keeps its first borrowed row when no fact row with that value has its pattern of
        set keys.  Orphan rows and other keys are unchanged."""
        held = (self.orphan_src.get(f) or {}).get("held")
        nk = o.get("null_key")
        if not held or nk is None or nk not in o["flags"]:
            return pick
        pick = pick.copy()
        isnull = od[o["flags"][nk]].astype(str).to_numpy() == "null"
        for ck, counts in held.items():
            if ck not in o["flags"] or ck not in df.columns:
                continue
            rows = np.flatnonzero(isnull & (od[o["flags"][ck]].astype(str).to_numpy() == "valid"))
            if len(rows) < 2:
                continue
            codes, _ = pd.factorize(_keystr(df[ck]))
            order = np.argsort(codes, kind="stable")
            bounds = np.searchsorted(codes[order], np.arange(codes.max() + 2)) if len(codes) else np.zeros(1, int)
            # group sizes drawn from the source's rows per value until they cover the rows (the
            # last one cut), so the rows per key keep the source's law
            sizes, tot = [], 0
            cnt = np.asarray(counts, dtype=np.int64)
            while tot < len(rows):
                sizes.append(int(cnt[rng.integers(0, len(cnt))]))
                tot += sizes[-1]
            sizes[-1] -= tot - len(rows)
            grp = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
            # the rows of each group in one pass (stable order: as rows[grp == g], group by group)
            members = np.split(rows[np.argsort(grp, kind="stable")], np.cumsum(np.bincount(grp))[:-1])
            for rg in members:
                code = codes[pick[rg[0]]]
                if code < 0:
                    continue
                cand = order[bounds[code]:bounds[code + 1]]
                for r in rg[1:]:
                    ok = cand[have[cand][:, need[r]].all(1)] if need.shape[1] else cand
                    if len(ok):
                        pick[r] = ok[rng.integers(0, len(ok))]
        return pick

    @staticmethod
    def _dangling_keys(m, counts, parent, pk, rng):
        """m key values naming no row of the synthetic parent: as many distinct keys as the
        source's rows per missing key give for m rows, rows spread over them by those counts."""
        idx, n_keys = Plan._key_groups(m, counts, rng)
        pv = pd.to_numeric(parent[pk], errors="coerce") if parent is not None and pk in parent.columns else None
        if pv is not None and len(pv) and pv.notna().all():
            start = int(pv.max()) + 1
            return (start + idx).astype(np.int64)
        known = set(parent[pk].dropna().astype(str)) if parent is not None and pk in parent.columns else set()
        names = Plan._fresh_keys("missing-", n_keys, known)
        return np.array([names[i] for i in idx], dtype=object)

    @staticmethod
    def _fresh_keys(prefix, k, taken):
        """k text keys prefix1, prefix2, ... skipping any value in taken."""
        out, i = [], 0
        while len(out) < k:
            i += 1
            v = f"{prefix}{i}"
            if v not in taken:
                out.append(v)
        return out

    def unknown_external(self, res, rng, mode="draw"):
        """Unknown members back in the synthetic data: their rows copied, and each
        null reference turned into a reference to an unknown member with
        probability p ~ Beta(1 + references, 1 + nulls) of the source (its mean in
        mean mode), the member chosen by Dirichlet(counts + 1/2)."""
        kept = dict(getattr(self, "_kept_null", {}))
        for t, rows in self.unknown_rows.items():
            if t in res and len(rows):
                cols = [c for c in res[t].columns if c in rows.columns]
                res[t] = pd.concat([rows[cols], res[t]], ignore_index=True)
                for key in [x for x in kept if x[0] == t]:
                    kept[key] = np.concatenate([np.zeros(len(rows), bool), kept[key]])
        for (child, ck, t), st in self.unknown_refs.items():
            if child not in res or ck not in res[child].columns or st["counts"].sum() == 0:
                continue
            ks = self.unknown_rows[t][self.user["tables"][t]["primary_key"]].to_numpy(dtype=object)
            w = (st["counts"] + 0.5) / (st["counts"] + 0.5).sum() if mode == "mean" else rng.dirichlet(st["counts"] + 0.5)
            df = res[child].copy()
            col = df[ck].astype(object).to_numpy(copy=True)
            isn = pd.isna(col)
            km = kept.get((child, ck))
            if km is not None and len(km) == len(isn):
                isn = isn & ~km             # genuine null anchors kept by null_anchor: keep stay null
            nul = np.flatnonzero(isn)
            n_unk = st["counts"].sum()
            pool = None
            if km is not None and len(km) == len(df):
                # a fact whose genuine null anchors came back (null_anchor: keep): the unknown
                # member's share p ~ Beta(1 + unknown, 1 + set) of the rows with a set anchor is
                # restored by cloning rows that have one, as for a fact without nulls
                a, b = 1 + n_unk, 1 + st["rows"] - n_unk - st["null"]
                p = a / (a + b) if mode == "mean" else float(rng.beta(a, b))
                pick = nul
                pool = np.flatnonzero(~km)
                extra = int(round(p * len(pool) / max(1 - p, 1e-9))) - len(nul)
            elif st["null"] > 0 or self.user["tables"][child]["role"] != "fact":
                # the link model drew nulls for both: split them with q ~ Beta(1 + unknown, 1 + null)
                a, b = 1 + n_unk, 1 + st["null"]
                q = a / (a + b) if mode == "mean" else float(rng.beta(a, b))
                pick = nul[rng.random(len(nul)) < q]
                extra = 0
            else:
                # a fact leaves rows without a dimension member out of its model: their
                # share p ~ Beta(1 + unknown, 1 + rest) is restored by drawing that many
                # rows from the synthetic rows (the other columns' law given a known
                # member, i.e. the unknown member assumed missing at random)
                a, b = 1 + n_unk, 1 + st["rows"] - n_unk
                p = a / (a + b) if mode == "mean" else float(rng.beta(a, b))
                pick = nul
                extra = int(round(p * len(df) / max(1 - p, 1e-9))) - len(nul)
            if len(pick) and len(ks):
                col[pick] = ks[rng.choice(len(ks), size=len(pick), p=w)] if len(ks) > 1 else ks[0]
                df[ck] = col
            if extra > 0 and len(df) and len(ks) and (pool is None or len(pool)):
                df = self._clone_rows(child, df, extra, ck, ks, w, rng, pool)
                for key in [x for x in kept if x[0] == child and len(kept[x]) < len(df)]:
                    # the clones are appended: they name a member, so they are no kept null anchors
                    kept[key] = np.concatenate([kept[key], np.zeros(len(df) - len(kept[key]), bool)])
            res[child] = df
        return res

    def _clone_rows(self, t, df, k, ck, ks, w, rng, pool=None):
        """k rows drawn from df (from its rows at positions pool when given) with foreign
        key ck set to an unknown member, new primary keys, and line numbers continued
        within their order."""
        T = self.user["tables"][t]
        src = df.iloc[rng.integers(0, len(df), size=k) if pool is None else pool[rng.integers(0, len(pool), size=k)]].copy()
        src[ck] = ks[rng.choice(len(ks), size=k, p=w)] if len(ks) > 1 else ks[0]
        pk = T.get("primary_key")
        if isinstance(pk, str) and pk in df.columns:
            num = pd.to_numeric(df[pk], errors="coerce")
            if num.notna().all():
                src[pk] = np.arange(int(num.max()) + 1, int(num.max()) + 1 + k)
            else:
                src[pk] = [f"{v}-U{i + 1}" for i, v in enumerate(src[pk].astype(str))]
        hd = T.get("fact", {}).get("header") or {}
        ln, hk = hd.get("line_number"), hd.get("key")
        if ln and hk and ln in df.columns:
            top = pd.to_numeric(df[ln], errors="coerce").groupby(_keystr(df[hk]).to_numpy(dtype=object)).max()
            kk = _keystr(src[hk]).to_numpy(dtype=object)
            rank = pd.Series(np.arange(k)).groupby(kk).cumcount().to_numpy() + 1
            src[ln] = top.reindex(kk).fillna(0).to_numpy() + rank
        return pd.concat([df, src], ignore_index=True)

    def to_external(self, out, rng=None, mode="draw"):
        from .prepare import derive, lookup_column, lookup_deps
        res = {}
        hidden = {h["table"] for h in self.headers.values()} | {d["table"] for ds in self.dims.values() for d in ds}
        for t, df in out.items():
            if t in hidden:
                continue
            res[t] = df[[c for c in df.columns if not str(c).startswith(HIDDEN_PREFIXES)]]
        for t in self.refs:
            if t not in res and t in self.ref_frames:
                res[t] = self.ref_frames[t]
        self._kept_null = {}
        if self.orphans:
            # first: the source's references to unknown members were read as null before the orphan
            # rows were split off (to_internal), so the restore below covers orphan rows too
            res = self.orphans_external(res, out, rng if rng is not None else np.random.default_rng(0))
        if self.unknown_rows:
            res = self.unknown_external(res, rng if rng is not None else np.random.default_rng(0), mode)
        U = self.user["tables"]
        for v, b in self.views.items():
            if b not in res:
                continue
            base = res[b].reset_index(drop=True)
            cols = U[v]["columns"]
            df = pd.DataFrame(index=base.index)
            for c, cs in cols.items():
                bc = cs.get("base_column", c)
                if cs["type"] != "lookup" and bc in base.columns:
                    df[c] = base[bc].to_numpy(dtype=object) if base[bc].dtype == object else base[bc].to_numpy()
            left = {c: cs["lookup"] for c, cs in cols.items() if cs["type"] == "lookup"}
            while left:
                ready = [c for c, lk in left.items() if not (lookup_deps(lk) & set(left))] or list(left)[:1]
                for c in ready:
                    df[c] = lookup_column(self.user, v, c, df, res)
                    left.pop(c)
            for r in self.user["rules"]:
                if r["table"] == v and r["type"] == "derive":
                    df[split_assignment(r["expr"])[0]] = derive(self.user, v, df, r, res)
            res[v] = df[[c for c in cols if c in df.columns]]
        order = [t for t in self.user["tables"] if t in res]
        return {t: res[t] for t in order + [t for t in res if t not in order]}

    def scale(self, sc):
        """The size factor of every table: its own when set, else the factor of the
        first parent it links to that has one (orders follow their customers, lines
        follow their orders), else the default.  Order headers follow their anchor."""
        sc = {"default": sc.get("default", 1.0), "tables": dict(sc.get("tables", {}) or {})}
        sc = inherit_scale(self.spec, sc, skip={h["table"] for h in self.headers.values()})
        for o in self.orphans.values():
            if o["table"] not in sc["tables"]:
                sc["tables"][o["table"]] = sc["tables"].get(o["anchor"], sc["default"])
        for h in self.headers.values():
            if h["table"] not in sc["tables"]:
                sc["tables"][h["table"]] = sc["tables"].get(h["scale_from"], sc["default"]) \
                    if h["scale_from"] else sc["default"]
        return sc
