# SPDX-License-Identifier: Apache-2.0
"""Check rules on one row of each group (Prop. 1911).

A check rule may hold on one row per group only: the first transaction of an account is a cash
deposit, a patient's first encounter is a registration, the last status of a claim is CLOSED,
every account has an owner among its dispositions.  Such a rule carries ``scope: first`` (or
``last``), ``by`` (one column or a list: the group, usually the link to the parent) and ``order``
(a date or number column); or ``scope: any`` and ``by`` (``order`` optional).

* ``first`` / ``last``: the row in scope is, per group, the row with the smallest (largest) value
  of ``order``.
* ``any``: the rule holds when at least one row of the group satisfies the expression.  The row in
  scope is the group's first satisfying row (in ``order`` when given), or its first row when none
  satisfies, so the rule fails on exactly one row of each group without a satisfying row.

Ties are broken by the primary key when it is numeric and by row order otherwise.  Rows whose group
key (or, for ``first``/``last``, order value) is null are in no scope.  On every other row the rule
says nothing, so it holds there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCOPES = ("first", "last", "any")


def is_scoped(rule: dict) -> bool:
    """A check rule restricted to one row of each group."""
    return rule.get("type") == "check" and rule.get("scope") in SCOPES


def scope_columns(rule: dict) -> list[str]:
    """The columns a scoped rule's scope reads: its group columns and its order column."""
    by = rule.get("by")
    by = [by] if isinstance(by, str) else list(by or [])
    return [*by, rule["order"]] if rule.get("order") else by


def _order_values(s: pd.Series) -> np.ndarray:
    from .expr import _days, to_array
    v = to_array(s)
    if v.dtype == object:
        v = _days(v)
    return np.asarray(v, dtype=float)


def scope_mask(df: pd.DataFrame, rule: dict, pk: str | None = None, resolve=None) -> np.ndarray:
    """True on the rows the scoped rule speaks of: per group (``by``), the first or last row in
    ``order`` (``any``: the first row that satisfies the expression, else the first row), ties
    broken by a numeric primary key ``pk``, else by row position.  resolve: the resolver of the
    expression's parent paths (``any`` only)."""
    from .prepare import _keystr
    n = len(df)
    out = np.zeros(n, bool)
    if not n:
        return out
    by = rule["by"] if isinstance(rule["by"], list) else [rule["by"]]
    parts = [_keystr(df[b]).to_numpy(dtype=object) for b in by]
    null = np.zeros(n, bool)
    for p in parts:
        null |= pd.isna(p)
    if len(parts) == 1:
        codes, _ = pd.factorize(parts[0], use_na_sentinel=True)
    else:
        codes, _ = pd.factorize(pd.Series(list(zip(*parts))), use_na_sentinel=True)
    if rule.get("order"):
        o = _order_values(df[rule["order"]])
        if rule["scope"] != "any":
            null |= np.isnan(o)
        o = np.where(np.isnan(o), np.inf, o)
    else:
        o = np.zeros(n)
    tie = np.arange(n, dtype=float)
    if pk is not None and pk in df.columns:
        num = pd.to_numeric(df[pk], errors="coerce").to_numpy(dtype=float)
        if not np.isnan(num).any():
            tie = num
    sign = -1.0 if rule["scope"] == "last" else 1.0
    ok = np.flatnonzero(~null)
    if not len(ok):
        return out
    # per group: smallest order (first) or largest (last); ties: smallest key / earliest row (first)
    # or largest (last), so first and last of a one-row group are the same row.  any: the rows that
    # satisfy the expression come first in their group
    keys = [sign * tie[ok], sign * o[ok]]
    if rule["scope"] == "any":
        from .expr import check_mask
        keys.append((~check_mask(df, rule["expr"], resolve)).astype(np.int8)[ok])
    idx = ok[np.lexsort((*keys, codes[ok]))]
    head = np.r_[True, codes[idx][1:] != codes[idx][:-1]]
    out[idx[head]] = True
    return out


def rule_ok(df: pd.DataFrame, rule: dict, resolve=None, pk: str | None = None) -> np.ndarray:
    """check_mask of a rule over whole tables: a scoped rule holds on every row outside its scope."""
    from .expr import check_mask
    ok = check_mask(df, rule["expr"], resolve)
    if is_scoped(rule):
        ok = ok | ~scope_mask(df, rule, pk, resolve)
    return ok


def describe(rule: dict) -> str:
    """The rule's name in reports: its expression, with the scope when it has one."""
    if not is_scoped(rule):
        return str(rule["expr"])
    by = rule["by"] if isinstance(rule["by"], str) else ", ".join(rule["by"])
    if rule["scope"] == "any":
        return f"some row by {by}: {rule['expr']}"
    return f"{rule['scope']} row by {by} in order of {rule['order']}: {rule['expr']}"
