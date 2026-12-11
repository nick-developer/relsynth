# SPDX-License-Identifier: Apache-2.0
"""Prop. 1911: check rules on the first (or last) row of each group in an order.

Class of data: event tables whose opening (or closing) event per parent follows a business rule
that the other events do not: an account's first transaction is a cash deposit, a claim's last
status is CLOSED, a patient's first visit is a registration.  Without a scope the rule cannot be
stated (it is false on most rows); with ``scope: first|last``, ``by`` and ``order`` it is checked
and enforced on one row per group."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.scoped import describe, rule_ok, scope_mask
from relsynth.spec import SpecError, load_spec

RULE = {"table": "trans", "type": "check", "expr": "notnull(op) and op == 'DEPOSIT'",
        "scope": "first", "by": "acc", "order": "day"}


def test_scope_mask_picks_first_and_last_rows_with_ties_and_nulls():
    df = pd.DataFrame({"tid": [5, 2, 3, 4, 1, 6, 7],
                       "acc": [1, 1, 1, 2, 2, None, 3],
                       "day": ["2020-01-03", "2020-01-01", "2020-01-01", "2020-02-01", None, "2020-01-01", "2020-03-01"],
                       "op": ["W", "DEPOSIT", "W", "DEPOSIT", "W", "W", None]})
    first = scope_mask(df, RULE, pk="tid")
    # acc 1: tie on 2020-01-01 broken by the smaller key (tid 2); acc 2: the null day is in no scope;
    # the null group (row 5) is in no scope; acc 3 has one row
    assert first.tolist() == [False, True, False, True, False, False, True]
    last = scope_mask(df, {**RULE, "scope": "last"}, pk="tid")
    assert last.tolist() == [True, False, False, True, False, False, True]
    ok = rule_ok(df, RULE, pk="tid")
    # only the in-scope row of acc 3 breaks (its op is null and the rule asks for notnull)
    assert (~ok).nonzero()[0].tolist() == [6]
    assert "first row by acc in order of day" in describe(RULE)


def _bank(tmp_path, n_acc=150, seed=0):
    """Accounts and transactions: every account opens with a DEPOSIT (about 8% of all rows);
    later rows are mostly withdrawals and transfers."""
    rng = np.random.default_rng(seed)
    acc = pd.DataFrame({"acc": np.arange(1, n_acc + 1), "kind": rng.choice(["A", "B", "C"], n_acc)})
    rows = []
    tid = 1
    for a in acc["acc"]:
        k = int(rng.integers(6, 20))
        days = np.sort(rng.choice(np.arange(0, 700), size=k, replace=False))
        start = pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)))
        for j, d in enumerate(days):
            op = "DEPOSIT" if j == 0 else rng.choice(["WITHDRAW", "TRANSFER", "CARD", "DEPOSIT"], p=[.45, .3, .2, .05])
            amt = float(rng.gamma(2, 400 if op == "DEPOSIT" else 120))
            rows.append((tid, int(a), str((start + pd.Timedelta(days=int(d))).date()), op, round(amt, 2)))
            tid += 1
    trans = pd.DataFrame(rows, columns=["tid", "acc", "day", "op", "amount"])
    db = tmp_path / "bank.db"
    with sqlite3.connect(db) as con:
        acc.to_sql("account", con, index=False)
        trans.to_sql("trans", con, index=False)
    return db


def _spec(db, scoped=True):
    s = {"version": 1, "source": {"kind": "sqlite", "path": str(db)},
         "tables": {
             "account": {"role": "entity", "primary_key": "acc",
                         "columns": {"acc": {"type": "id"}, "kind": {"type": "categorical"}}},
             "trans": {"role": "fact", "primary_key": "tid", "fact": {"anchor": "account", "time_column": "day"},
                       "columns": {"tid": {"type": "id"}, "acc": {"type": "id"}, "day": {"type": "date"},
                                   "op": {"type": "categorical"}, "amount": {"type": "float"}}}},
         "relationships": [{"child": "trans", "child_key": "acc", "parent": "account", "parent_key": "acc"}],
         "rules": [dict(RULE)] if scoped else []}
    return s


def _first_share(trans):
    t = trans.assign(_d=pd.to_datetime(trans["day"])).sort_values(["acc", "_d", "tid"]).groupby("acc").head(1)
    return float((t["op"] == "DEPOSIT").mean())


@pytest.mark.slow
def test_first_row_rule_holds_on_every_group_and_redraws_only_breaking_rows(tmp_path):
    db = _bank(tmp_path)
    for seed in (1, 2, 3):
        free = rs.run(_spec(db, scoped=False), write=False, privacy=False, seed=seed, privacy_check=False).data
        res = rs.run(_spec(db), write=False, privacy=False, seed=seed, privacy_check=False)
        trans = res.data["trans"]
        assert _first_share(trans) == 1.0 > _first_share(free["trans"])
        # the rule is enforced after every table is drawn: the draw is the unscoped one, and only the
        # in-scope rows that broke the rule were redrawn (their key, group and day kept)
        assert len(trans) == len(free["trans"])
        for c in ("tid", "acc", "day"):
            assert (trans[c].astype(str).to_numpy() == free["trans"][c].astype(str).to_numpy()).all()
        changed = (trans[["op", "amount"]].astype(str).to_numpy() != free["trans"][["op", "amount"]]
                   .astype(str).to_numpy()).any(axis=1)
        scope = scope_mask(free["trans"], RULE, pk="tid")
        broke = scope & ~rule_ok(free["trans"], RULE, pk="tid")
        assert not (changed & ~broke).any() and changed[broke].all()
        for t in ("account",):
            pd.testing.assert_frame_equal(res.data[t], free[t])


def test_rule_log_and_report_name_the_scope(tmp_path):
    db = _bank(tmp_path, n_acc=60)
    m = rs.fit(_spec(db), seed=1)
    out = m.sample().to_dict()
    log = m.synthesizer.sample_log["late_rules"]["trans"]
    assert log["still_violating"] == 0 and log["redrawn"] > 0
    assert _first_share(out["trans"]) == 1.0


def test_scoped_rule_is_validated(tmp_path):
    db = _bank(tmp_path, n_acc=5)
    for bad, msg in (({"scope": "middle"}, "scope must be one of"),
                     ({"by": None}, "needs by"),
                     ({"order": None}, "needs order"),
                     ({"by": "nope"}, "nope is not a column"),
                     ({"order": "op"}, "must be a date, datetime or number"),
                     ({"type": "derive", "expr": "amount = 1"}, "check rules only")):
        s = _spec(db)
        s["rules"][0] = {**s["rules"][0], **bad}
        with pytest.raises(SpecError, match=msg):
            load_spec(s)


def test_any_scope_fails_once_per_group_without_a_satisfying_row():
    rule = {"table": "disp", "type": "check", "expr": "notnull(type) and type == 'OWNER'", "scope": "any", "by": "acc"}
    df = pd.DataFrame({"did": [1, 2, 3, 4, 5, 6, 7],
                       "acc": [1, 1, 2, 2, 3, None, 4],
                       "type": ["DISP", "OWNER", "DISP", "DISP", "OWNER", "DISP", None]})
    m = scope_mask(df, rule, pk="did")
    # acc 1: its OWNER row; acc 2: no owner, its first row; acc 3: its owner; null group: none; acc 4: its row
    assert m.tolist() == [False, True, True, False, True, False, True]
    ok = rule_ok(df, rule, pk="did")
    assert (~ok).nonzero()[0].tolist() == [2, 6]
    assert describe(rule) == "some row by acc: notnull(type) and type == 'OWNER'"
    load_spec({"version": 1, "source": {"kind": "csv", "path": "."},
               "tables": {"disp": {"role": "entity", "primary_key": "did",
                                   "columns": {"did": {"type": "id"}, "acc": {"type": "id"},
                                               "type": {"type": "categorical"}}}},
               "relationships": [], "rules": [rule]})


def test_scoped_rule_survives_the_ir_round_trip(tmp_path):
    from relsynth.ir import v1
    s = _spec(_bank(tmp_path, n_acc=5))
    back, losses = v1.lower(v1.lift(s))
    assert [r for r in back["rules"] if r.get("scope")] == [RULE] and not losses


def test_dp_seed_keeps_rows_that_break_a_scoped_rule():
    """Dropping the first row of a group only makes the next row the first: the DP seed keeps
    the rows and leaves the scoped rule to stage 2 (an unscoped rule still drops its rows)."""
    from types import SimpleNamespace

    from relsynth.dp.relational import _enforce_checks
    trans = pd.DataFrame({"tid": [1, 2, 3, 4], "acc": [1, 1, 2, 2],
                          "day": ["2020-01-01", "2020-01-02", "2020-01-01", "2020-01-05"],
                          "op": ["W", "DEPOSIT", "DEPOSIT", "W"], "amount": [1.0, 2.0, -3.0, 4.0]})
    spec = {"tables": {"trans": {"primary_key": "tid", "columns": {}}},
            "rules": [dict(RULE), {"table": "trans", "type": "check", "expr": "amount >= 0"}]}
    plan = SimpleNamespace(order=["trans"], tables={"trans": SimpleNamespace(parent_rel=None)})
    res = {"trans": trans.copy()}
    _enforce_checks(spec, plan, res)
    # acc 1's first row breaks the scoped rule and stays; tid 3 breaks amount >= 0 and goes
    assert res["trans"]["tid"].tolist() == [1, 2, 4]


def test_dp_seed_with_a_composite_primary_key_breaks_ties_by_row():
    """A composite primary key (a list) is no tie-break column: the scoped rule is judged with row
    position as tie-break instead of raising (CodeRabbit, PR 94)."""
    from types import SimpleNamespace

    from relsynth.dp.relational import _enforce_checks
    lines = pd.DataFrame({"order_no": [1, 1, 2, 2], "line_no": [1, 2, 1, 2],
                          "day": ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-02"],
                          "op": ["W", "DEPOSIT", "DEPOSIT", "W"]})
    rule = {"table": "lines", "type": "check", "expr": "op == 'DEPOSIT'", "scope": "first",
            "by": "order_no", "order": "day"}
    spec = {"tables": {"lines": {"primary_key": ["order_no", "line_no"], "columns": {}}}, "rules": [rule]}
    plan = SimpleNamespace(order=["lines"], tables={"lines": SimpleNamespace(parent_rel=None)})
    res = {"lines": lines.copy()}
    _enforce_checks(spec, plan, res)
    assert len(res["lines"]) == 4
    # order 1's tie on day goes to the first row (W): it breaks; order 2's first row holds
    assert (~rule_ok(lines, rule, pk=["order_no", "line_no"])).tolist() == [True, False, False, False]


def test_scope_mask_keeps_integer_order_exact_above_2_53():
    big = 2 ** 53
    df = pd.DataFrame({"g": [1, 1], "o": np.array([big + 1, big], dtype=np.int64), "k": [1, 2]})
    rule = {"table": "t", "type": "check", "expr": "k == 2", "scope": "first", "by": "g", "order": "o"}
    # the smaller order (2**53) is row 2, although one float holds both values
    assert scope_mask(df, rule, "k").tolist() == [False, True]


def test_ir_check_rejects_an_incomplete_scope_without_lowering(tmp_path):
    from relsynth.ir import v1
    from relsynth.ir.validate import check
    est = v1.lift(_spec(_bank(tmp_path, n_acc=5)))
    ru = next(r for r in est.rules if r.scope)
    ru.order = None
    errs, _ = check(est, relational=False)
    assert any("needs order" in e for e in errs)
    ru.order, ru.scope = "day", "any"
    assert not [e for e in check(est, relational=False)[0] if "scope" in e or "order" in e]


def test_order_through_a_header_lookup_has_the_header_column_type():
    from relsynth.spec import _order_type
    spec = {"tables": {"hdr": {"primary_key": "h", "columns": {"h": {"type": "id"}, "day": {"type": "date"}}},
                       "line": {"primary_key": "l", "columns": {"l": {"type": "id"}, "h": {"type": "id"},
                                                               "day": {"type": "lookup", "lookup": "h.day"}}}},
            "relationships": [{"child": "line", "child_key": "h", "parent": "hdr", "parent_key": "h",
                               "kind": "many_to_one"}]}
    assert _order_type(spec, "line", "day") == "date"
    spec["tables"]["hdr"]["columns"]["day"]["type"] = "categorical"
    assert _order_type(spec, "line", "day") == "categorical"


def test_scoped_source_rate_is_unavailable_on_a_sampled_table():
    from relsynth.evaluate import rule_metrics
    from relsynth.prepare import prepare_source
    trans = pd.DataFrame({"tid": [1, 2], "acc": [1, 1], "day": ["2020-01-02", "2020-01-03"], "op": ["W", "W"],
                          "amount": [1.0, 2.0]})
    spec = {"tables": {"trans": {"primary_key": "tid", "columns": {c: {"type": "float"} for c in trans}}},
            "relationships": [], "rules": [dict(RULE), {"table": "trans", "type": "check", "expr": "amount >= 0"}]}
    rep = prepare_source(spec, {"trans": trans.copy()}, partial={"trans"})[1]
    assert rep["unavailable"] == [f"trans: {describe(RULE)}"]
    assert "trans: amount >= 0" in rep["check_violations"]
    m = rule_metrics(spec, {"trans": trans}, {"trans": trans}, sampled={"trans"})
    d = m[f"trans: {describe(RULE)}"]
    assert np.isnan(d["violation_rate_real"]) and d["violation_rate_syn"] == 1.0
    assert m["trans: amount >= 0"]["violation_rate_real"] == 0.0


def test_late_report_still_enforces_a_scoped_rule_without_aggregates(tmp_path):
    db = _bank(tmp_path, n_acc=60)
    s = _spec(db)
    s.setdefault("synthesis", {})["rules"] = {"late": "report"}
    m = rs.fit(s, seed=1)
    out = m.sample().to_dict()
    assert m.synthesizer.cfg["rules"]["late"] == "report"
    assert _first_share(out["trans"]) == 1.0


def test_a_modelled_order_column_is_held_in_the_redraw(tmp_path):
    """The rule orders by a modelled column (the largest amount first): the redraw keeps the
    amount, so the rows in scope stay the same, and redraws the rest of the row."""
    db = _bank(tmp_path, n_acc=60)
    rule = {"table": "trans", "type": "check", "expr": "op == 'DEPOSIT'", "scope": "last", "by": "acc",
            "order": "amount"}
    s = _spec(db)
    s["rules"] = [rule]
    free = _spec(db, scoped=False)
    m = rs.fit(s, seed=1)
    out = m.sample().to_dict()["trans"]
    base = rs.fit(free, seed=1).sample().to_dict()["trans"]
    log = m.synthesizer.sample_log["late_rules"]["trans"]
    assert "not_enforced" not in log and log["redrawn"] > 0
    assert (out["amount"].to_numpy() == base["amount"].to_numpy()).all()
    assert rule_ok(out, rule, pk="tid").all()


def test_a_scoped_redraw_keeps_a_filtered_unique_key(tmp_path):
    """One DEPOSIT per account (partial_unique where op == 'DEPOSIT') and a first-row DEPOSIT rule:
    a redraw that makes a first row a DEPOSIT where the account holds one already is refused."""
    db = _bank(tmp_path, n_acc=60)
    s = _spec(db)
    s["tables"]["trans"]["partial_unique"] = [{"columns": ["acc", "op"], "where": "op == 'DEPOSIT'"}]
    m = rs.fit(s, seed=1)
    out = m.sample().to_dict()["trans"]
    dep = out[out["op"] == "DEPOSIT"]
    assert not dep.duplicated(["acc"]).any()
