# SPDX-License-Identifier: Apache-2.0
"""Rows the rejection rounds leave breaking a rule get a valid categorical level (Prop. 1890).

Class: a status or flag column set by a threshold on another column (a return flag once the receipt
date passes a cut-off, as in TPC-H clause 4.2.3; a life stage from an age; a ticket state from its
close date). The copula reaches the threshold only through its segments, so per-row rejection has a
heavy tail of rows whose conditional gives the valid region little mass, and with a finite
rules.max_rejection_rounds a few of them stay invalid. Tested on order lines (a flag from offset dates)
and insurance claims (a review track from an amount threshold).
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs

IDC = {"type": "id"}
CUT = "2021-06-30"


def _write(db, frames):
    with sqlite3.connect(db) as con:
        for name, df in frames.items():
            df.to_sql(name, con, index=False)


def _claims(tmp_path, n_pol=500, seed=8):
    """Policies and their claims (a fact): a claim above 5,000 goes to manual review, others to the
    fast or standard track (a status from an amount threshold)."""
    rng = np.random.default_rng(seed)
    pol = pd.DataFrame({"policy_id": np.arange(1, n_pol + 1), "product": rng.choice(["home", "car", "travel"], n_pol),
                        "premium": np.round(rng.gamma(3, 200, n_pol), 2)})
    rows = []
    for i in range(n_pol):
        for _ in range(rng.integers(1, 5)):
            amt = float(np.round(rng.lognormal(7.5, 1.0), 2))
            track = "manual" if amt > 5000 else str(rng.choice(["fast", "standard"], p=[0.6, 0.4]))
            rows.append((i + 1, amt, track, int(rng.integers(0, 60))))
    claims = pd.DataFrame(rows, columns=["policy_id", "amount", "track", "days_open"])
    claims.insert(0, "claim_id", np.arange(1, len(claims) + 1))
    db = tmp_path / "claims.db"
    _write(db, {"policy": pol, "claim": claims})
    rule = "(amount > 5000 and track == 'manual') or (amount <= 5000 and track in ['fast', 'standard'])"
    return {"version": 1, "name": "claims", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {
                "policy": {"role": "entity", "primary_key": "policy_id",
                           "columns": {"policy_id": IDC, "product": {"type": "categorical"},
                                       "premium": {"type": "float"}}},
                "claim": {"role": "fact", "fact": {"anchor": "policy"}, "primary_key": "claim_id",
                          "columns": {"claim_id": IDC, "policy_id": IDC, "amount": {"type": "float"},
                                      "track": {"type": "categorical"}, "days_open": {"type": "integer"}}}},
            "relationships": [{"child": "claim", "child_key": "policy_id", "parent": "policy",
                               "parent_key": "policy_id"}],
            "rules": [{"table": "claim", "type": "check", "expr": rule}],
            "synthesis": {"seed": 4}}, rule


def _order_lines(tmp_path, n_orders=600, seed=6):
    """Orders and their lines (a fact): ship date = order date + gap, receipt = ship + gap; the line's
    flag is N once the receipt passes the cut-off, else R or A (TPC-H clause 4.2.3 at a small scale)."""
    rng = np.random.default_rng(seed)
    od = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n_orders), unit="D")
    orders = pd.DataFrame({"order_id": np.arange(1, n_orders + 1), "order_date": od.strftime("%Y-%m-%d"),
                           "priority": rng.choice(["1-URGENT", "2-HIGH", "3-LOW"], n_orders)})
    rows = []
    for i in range(n_orders):
        for ln in range(1, 1 + rng.integers(1, 6)):
            ship = od[i] + pd.Timedelta(days=int(rng.integers(1, 122)))
            rec = ship + pd.Timedelta(days=int(rng.integers(1, 31)))
            flag = "N" if rec > pd.Timestamp(CUT) else str(rng.choice(["R", "A"]))
            rows.append((i + 1, ln, ship.strftime("%Y-%m-%d"), rec.strftime("%Y-%m-%d"), flag,
                         int(rng.integers(1, 51))))
    lines = pd.DataFrame(rows, columns=["order_id", "line_no", "ship_date", "receipt_date", "flag", "quantity"])
    db = tmp_path / "orders.db"
    _write(db, {"orders": orders, "line": lines})
    rule = (f"(receipt_date > '{CUT}' and flag == 'N') or "
            f"(receipt_date <= '{CUT}' and flag in ['R', 'A'])")
    return {"version": 1, "name": "orders", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {
                "orders": {"role": "entity", "primary_key": "order_id",
                           "columns": {"order_id": IDC, "order_date": {"type": "date"},
                                       "priority": {"type": "categorical"}}},
                "line": {"role": "fact", "fact": {"anchor": "orders"}, "unique": [["order_id", "line_no"]],
                         "columns": {"order_id": IDC, "line_no": {"type": "integer"},
                                     "ship_date": {"type": "date", "offset_from": "order_id.order_date"},
                                     "receipt_date": {"type": "date", "offset_from": "ship_date"},
                                     "flag": {"type": "categorical"}, "quantity": {"type": "integer"}}}},
            "relationships": [{"child": "line", "child_key": "order_id", "parent": "orders",
                               "parent_key": "order_id"}],
            "rules": [{"table": "line", "type": "check", "expr": rule}],
            "synthesis": {"seed": 2}}, rule


def _run(spec, repair, rounds=1):
    m = rs.fit(spec, settings={"rules": {"max_rejection_rounds": rounds, "categorical_repair": repair}})
    return m, m.sample().to_dict()


def _check(make, tmp_path):
    spec, rule = make(tmp_path)
    t = list(spec["tables"])[-1]
    m_off, off = _run(spec, "off")
    n_off = m_off.synthesizer.sample_log["rule_violations"][t][rule]
    assert n_off > 0, "one rejection round must leave violations for the test to mean anything"
    m_on, on = _run(spec, "on")
    log = m_on.synthesizer.sample_log
    assert log["rule_violations"][t][rule] == 0
    assert log["categorical_repair"][t]["repaired"] == log["categorical_repair"][t]["rows"] > 0
    assert len(on[t]) == len(off[t])
    return off[t], on[t]


def test_repair_fixes_flag_from_offset_dates(tmp_path):
    off, on = _check(_order_lines, tmp_path)
    late = pd.to_datetime(on["receipt_date"]) > pd.Timestamp(CUT)
    assert (on.loc[late, "flag"] == "N").all()
    assert on.loc[~late, "flag"].isin(["R", "A"]).all()
    # the dates are the rows' own: only flags change, and both past flags stay in use
    assert (on["receipt_date"].to_numpy() == off["receipt_date"].to_numpy()).all()
    assert (on["ship_date"].to_numpy() == off["ship_date"].to_numpy()).all()
    assert set(on.loc[~late, "flag"]) == {"R", "A"}


def test_repair_fixes_track_from_amount(tmp_path):
    off, on = _check(_claims, tmp_path)
    amt = on["amount"].astype(float)
    assert (on.loc[amt > 5000, "track"] == "manual").all()
    assert on.loc[amt <= 5000, "track"].isin(["fast", "standard"]).all()
    assert np.allclose(amt.to_numpy(), off["amount"].astype(float).to_numpy())
    changed = (on["track"].to_numpy() != off["track"].to_numpy())
    # only rows that broke the rule change
    bad_off = ((off["amount"].astype(float) > 5000) != (off["track"] == "manual")).to_numpy()
    assert not (changed & ~bad_off).any()


def test_repair_off_keeps_rows_and_counts(tmp_path):
    spec, rule = _order_lines(tmp_path)
    m, out = _run(spec, "off")
    log = m.synthesizer.sample_log
    assert "categorical_repair" not in log
    ln = out["line"]
    late = pd.to_datetime(ln["receipt_date"]) > pd.Timestamp(CUT)
    bad = (late & (ln["flag"] != "N")) | (~late & (ln["flag"] == "N"))
    assert int(bad.sum()) == log["rule_violations"]["line"][rule] > 0


def test_no_residual_no_change(tmp_path):
    """A rule every drawn row already meets: the repair never runs, so the output is unchanged."""
    spec, _ = _claims(tmp_path)
    spec["rules"] = [{"table": "claim", "type": "check", "expr": "days_open >= 0"}]
    m_off, b = _run(spec, "off")
    assert sum(m_off.synthesizer.sample_log["rule_violations"]["claim"].values()) == 0
    m_on, a = _run(spec, "on")
    assert "categorical_repair" not in m_on.synthesizer.sample_log
    for t in a:
        pd.testing.assert_frame_equal(a[t], b[t])


def test_fact_unique_key_columns_not_repaired(tmp_path):
    """A column in a fact's unique key is never repaired, so the repair cannot add duplicates of the key:
    with the only rule-read categorical column in the key, the output is the one drawn without repair."""
    spec, rule = _claims(tmp_path)
    spec["tables"]["claim"]["unique"] = [["policy_id", "track", "days_open"]]
    m, out = _run(spec, "on")
    log = m.synthesizer.sample_log
    assert log["rule_violations"]["claim"][rule] > 0
    assert "categorical_repair" not in log
    _, off = _run(spec, "off")
    for t in out:
        pd.testing.assert_frame_equal(out[t], off[t])


@pytest.mark.parametrize(("value", "expect"), [(True, "on"), (False, "off")])
def test_unquoted_yaml_on_off(value, expect):
    """YAML 1.1 reads an unquoted on / off as true / false: both mean the same choice."""
    from relsynth.spec import normalise
    spec = normalise({"version": 1, "name": "x", "source": {"kind": "csv", "path": "."}, "tables": {},
                      "relationships": [], "synthesis": {"rules": {"categorical_repair": value}}})
    assert spec["synthesis"]["rules"]["categorical_repair"] == expect
