# SPDX-License-Identifier: Apache-2.0
"""Prop. 1917: an entity's link rule that reads a column derived from its attributes is enforced.

Class of data: event headers (orders, infusions, notes) linked to a stay or visit, whose times are
offsets chained from the stay and from each other (start = stay intime + offset, stored = start +
offset), with rules such as "stored no earlier than the stay began".  The rule reads the link and a
derived date, not a modelled column, so the attribute redraw skipped it and its breaks were kept."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.expr import check_mask
from relsynth.prepare import make_resolver
from relsynth.spec import load_spec

RULE = "days(stay.intime) <= days(stored)"


def _ward(tmp_path, n=250, seed=0):
    rng = np.random.default_rng(seed)
    intime = pd.Timestamp("2150-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit="D") \
        + pd.to_timedelta(rng.integers(0, 86400, n), unit="s")
    stay = pd.DataFrame({"sid": np.arange(1, n + 1), "intime": intime.astype(str), "unit": rng.choice(["A", "B"], n)})
    rows, oid = [], 1
    for s_, it in zip(stay["sid"], intime):
        for _ in range(int(rng.integers(1, 12))):
            # a few orders start minutes before the stay (charted on arrival), then are stored later
            start = it + pd.Timedelta(minutes=float(rng.normal(600, 900)))
            stored = start + pd.Timedelta(minutes=float(rng.exponential(30)))
            if stored < it:
                stored = it + pd.Timedelta(minutes=float(rng.exponential(10)))
            rows.append((oid, int(s_), str(start), str(stored), rng.choice(["iv", "oral"])))
            oid += 1
    order = pd.DataFrame(rows, columns=["oid", "stay", "start", "stored", "route"])
    db = tmp_path / "ward.db"
    with sqlite3.connect(db) as con:
        stay.to_sql("stay", con, index=False)
        order.to_sql("orders", con, index=False)
    return db


def _spec(db, mode=None):
    s = {"version": 1, "source": {"kind": "sqlite", "path": str(db)},
         "tables": {
             "stay": {"role": "entity", "primary_key": "sid",
                      "columns": {"sid": {"type": "id"}, "intime": {"type": "datetime"}, "unit": {"type": "categorical"}}},
             "orders": {"role": "entity", "primary_key": "oid",
                        "columns": {"oid": {"type": "id"}, "stay": {"type": "id"},
                                    "start": {"type": "datetime", "offset_from": "stay.intime"},
                                    "stored": {"type": "datetime", "offset_from": "start"},
                                    "route": {"type": "categorical"}}}},
         "relationships": [{"child": "orders", "child_key": "stay", "parent": "stay", "parent_key": "sid"}],
         "rules": [{"table": "orders", "type": "check", "expr": RULE}]}
    if mode is not None:
        s["synthesis"] = {"rules": {"derived_link_rules": mode}}
    return s


def _rate(db, out, mode=None):
    spec = load_spec(_spec(db, mode))
    df = out["orders"]
    return float(1 - check_mask(df, RULE, make_resolver(spec, "orders", df, out)).mean())


@pytest.mark.slow
def test_link_rule_on_a_derived_date_holds_and_off_restores_the_old_draw(tmp_path):
    db = _ward(tmp_path)
    for seed in (1, 2):
        on = rs.fit(_spec(db), seed=seed)
        o_on = on.sample().to_dict()
        off = rs.fit(_spec(db, "off"), seed=seed).sample().to_dict()
        r_on, r_off = _rate(db, o_on), _rate(db, off, "off")
        # enforced: only rows the rejection rounds could not place are left, and they are reported
        left = on.synthesizer.sample_log["rule_violations"]["orders"][RULE]
        assert r_on == pytest.approx(left / len(o_on["orders"]))
        assert r_on < 0.01 < r_off               # the rule was not enforced before (15% of rows broke it)
        # the stays are the same draws; only order attributes may differ
        assert o_on["stay"].equals(off["stay"])
        assert len(o_on["orders"]) == len(off["orders"])
