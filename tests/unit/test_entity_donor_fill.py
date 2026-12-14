# SPDX-License-Identifier: Apache-2.0
"""rules.donor_fill on entity tables (Prop. 1919): an entity row whose dates are offset from a
linked row's date and bounded by that row's end (an order header inside its ICU stay, a note inside
its visit) can be left breaking its rule when the parent's window is short and the rejection rounds
run out (MIMIC-IV demo seed 3 on 2.4.0-dev: one input order after the end of a 3.7-hour stay).
With donor_fill on, such a row takes the attributes of a valid row; the class is any entity with a
rule that bounds an offset date by a linked row."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

import relsynth as rs


def _db(path, n=300, seed=3):
    rng = np.random.default_rng(seed)
    st = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 500, n), unit="D") \
        + pd.to_timedelta(rng.integers(0, 86400, n), unit="s")
    dur = np.where(rng.random(n) < 0.4, rng.uniform(0.05, 0.2, n), rng.gamma(2.0, 3.0, n) + 0.5)
    en = st + pd.to_timedelta(dur * 86400, unit="s")
    visits = pd.DataFrame({"v_id": np.arange(1, n + 1), "v_start": st.strftime("%Y-%m-%d %H:%M:%S"),
                           "v_end": en.strftime("%Y-%m-%d %H:%M:%S"), "v_kind": rng.choice(["a", "b"], n)})
    rows, oid = [], 1
    for i in range(n):
        for _ in range(int(rng.integers(1, 4))):
            t = st[i] + pd.Timedelta(seconds=float(rng.uniform(0, dur[i] * 86400 * 0.95)))
            rows.append((oid, i + 1, t.strftime("%Y-%m-%d %H:%M:%S"), rng.choice(["x", "y", "z"])))
            oid += 1
    orders = pd.DataFrame(rows, columns=["o_id", "o_visit", "o_time", "o_cat"])
    with sqlite3.connect(path) as con:
        visits.to_sql("visits", con, index=False)
        orders.to_sql("orders", con, index=False)


def _spec(path, fill):
    return {"version": 1, "name": "vo", "source": {"kind": "sqlite", "path": str(path)},
            "tables": {
                "visits": {"role": "entity", "primary_key": "v_id",
                           "columns": {"v_id": {"type": "id"}, "v_start": {"type": "datetime"},
                                       "v_end": {"type": "datetime", "offset_from": "v_start"},
                                       "v_kind": {"type": "categorical"}}},
                "orders": {"role": "entity", "primary_key": "o_id",
                           "columns": {"o_id": {"type": "id"}, "o_visit": {"type": "id"},
                                       "o_time": {"type": "datetime", "offset_from": "o_visit.v_start"},
                                       "o_cat": {"type": "categorical"}}}},
            "relationships": [{"child": "orders", "child_key": "o_visit", "parent": "visits", "parent_key": "v_id"}],
            "rules": [{"table": "orders", "type": "check", "expr": "days(o_time) < days(o_visit.v_end)"}],
            # one rejection round, so short visits leave rows for the fill
            "synthesis": {"rules": {"donor_fill": fill, "max_rejection_rounds": 1}}}


def _late(data):
    o, v = data["orders"], data["visits"].set_index("v_id")
    end = pd.to_datetime(o["o_visit"].map(v["v_end"]))
    return int((pd.to_datetime(o["o_time"]) >= end).sum())


def test_entity_rows_left_by_rejection_take_a_valid_donor(tmp_path):
    db = tmp_path / "vo.db"
    _db(db)
    for seed in (1, 2):
        off = rs.run(_spec(db, "off"), write=False, privacy=False, seed=seed)
        on = rs.run(_spec(db, "on"), write=False, privacy=False, seed=seed)
        rule = "days(o_time) < days(o_visit.v_end)"
        assert on.data.sample_log["rule_violations"]["orders"][rule] == 0
        assert _late(on.data) == 0
        left = off.data.sample_log["rule_violations"]["orders"][rule]
        assert left == _late(off.data)
        if left:
            assert on.data.sample_log["donor_fill"]["orders"] >= 1
        # the fill changes only the rows it fills: same rows, same links
        assert len(on.data["orders"]) == len(off.data["orders"])
        assert on.data["orders"]["o_visit"].tolist() == off.data["orders"]["o_visit"].tolist()


def test_rows_no_random_donor_fits_take_a_screened_donor(tmp_path, monkeypatch):
    """Rows the random donor tries leave (a window that only few valid rows fit, as the shortest
    ICU stay of the MIMIC-IV demo: 0.5% of the order timings fit a 34-minute stay) are given one
    screened round: the first valid row, in random order, whose attributes keep the row's rules.
    The draws depend on the platform's floating point (a seed that leaves rows on Linux may leave
    none on macOS), so the test breaks rows itself: before the fill, three orders of short visits
    keep an offset of one day, which no short visit fits.  With the random tries switched off, the
    screened round alone must place them, with the same rows and links; without it they stay
    broken."""
    from relsynth.engine import Synthesizer
    db = tmp_path / "vo.db"
    _db(db)
    fill = Synthesizer._entity_donor_fill
    rule = "days(o_time) < days(o_visit.v_end)"
    off_col = "__offset__o_time"
    broke = []

    computed = Synthesizer._computed
    state = {"on": False}

    def breaking_computed(self, t, df, out, *a, **k):
        # until the fill starts, three orders of short visits (picked on the first call) keep an
        # offset of one day, which no short visit fits (rejection redraws them, this puts them
        # back), so they reach the fill broken; the link moves' trial recomputes (strict=False)
        # are left alone, as they would move the orders to long visits
        if (state["on"] and t == "orders" and k.get("strict", True) and off_col in df.columns
                and "visits" in out):
            v = out["visits"].set_index("v_id")
            dur = (pd.to_datetime(df["o_visit"].map(v["v_end"]))
                   - pd.to_datetime(df["o_visit"].map(v["v_start"]))).dt.total_seconds().to_numpy() / 86400
            if not state.get("ids"):
                state["ids"] = df["o_id"].to_numpy()[np.flatnonzero(dur < 0.2)[:3]].tolist()
                assert len(state["ids"]) == 3
            rows = np.flatnonzero(df["o_id"].isin(state["ids"]).to_numpy())
            df = df.copy()
            col = df[off_col].to_numpy(dtype=float, copy=True)
            col[rows] = 1.0
            df[off_col] = col
            broke.append(rows.tolist())
        return computed(self, t, df, out, *a, **k)

    def run(seed, **over):
        def wrapped(self, *a, **k):
            state["on"] = False
            state.pop("ids", None)
            return fill(self, *a, **{**k, **over})
        monkeypatch.setattr(Synthesizer, "_entity_donor_fill", wrapped)
        monkeypatch.setattr(Synthesizer, "_computed", breaking_computed)
        state.pop("ids", None)
        state["on"] = True
        return rs.run(_spec(db, "on"), write=False, privacy=False, seed=seed)

    left = run(1, tries=0, screen=None)
    assert broke and left.data.sample_log["rule_violations"]["orders"][rule] >= 3
    assert _late(left.data) >= 3
    on = run(1, tries=0)
    assert on.data.sample_log["rule_violations"]["orders"][rule] == 0
    assert _late(on.data) == 0
    assert on.data.sample_log["donor_fill_screened"]["orders"] >= 3
    assert on.data["orders"]["o_visit"].tolist() == left.data["orders"]["o_visit"].tolist()
