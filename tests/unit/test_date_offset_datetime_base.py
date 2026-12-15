# SPDX-License-Identifier: Apache-2.0
"""A date offset from a datetime base (Prop. 2000): the class of fact tables whose date column is
the calendar day of a parent event that carries a time of day (an allergy recorded on its
encounter's day, an order line dated on its header's timestamp, a claim on its visit's day).  The
whole-day gap is measured from the base's calendar day, so a base late in the day (18:00) no longer
rounds the gap to -1 and moves the date to the day before."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.transform import offset_base_expr, offset_days


def _db(tmp_path, n=240, seed=5, target_fmt="%Y-%m-%d"):
    rng = np.random.default_rng(seed)
    day0 = pd.Timestamp("2015-01-01")
    enc, rows = [], []
    for i in range(1, n + 1):
        # half of the encounters start after noon: the case that moved a day before the fix
        t = day0 + pd.Timedelta(days=int(rng.integers(0, 2000))) + pd.Timedelta(
            hours=float(rng.choice([6.0, 18.5])), minutes=int(rng.integers(0, 60)))
        enc.append((i, t.strftime("%Y-%m-%d %H:%M:%S"), rng.choice(["ambulatory", "inpatient"])))
        for k in range(int(rng.integers(0, 3))):
            gap = 0 if rng.random() < 0.8 else int(rng.integers(1, 30))
            rows.append((len(rows) + 1, i, (t.normalize() + pd.Timedelta(days=gap) + (t - t.normalize())).strftime(target_fmt),
                         rng.choice(["peanut", "pollen", "dust"])))
    db = tmp_path / "enc.db"
    with closing(sqlite3.connect(db)) as con, con:
        pd.DataFrame(enc, columns=["eid", "start", "kind"]).to_sql("encounters", con, index=False)
        pd.DataFrame(rows, columns=["aid", "eid", "start", "what"]).to_sql("allergies", con, index=False)
    return db


def _spec(db):
    return {"version": 1, "name": "enc", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {"encounters": {"role": "entity", "primary_key": "eid",
                                      "columns": {"eid": {"type": "id"}, "start": {"type": "datetime"},
                                                  "kind": {"type": "categorical"}}},
                       "allergies": {"role": "fact", "primary_key": "aid", "fact": {"anchor": "eid"},
                                     "columns": {"aid": {"type": "id"}, "eid": {"type": "id"},
                                                 "start": {"type": "date", "offset_from": "eid.start"},
                                                 "what": {"type": "categorical"}}}},
            "relationships": [{"child": "allergies", "child_key": "eid", "parent": "encounters",
                               "parent_key": "eid"}]}


def _gaps(d):
    a = d["allergies"].merge(d["encounters"][["eid", "start"]], on="eid", suffixes=("", "_enc"))
    return (pd.to_datetime(a["start"]).dt.normalize() - pd.to_datetime(a["start_enc"]).dt.normalize()).dt.days


def test_date_base_is_taken_at_its_calendar_day():
    o = {"unit": "day", "type": "integer", "base": "start", "fallback": None}
    base = pd.Series(["2020-01-02 18:00:00", "2020-01-02 06:00:00", None])
    b = offset_days(o, lambda p: base)
    assert b[:2].tolist() == [18263.0, 18263.0] and np.isnan(b[2])
    assert offset_base_expr(o) == "floor(days(start))"
    # a datetime column offset from a datetime keeps the time of day (no floor)
    assert offset_base_expr({**o, "type": "float"}) == "start"
    assert offset_days({**o, "type": "float"}, lambda p: base)[0] == pytest.approx(18263.75)


@pytest.mark.parametrize("seed", [1, 2])
def test_reproduced_dates_keep_the_source_day_for_late_bases(tmp_path, seed):
    db = _db(tmp_path)
    with closing(sqlite3.connect(db)) as con:
        real = {t: pd.read_sql(f"select * from {t}", con) for t in ("encounters", "allergies")}
    out = rs.run(_spec(db), write=False, privacy=False, seed=seed, privacy_check=False).data
    g_real, g_syn = _gaps(real), _gaps(out)
    assert (g_real >= 0).all()
    # same-day allergies keep their share; none lands on the day before its encounter
    assert (g_syn >= 0).all(), g_syn.value_counts().head()
    assert abs((g_syn == 0).mean() - (g_real == 0).mean()) < 0.1


def test_date_target_holding_a_time_counts_whole_calendar_days(tmp_path):
    """A date-typed target stored with a time of day (as some sources keep dates) is taken at its calendar
    day too: a target at 18:30 on its 18:30 encounter's day fits gap 0, not 1 (Prop. 2000)."""
    db = _db(tmp_path, target_fmt="%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(db)) as con:
        real = {t: pd.read_sql(f"select * from {t}", con) for t in ("encounters", "allergies")}
    out = rs.run(_spec(db), write=False, privacy=False, seed=1, privacy_check=False).data
    g_real, g_syn = _gaps(real), _gaps(out)
    assert (g_syn >= 0).all()
    assert abs((g_syn == 0).mean() - (g_real == 0).mean()) < 0.1, g_syn.value_counts().head()
