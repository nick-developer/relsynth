# SPDX-License-Identifier: Apache-2.0
"""Dates offset from a year column (`offset_from` naming an integer column): the class of tables
whose dates fall in or after a year held by the row or its parent (de-identified records shifted to
a patient's anchor year, sales in a vehicle's model year, events of a cohort or fiscal year).  The
gap starts from 1 January of that year; read as a day number, the year 2150 was day 2150 (1975) and
the date ignored the year."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.expr import Evaluator


def _db(tmp_path, n=300, seed=3):
    rng = np.random.default_rng(seed)
    year = rng.integers(2110, 2190, n)
    start = pd.to_datetime([f"{y}-01-01" for y in year])
    died = rng.random(n) < 0.3
    dod = [(s + pd.Timedelta(days=int(rng.integers(0, 6 * 365)))).strftime("%Y-%m-%d") if d else None
           for s, d in zip(start, died)]
    pats = pd.DataFrame({"pid": np.arange(1, n + 1), "anchor_year": year, "dod": dod,
                         "sex": rng.choice(["F", "M"], n)})
    rows, vid = [], 1
    for p, s in zip(pats.pid, start):
        for _ in range(int(rng.integers(1, 5))):
            t = s + pd.Timedelta(days=float(rng.uniform(0, 4 * 365)))
            rows.append((vid, p, t.strftime("%Y-%m-%d %H:%M:%S"), float(rng.gamma(2.0, 3.0))))
            vid += 1
    visits = pd.DataFrame(rows, columns=["vid", "pid", "vtime", "cost"])
    db = tmp_path / "years.db"
    with sqlite3.connect(db) as con:
        pats.to_sql("patients", con, index=False)
        visits.to_sql("visits", con, index=False)
    return db


def _spec(db, offsets=True):
    vt = {"type": "datetime", **({"offset_from": "pid.anchor_year"} if offsets else {})}
    dod = {"type": "date", **({"offset_from": "anchor_year"} if offsets else {})}
    return {"version": 1, "name": "years", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {"patients": {"role": "entity", "primary_key": "pid",
                                    "columns": {"pid": {"type": "id"}, "anchor_year": {"type": "integer"},
                                                "dod": dod, "sex": {"type": "categorical"}}},
                       "visits": {"role": "fact", "primary_key": "vid", "fact": {"anchor": "pid"},
                                  "columns": {"vid": {"type": "id"}, "pid": {"type": "id"}, "vtime": vt,
                                              "cost": {"type": "float"}}}},
            "relationships": [{"child": "visits", "child_key": "pid", "parent": "patients", "parent_key": "pid"}]}


def _years_after(d):
    v = d["visits"].merge(d["patients"][["pid", "anchor_year"]], on="pid", how="left")
    gv = pd.to_datetime(v.vtime).dt.year - v.anchor_year
    p = d["patients"].dropna(subset=["dod"])
    gp = pd.to_datetime(p.dod).dt.year - p.anchor_year
    return gv, gp


@pytest.mark.parametrize("seed", [1, 2])
def test_dates_follow_the_year_of_the_row_and_its_parent(tmp_path, seed):
    db = _db(tmp_path)
    out = rs.run(_spec(db), write=False, privacy=False, seed=seed, privacy_check=False).data
    gv, gp = _years_after(out)
    assert gv.between(0, 4).mean() > 0.97 and gp.between(0, 6).mean() > 0.97
    assert out["visits"].vtime.notna().all()
    # without the offsets the copula keeps the year only in part
    off = rs.run(_spec(db, offsets=False), write=False, privacy=False, seed=seed, privacy_check=False).data
    gv0, _ = _years_after(off)
    assert gv0.between(0, 4).mean() < 0.85


def test_year_start():
    ev = Evaluator(pd.DataFrame({"y": [1970, 2000, 2150, None]}))
    v = ev.eval("year_start(y)")
    assert v[:3].tolist() == [0.0, 10957.0, 65744.0] and np.isnan(v[3])
    assert pd.to_datetime(ev.eval("add_days(year_start(y), 31)")[2], unit="D") == pd.Timestamp("2150-02-01")


def test_a_year_read_through_a_lookup_and_day_numbers_kept(tmp_path):
    db = _db(tmp_path)
    spec = _spec(db)
    # the visit reads the patient's year through a lookup column of its own
    spec["tables"]["visits"]["columns"]["vyear"] = {"type": "lookup", "lookup": "pid.anchor_year"}
    spec["tables"]["visits"]["columns"]["vtime"] = {"type": "datetime", "offset_from": "vyear"}
    out = rs.run(spec, write=False, privacy=False, seed=1, privacy_check=False).data
    gv, _ = _years_after(out)
    assert gv.between(0, 4).mean() > 0.97
    # an integer base that holds day numbers (days since 1970) is not a year: it stays a day number
    with sqlite3.connect(db) as con:
        con.execute("alter table patients add column day0 integer")
        con.execute("update patients set day0 = 19000 + pid")
    spec = _spec(db)
    spec["tables"]["patients"]["columns"]["day0"] = {"type": "integer"}
    spec["tables"]["patients"]["columns"]["dod"] = {"type": "date"}
    spec["tables"]["visits"]["columns"]["vtime"] = {"type": "datetime", "offset_from": "pid.day0"}
    syn = rs.fit(spec, seed=1).synthesizer
    o = next(o for o in syn.plan.col_offsets if o["column"] == "vtime")
    assert not o["year_base"] and "year_start" not in o["rule"]["expr"]
