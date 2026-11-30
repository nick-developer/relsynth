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


def test_offset_base_days_keeps_a_day_number_base_in_the_year_range(tmp_path):
    # day numbers 2000-2300 look like years; offset_base: days keeps them day numbers (1975-1976)
    db = _db(tmp_path)
    with sqlite3.connect(db) as con:
        con.execute("alter table patients add column day0 integer")
        con.execute("update patients set day0 = 2000 + pid")
    spec = _spec(db)
    spec["tables"]["patients"]["columns"]["day0"] = {"type": "integer"}
    spec["tables"]["patients"]["columns"]["dod"] = {"type": "date"}
    spec["tables"]["visits"]["columns"]["vtime"] = {"type": "datetime", "offset_from": "pid.day0",
                                                    "offset_base": "days"}
    plan = rs.fit(spec, seed=1).synthesizer.plan
    o = next(o for o in plan.col_offsets if o["column"] == "vtime")
    assert not o["year_base"] and "year_start" not in o["rule"]["expr"]
    spec["tables"]["visits"]["columns"]["vtime"]["offset_base"] = "auto"
    o = next(o for o in rs.fit(spec, seed=1).synthesizer.plan.col_offsets if o["column"] == "vtime")
    assert o["year_base"]


def test_offset_fallback_gives_a_base_to_rows_without_a_parent(tmp_path):
    # visits with no admission (null adm) start from the patient's anchor year instead of losing
    # their date
    db = _db(tmp_path)
    rng = np.random.default_rng(1)
    with sqlite3.connect(db) as con:
        v = pd.read_sql("select * from visits", con)
        adm = v[["pid"]].copy()
        adm.insert(0, "adm", np.arange(1, len(v) + 1))
        adm["atime"] = v["vtime"]
        v["adm"] = np.where(rng.random(len(v)) < 0.2, np.nan, adm["adm"])
        # a visit within a day of its admission; one without stays in its anchor years
        v["vtime"] = (pd.to_datetime(adm["atime"]) + pd.to_timedelta(rng.uniform(0, 1, len(v)), unit="D")) \
            .dt.strftime("%Y-%m-%d %H:%M:%S")
        adm.to_sql("admissions", con, index=False)
        v.to_sql("visits", con, index=False, if_exists="replace")
    spec = _spec(db)
    spec["tables"]["admissions"] = {"role": "entity", "primary_key": "adm",
                                    "columns": {"adm": {"type": "id"}, "pid": {"type": "id"},
                                                "atime": {"type": "datetime", "offset_from": "pid.anchor_year"}}}
    spec["tables"]["visits"]["columns"]["adm"] = {"type": "id", "nullable": True}
    spec["tables"]["visits"]["columns"]["vtime"] = {"type": "datetime", "offset_from": "adm.atime",
                                                    "offset_fallback": "pid.anchor_year"}
    spec["relationships"] += [
        {"child": "admissions", "child_key": "pid", "parent": "patients", "parent_key": "pid"},
        {"child": "visits", "child_key": "adm", "parent": "admissions", "parent_key": "adm"}]
    out = rs.run(spec, write=False, privacy=False, seed=1, privacy_check=False).data
    vis = out["visits"]
    assert vis["adm"].isna().mean() > 0.1
    assert vis["vtime"].notna().all()            # without the fallback the rows with no admission had none
    gv, _ = _years_after(out)
    assert gv[vis["adm"].isna().to_numpy()].between(0, 5).mean() > 0.9
    del spec["tables"]["visits"]["columns"]["vtime"]["offset_fallback"]
    out0 = rs.run(spec, write=False, privacy=False, seed=1, privacy_check=False).data
    assert out0["visits"].loc[out0["visits"]["adm"].isna(), "vtime"].isna().all()


def test_offset_fallback_and_base_are_validated():
    from relsynth.spec import SpecError, load_spec
    spec = {"version": 1, "name": "x", "source": {"kind": "csv", "path": "."},
            "tables": {"t": {"role": "entity", "primary_key": "i",
                             "columns": {"i": {"type": "id"}, "d": {"type": "date", "offset_fallback": "e"},
                                         "e": {"type": "date", "offset_base": "weeks"}}}},
            "relationships": []}
    with pytest.raises(SpecError) as e:
        load_spec(spec)
    assert "offset_fallback needs" in str(e.value) and "offset_base must be" in str(e.value)


def test_the_year_reading_is_decided_afresh_on_each_source(tmp_path):
    # a plan reused on another source (a refit, the next partition) reads its base again: a day-number
    # source does not leave a later year source read as day numbers, nor the other way round
    db = _db(tmp_path)
    spec = _spec(db)
    plan = rs.fit(spec, seed=1).synthesizer.plan
    with sqlite3.connect(db) as con:
        src = {t: pd.read_sql(f"select * from {t}", con) for t in ("patients", "visits")}  # noqa: S608
    o = next(o for o in plan.col_offsets if o["column"] == "vtime")
    assert o["year_base"]
    days = {**src, "patients": src["patients"].assign(anchor_year=19000 + src["patients"]["pid"])}
    plan.to_internal({t: d.copy() for t, d in days.items()})
    assert not o["year_base"] and "year_start" not in o["rule"]["expr"]
    plan.to_internal({t: d.copy() for t, d in src.items()})
    assert o["year_base"] and "year_start" in o["rule"]["expr"]

