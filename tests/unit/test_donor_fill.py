# SPDX-License-Identifier: Apache-2.0
"""Prop. 1916: fact rows the rejection rounds cannot place take a valid row's attributes.

Class of data: fact rows whose rules tie their attributes to a parent row (a payer period that must
start before the patient's death, an allergy recorded after birth and once per substance), where a
few rows of short-lived or busy parents end the rejection budget invalid and were removed.  With
``rules.donor_fill: on`` such a row takes the modelled attributes of a valid row of its latent
segment that keep its own rules and keys; its keys and links stay its own."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs

SUBS = ["peanut", "dust", "penicillin", "latex", "shellfish", "pollen", "mold", "egg"]


def _clinic(tmp_path, n=400, seed=0):
    rng = np.random.default_rng(seed)
    birth = pd.Timestamp("1930-01-01") + pd.to_timedelta(rng.integers(0, 30000, n), unit="D")
    life = rng.integers(2000, 30000, n)
    dead = rng.random(n) < 0.4
    death = [str((b + pd.Timedelta(days=int(v))).date()) if d else None for b, v, d in zip(birth, life, dead)]
    pat = pd.DataFrame({"pid": np.arange(1, n + 1), "birth": birth.astype(str), "death": death,
                        "sex": rng.choice(["F", "M"], n)})
    rows, aid = [], 1
    for p in pat.itertuples():
        end = pd.Timestamp(p.death) if isinstance(p.death, str) else pd.Timestamp("2022-01-01")
        span = max((end - pd.Timestamp(p.birth)).days, 1)
        for s_ in rng.choice(SUBS, int(rng.integers(0, 5)), replace=False):
            st = pd.Timestamp(p.birth) + pd.Timedelta(days=int(rng.integers(0, span)))
            rows.append((aid, int(p.pid), str(st.date()), s_, "food" if s_ in ("peanut", "shellfish", "egg") else "env"))
            aid += 1
    al = pd.DataFrame(rows, columns=["aid", "pid", "start", "sub", "cat"])
    db = tmp_path / "clinic.db"
    with sqlite3.connect(db) as con:
        pat.to_sql("patient", con, index=False)
        al.to_sql("allergy", con, index=False)
    return db


def _spec(db, fill, rounds=25):
    return {"version": 1, "source": {"kind": "sqlite", "path": str(db)},
            "synthesis": {"rules": {"donor_fill": fill, "max_rejection_rounds": rounds}},
            "tables": {
                "patient": {"role": "entity", "primary_key": "pid",
                            "columns": {"pid": {"type": "id"}, "birth": {"type": "date"},
                                        "death": {"type": "date", "offset_from": "birth"},
                                        "sex": {"type": "categorical"}}},
                "allergy": {"role": "fact", "primary_key": "aid", "fact": {"anchor": "patient"},
                            "unique": [["pid", "sub"]],
                            "columns": {"aid": {"type": "id"}, "pid": {"type": "id"},
                                        "start": {"type": "date", "offset_from": "pid.birth"},
                                        "sub": {"type": "categorical"}, "cat": {"type": "categorical"}}}},
            "relationships": [{"child": "allergy", "child_key": "pid", "parent": "patient", "parent_key": "pid"}],
            "rules": [{"table": "patient", "type": "check", "expr": "days(birth) < days(death)"},
                      {"table": "allergy", "type": "check", "expr": "days(start) < days(pid.death)"},
                      {"table": "allergy", "type": "check", "expr": "days(pid.birth) <= days(start)"}]}


def _check(out):
    a = out["allergy"].merge(out["patient"][["pid", "birth", "death"]], on="pid")
    viol = int((pd.to_datetime(a["start"]) >= pd.to_datetime(a["death"])).sum())
    viol += int((pd.to_datetime(a["start"]) < pd.to_datetime(a["birth"])).sum())
    return a, viol


@pytest.mark.slow
def test_donor_fill_keeps_the_rows_the_rejection_could_not_place(tmp_path):
    db = _clinic(tmp_path)
    for seed in (1, 2):
        # one rejection round leaves rows invalid; off removes them, on fills them from donors
        off = rs.fit(_spec(db, "off", rounds=1), seed=seed)
        o_off = off.sample().to_dict()
        on = rs.fit(_spec(db, "on", rounds=1), seed=seed)
        o_on = on.sample().to_dict()
        rec = on.synthesizer.sample_log["redrawn_rows"]["allergy"]
        removed = off.synthesizer.sample_log["rows_removed_by_rules"].get("allergy", 0)
        filled, left = rec.get("donor_filled", 0), rec["still_invalid"]
        # donor fill is best effort (Prop. 1916): a row whose short window and taken keys no
        # tried donor fits stays invalid and is removed as before, so a few may be left
        assert removed > 0 and filled + left == removed and left <= max(1, removed // 10)
        assert len(o_on["allergy"]) == len(o_off["allergy"]) + filled
        a, viol = _check(o_on)
        assert viol == 0 and not a.duplicated(["pid", "sub"]).any()
        # the patients and the valid rows are the same draws
        assert o_on["patient"].equals(o_off["patient"])
        # the filled table matches the full-rejection draw in its marginals
        full = rs.fit(_spec(db, "off"), seed=seed).sample().to_dict()["allergy"]
        assert abs(len(full) - len(o_on["allergy"])) <= 0.02 * len(full)
        tvd = 0.5 * (full["cat"].value_counts(normalize=True) - o_on["allergy"]["cat"].value_counts(normalize=True)).abs().sum()
        assert tvd < 0.03


def test_donor_fill_off_is_the_default_and_changes_nothing(tmp_path):
    db = _clinic(tmp_path, n=150)
    s = _spec(db, "off", rounds=1)
    s["synthesis"]["rules"].pop("donor_fill")
    a = rs.fit(s, seed=3).sample().to_dict()["allergy"]
    b = rs.fit(_spec(db, "off", rounds=1), seed=3).sample().to_dict()["allergy"]
    assert a.equals(b)


def test_yaml_boolean_is_read_as_on(tmp_path):
    from relsynth.spec import load_spec
    s = _spec(_clinic(tmp_path, n=20), True)
    assert load_spec(s)["synthesis"]["rules"]["donor_fill"] == "on"
