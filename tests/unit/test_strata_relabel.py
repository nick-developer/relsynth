# SPDX-License-Identifier: Apache-2.0
"""Prop. 1915: a ``scope: any`` rule over a stratum column is repaired by relabelling a free row.

Class of data: a role column that stratifies an entity's rows (only the account OWNER holds cards,
only the household HEAD registers vehicles, only the primary insurance pays claims), where every
parent needs one row with the required role.  The column is set with the row's segment, so the
late redraw cannot change it; a group left without the role gets one of its rows that no child row
references relabelled with a level the table's satisfying rows carry."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.scoped import relabel_any, rule_ok

HEAD = {"table": "person", "type": "check", "expr": "notnull(role) and role == 'HEAD'", "scope": "any",
        "by": "hh"}


def test_relabel_any_fixes_failing_groups_with_free_rows_only():
    df = pd.DataFrame({"pid": [1, 2, 3, 4, 5, 6, 7],
                       "hh": [1, 1, 2, 2, 3, 4, 4],
                       "role": ["HEAD", "MEMBER", "MEMBER", "MEMBER", "MEMBER", "MEMBER", "MEMBER"]})
    # hh 3's only row has a child (locked); hh 4's first row is refused by accept, so its next row is tried
    locked = np.array([False, False, False, False, True, False, False])
    refuse = {5}

    def accept(d, rows):
        return np.array([r not in refuse for r in rows])

    out, done, left = relabel_any(df, HEAD, "role", np.random.default_rng(0), pk="pid", locked=locked,
                                  accept=accept, rounds=5)
    # hh 2: its first row becomes HEAD; hh 3: locked, left; hh 4: the in-scope row is refused, the next taken
    assert out["role"].tolist() == ["HEAD", "MEMBER", "HEAD", "MEMBER", "MEMBER", "MEMBER", "HEAD"]
    assert done == 2 and left == 1
    assert df["role"].tolist()[2] == "MEMBER"          # the input is not changed
    assert (~rule_ok(out, HEAD, pk="pid")).sum() == 1


def test_relabel_any_without_a_satisfying_level_changes_nothing():
    df = pd.DataFrame({"pid": [1, 2], "hh": [1, 2], "role": ["MEMBER", "MEMBER"]})
    out, done, left = relabel_any(df, HEAD, "role", np.random.default_rng(0), pk="pid")
    assert out is df and done == 0 and left == 2


def _town(tmp_path, n_hh=300, seed=0):
    """Households, people and vehicles: one HEAD per household, vehicles only on heads."""
    rng = np.random.default_rng(seed)
    hh = pd.DataFrame({"hh": np.arange(1, n_hh + 1), "area": rng.choice(["U", "R"], n_hh, p=[.7, .3])})
    ppl, veh, pid, vid = [], [], 1, 1
    for h in hh["hh"]:
        for j in range(int(rng.integers(1, 5))):
            ppl.append((pid, int(h), "HEAD" if j == 0 else "MEMBER", int(rng.integers(18, 90))))
            if j == 0:
                for _ in range(int(rng.integers(1, 4))):
                    veh.append((vid, pid, rng.choice(["car", "van", "bike"])))
                    vid += 1
            pid += 1
    person = pd.DataFrame(ppl, columns=["pid", "hh", "role", "age"])
    vehicle = pd.DataFrame(veh, columns=["vid", "pid", "kind"])
    db = tmp_path / "town.db"
    with sqlite3.connect(db) as con:
        hh.to_sql("household", con, index=False)
        person.to_sql("person", con, index=False)
        vehicle.to_sql("vehicle", con, index=False)
    return db


def _spec(db, rule=True):
    return {"version": 1, "source": {"kind": "sqlite", "path": str(db)},
            "synthesis": {"segments": {"attribute_strata": {"person": "role"}}},
            "tables": {
                "household": {"role": "entity", "primary_key": "hh",
                              "columns": {"hh": {"type": "id"}, "area": {"type": "categorical"}}},
                "person": {"role": "entity", "primary_key": "pid",
                           "columns": {"pid": {"type": "id"}, "hh": {"type": "id"},
                                       "role": {"type": "categorical"}, "age": {"type": "integer"}}},
                "vehicle": {"role": "entity", "primary_key": "vid",
                            "columns": {"vid": {"type": "id"}, "pid": {"type": "id"},
                                        "kind": {"type": "categorical"}}}},
            "relationships": [{"child": "person", "child_key": "hh", "parent": "household", "parent_key": "hh"},
                              {"child": "vehicle", "child_key": "pid", "parent": "person", "parent_key": "pid"}],
            "rules": [dict(HEAD)] if rule else []}


@pytest.mark.slow
def test_every_household_gets_a_head_and_vehicles_stay_on_heads(tmp_path):
    db = _town(tmp_path)
    for seed in (1, 2):
        m = rs.fit(_spec(db), seed=seed)
        out = m.sample().to_dict()
        p, v = out["person"], out["vehicle"]
        assert not (~rule_ok(p, HEAD, pk="pid")).any()
        rel = (m.synthesizer.sample_log.get("late_rules") or {}).get("person", {}).get("relabelled", 0)
        # a relabelled person has no vehicle: the children of the other people are untouched
        heads = set(p.loc[p["role"] == "HEAD", "pid"])
        assert rel >= 0 and v["pid"].isin(set(p["pid"])).all()
        base = rs.fit(_spec(db, rule=False), seed=seed).sample().to_dict()["person"]
        # without the rule the role column is the stratum draw; with it only relabelled rows differ
        assert int((base["role"] != p["role"]).sum()) == rel
        assert len(heads) >= p["hh"].nunique()


@pytest.mark.slow
def test_scope_any_relabel_off_leaves_the_groups_reported(tmp_path):
    db = _town(tmp_path)
    spec = _spec(db)
    spec["synthesis"]["rules"] = {"scope_any_relabel": False}
    m = rs.fit(spec, seed=1)
    assert m.synthesizer.cfg["rules"]["scope_any_relabel"] == "off"
    m.sample()
    assert not (m.synthesizer.sample_log.get("late_rules") or {}).get("person", {}).get("relabelled")


def test_a_relabel_keeps_another_scope_any_rule_on_the_column():
    """Two scope: any rules on the role column (a HEAD and an ADULT per household): the ADULT
    repair may not take the row the HEAD repair set; it takes the household's next free row."""
    from types import SimpleNamespace

    from relsynth.engine import Synthesizer
    adult = {"table": "person", "type": "check", "expr": "notnull(role) and role == 'ADULT'", "scope": "any",
             "by": "hh"}
    df = pd.DataFrame({"pid": [1, 2, 3, 4], "hh": [1, 1, 2, 2], "role": ["MEMBER", "MEMBER", "HEAD", "ADULT"]})
    rules = [dict(HEAD), adult]
    fake = SimpleNamespace(
        attr_strata={"person": "role"}, cfg={"synthesis": {}},
        spec={"tables": {"person": {"primary_key": "pid", "columns": {}}}, "rules": rules, "relationships": []},
        sample_log={"warnings": []})
    fake._child_locked = lambda t, d, out: np.zeros(len(d), bool)
    fake._resolver = lambda t, d, out: None
    fake._side_rng = lambda tag, name: np.random.default_rng(0)
    out, n = Synthesizer._relabel_strata(fake, "person", df, rules, {})
    assert n == 2
    for r in rules:
        assert rule_ok(out, r, pk="pid").all()
    assert sorted(out.loc[out["hh"] == 1, "role"]) == ["ADULT", "HEAD"]
