# SPDX-License-Identifier: Apache-2.0
"""Prop. 1918: rows the unique-key sampler cannot place because the key holds the stratum column.

Class of data: a role column that stratifies an entity's rows and sits in a unique key with a parent
link (one OWNER and at most one DISPONENT per account, one primary and one secondary insurance per
patient, one HEAD per household).  The roles are drawn per row with the segments, so a dataset can
hold one OWNER more than there are accounts; no parent move then makes [account, type] unique.  Such
a row takes another level of the column (uniqueness.stratum_relabel, default on)."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs


def bank(path, n=400, seed=0):
    """Accounts with one OWNER each, a DISPONENT on about a fifth, cards on owners only."""
    rng = np.random.default_rng(seed)
    acc = pd.DataFrame({"account_id": np.arange(1, n + 1), "freq": rng.choice(["M", "W"], n, p=[0.8, 0.2])})
    rows = []
    for a in acc["account_id"]:
        rows.append((len(rows) + 1, int(a), "OWNER", int(rng.integers(18, 90))))
        if rng.random() < 0.2:
            rows.append((len(rows) + 1, int(a), "DISPONENT", int(rng.integers(18, 90))))
    disp = pd.DataFrame(rows, columns=["disp_id", "account_id", "type", "age"])
    own = disp.loc[disp["type"] == "OWNER", "disp_id"].to_numpy()
    pick = rng.choice(own, size=len(own) // 3, replace=False)
    card = pd.DataFrame({"card_id": np.arange(1, len(pick) + 1), "disp_id": pick,
                         "kind": rng.choice(["classic", "gold"], len(pick))})
    with sqlite3.connect(path) as con:
        acc.to_sql("account", con, index=False)
        disp.to_sql("disp", con, index=False)
        card.to_sql("card", con, index=False)


def spec(db, relabel="on"):
    """The bank spec: [account_id, type] unique, type the stratum column, every account an owner."""
    return {"version": 1, "source": {"kind": "sqlite", "path": str(db)},
            "synthesis": {"segments": {"attribute_strata": {"disp": "type"}},
                          "uniqueness": {"stratum_relabel": relabel}},
            "tables": {
                "account": {"role": "entity", "primary_key": "account_id",
                            "columns": {"account_id": {"type": "id"}, "freq": {"type": "categorical"}}},
                "disp": {"role": "entity", "primary_key": "disp_id", "unique": [["account_id", "type"]],
                         "columns": {"disp_id": {"type": "id"}, "account_id": {"type": "id"},
                                     "type": {"type": "categorical"}, "age": {"type": "integer"}}},
                "card": {"role": "entity", "primary_key": "card_id",
                         "columns": {"card_id": {"type": "id"}, "disp_id": {"type": "id"},
                                     "kind": {"type": "categorical"}}}},
            "relationships": [
                {"child": "disp", "child_key": "account_id", "parent": "account", "parent_key": "account_id"},
                {"child": "card", "child_key": "disp_id", "parent": "disp", "parent_key": "disp_id"}],
            "rules": [{"table": "disp", "type": "check", "expr": "notnull(type) and type == 'OWNER'",
                       "scope": "any", "by": "account_id"}]}

@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 3])
def test_unique_role_key_holds_and_only_relabelled_rows_change(tmp_path, seed):
    db = tmp_path / "bank.db"
    bank(db)
    off = rs.fit(spec(db, "off"), seed=seed)
    d_off = off.sample().to_dict()
    on = rs.fit(spec(db), seed=seed)
    d_on = on.sample().to_dict()
    dup_off = int(d_off["disp"].duplicated(["account_id", "type"]).sum())
    assert dup_off > 0                                   # these seeds draw more owners than accounts
    disp = d_on["disp"]
    assert not disp.duplicated(["account_id", "type"]).any()
    assert int((disp["type"] == "OWNER").sum()) == disp["account_id"].nunique() == 400
    rel = on.synthesizer.sample_log["uniqueness"]["disp"]["stratum_relabelled"]
    assert rel == dup_off
    # the relabel draws levels from a stream of its own: only the relabelled rows change their role,
    # and the tables drawn before it are as with the setting off (the later key moves differ, since
    # the relabelled rows now take part in them)
    assert int((disp["type"] != d_off["disp"]["type"]).sum()) == rel
    pd.testing.assert_frame_equal(d_on["account"], d_off["account"])
    # children are drawn after the relabel: cards still sit on owners only
    owners = set(disp.loc[disp["type"] == "OWNER", "disp_id"])
    assert d_on["card"]["disp_id"].isin(owners).all()


def test_setting_reads_yaml_booleans(tmp_path):
    db = tmp_path / "bank.db"
    bank(db, n=40)
    s = spec(db)
    s["synthesis"]["uniqueness"]["stratum_relabel"] = False
    m = rs.fit(s, seed=1)
    assert m.synthesizer.cfg["uniqueness"]["stratum_relabel"] == "off"


def _bare(spec):
    from relsynth.engine import Synthesizer
    s = Synthesizer.__new__(Synthesizer)
    s.spec = spec
    return s


def test_child_locked_locks_every_row_for_a_composite_child_key():
    rels = [{"parent": "disp", "child": "card", "child_key": ["acc", "type"], "parent_key": ["acc", "type"]}]
    s = _bare({"relationships": rels, "tables": {}})
    df = pd.DataFrame({"acc": [1, 2], "type": ["OWNER", "OWNER"]})
    out = {"card": pd.DataFrame({"acc": [1], "type": ["OWNER"]})}
    assert s._child_locked("disp", df, out).all()
    single = [{"parent": "disp", "child": "card", "child_key": "disp_id", "parent_key": "disp_id"}]
    s = _bare({"relationships": single, "tables": {}})
    df = pd.DataFrame({"disp_id": [1, 2, 3]})
    assert s._child_locked("disp", df, {"card": pd.DataFrame({"disp_id": [2]})}).tolist() == [False, True, False]


def test_key_hits_marks_rows_sharing_a_unique_value():
    s = _bare({"tables": {"f": {"unique": [["a", "b"]], "partial_unique": []}}})
    df = pd.DataFrame({"a": [1, 1, 2, 1], "b": ["x", "y", "x", "x"]})
    lost = np.array([True, False, False, False])
    assert s._key_hits("f", df, lost).tolist() == [True, False, False, True]


@pytest.mark.slow
def test_a_check_on_a_column_computed_later_leaves_the_rows_to_the_usual_path(tmp_path):
    """The key sampler runs before derived columns exist: a check on one cannot be judged there, so
    the relabel is not made (no error) and the rows go the way they went in 2.3."""
    db = tmp_path / "bank.db"
    bank(db)
    s = spec(db)
    s["tables"]["disp"]["columns"]["age2"] = {"type": "integer"}
    s["rules"] += [{"table": "disp", "type": "derive", "expr": "age2 = age"},
                   {"table": "disp", "type": "check", "expr": "age2 >= 0"}]
    m = rs.fit(s, seed=1)
    disp = m.sample().to_dict()["disp"]
    assert not m.synthesizer.sample_log.get("uniqueness", {}).get("disp", {}).get("stratum_relabelled")
    assert (disp["age2"] == disp["age"]).all()
