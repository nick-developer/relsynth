# SPDX-License-Identifier: Apache-2.0
"""Prop. 1914 with Prop. 1911 (scope: any): every parent keeps a child when the link is inside a
unique key, and a rule on some row of each group.

Class of data: a bridge entity between two parents whose link to one of them is part of a unique key
with a role column (one OWNER and at most one DISPONENT disposition per bank account; one primary
and one secondary insurance per patient; one billing and one shipping address per customer), where
every parent has a child and one role is required.  The participation repair skipped links inside
a unique key, so a few parents were left without a child; nothing could state that every parent
holds the required role."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs

OWNER = {"table": "disp", "type": "check", "expr": "notnull(type) and type == 'OWNER'", "scope": "any",
         "by": "acc"}


def _bank(tmp_path, n_acc=300, seed=0):
    rng = np.random.default_rng(seed)
    acc = pd.DataFrame({"acc": np.arange(1, n_acc + 1), "freq": rng.choice(["M", "W", "T"], n_acc, p=[.8, .15, .05])})
    rows, cid = [], 1
    for a, f in zip(acc["acc"], acc["freq"]):
        rows.append((cid, cid, int(a), "OWNER"))
        cid += 1
        if rng.random() < (0.35 if f == "M" else 0.05):
            rows.append((cid, cid, int(a), "DISPONENT"))
            cid += 1
    disp = pd.DataFrame(rows, columns=["did", "cid", "acc", "type"])
    client = pd.DataFrame({"cid": disp["cid"], "sex": rng.choice(["F", "M"], len(disp))})
    db = tmp_path / "bank.db"
    with sqlite3.connect(db) as con:
        acc.to_sql("account", con, index=False)
        client.to_sql("client", con, index=False)
        disp.to_sql("disp", con, index=False)
    return db


def _spec(db, rule=True, unique_repair=None):
    s = {"version": 1, "source": {"kind": "sqlite", "path": str(db)},
         "tables": {
             "account": {"role": "entity", "primary_key": "acc",
                         "columns": {"acc": {"type": "id"}, "freq": {"type": "categorical"}}},
             "client": {"role": "entity", "primary_key": "cid",
                        "columns": {"cid": {"type": "id"}, "sex": {"type": "categorical"}}},
             "disp": {"role": "entity", "primary_key": "did", "unique": [["cid"], ["acc", "type"]],
                      "columns": {"did": {"type": "id"}, "cid": {"type": "id"}, "acc": {"type": "id"},
                                  "type": {"type": "categorical"}}}},
         "relationships": [{"child": "disp", "child_key": "cid", "parent": "client", "parent_key": "cid"},
                           {"child": "disp", "child_key": "acc", "parent": "account", "parent_key": "acc"}],
         "rules": [dict(OWNER)] if rule else []}
    if unique_repair is not None:
        s["synthesis"] = {"structure": {"participation_unique": unique_repair}}
    return s


def _owners(out):
    d, a = out["disp"], out["account"]
    own = d[d["type"] == "OWNER"].groupby("acc").size().reindex(a["acc"], fill_value=0)
    empty = int((~a["acc"].isin(d["acc"])).sum())
    return empty, own


@pytest.mark.slow
def test_every_account_keeps_a_disposition_and_an_owner(tmp_path):
    db = _bank(tmp_path)
    for seed in (1, 2, 3):
        res = rs.fit(_spec(db), seed=seed)
        out = res.sample().to_dict()
        empty, own = _owners(out)
        assert empty == 0
        # some disposition of every account is the owner; "exactly one" also needs the unique key
        # (acc, type), which the unique-key sampler may leave unresolved on a few rows (logged)
        assert (own >= 1).all()
        unresolved = (res.synthesizer.sample_log.get("uniqueness") or {}).get("disp", {}).get("unresolved_rows", 0)
        assert int(out["disp"].duplicated(["acc", "type"]).sum()) <= unresolved


def test_unique_repair_can_be_turned_off(tmp_path):
    db = _bank(tmp_path, n_acc=200)
    m = rs.fit(_spec(db, rule=False, unique_repair=False), seed=1)
    m.sample()
    assert "disp.acc" not in (m.synthesizer.sample_log.get("participation_moves") or {})
