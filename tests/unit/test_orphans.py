# SPDX-License-Identifier: Apache-2.0
"""Fact rows whose foreign key names a row missing from its parent (fact.orphans).

Class: dumps and extracts where parent rows were deleted or filtered out but their child rows
remain (votes on deleted posts, order lines of purged products, events of removed users).  drop
(default) leaves them out; keep models their attributes and key pattern as a table of their own
and returns them with new keys that name no parent row.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs


def _db(tmp_path, orphan_share=0.15, seed=4):
    rng = np.random.default_rng(seed)
    n_posts = 400
    posts = pd.DataFrame({"post_id": np.arange(1, n_posts + 1), "score": rng.poisson(5, n_posts),
                          "kind": rng.choice(["q", "a"], n_posts)})
    rows = []
    for p in range(1, n_posts + 1):
        for _ in range(rng.poisson(6)):
            rows.append((p, str(rng.choice(["up", "down"], p=[0.8, 0.2]))))
    n_orph = int(orphan_share * len(rows) / (1 - orphan_share))
    dead = rng.choice(np.arange(n_posts + 1, n_posts + 120), size=n_orph)    # deleted posts
    for p in dead:
        rows.append((int(p), str(rng.choice(["deletion", "down"], p=[0.7, 0.3]))))
    votes = pd.DataFrame(rows, columns=["post_id", "vote_type"])
    votes.insert(0, "vote_id", np.arange(1, len(votes) + 1))
    users = pd.DataFrame({"user_id": np.arange(1, 51), "rep": rng.integers(1, 1000, 50)})
    votes["user_id"] = np.where(rng.random(len(votes)) < 0.3, rng.integers(1, 51, len(votes)), np.nan)
    db = tmp_path / "votes.db"
    with sqlite3.connect(db) as con:
        posts.to_sql("posts", con, index=False)
        users.to_sql("users", con, index=False)
        votes.to_sql("votes", con, index=False)
    return db, votes, posts


def _spec(db, orphans=None):
    fact = {"anchor": "posts", "partner": "users", **({"orphans": orphans} if orphans else {})}
    return {"version": 1, "name": "v", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {
                "posts": {"role": "entity", "primary_key": "post_id",
                          "columns": {"post_id": {"type": "id"}, "score": {"type": "integer"},
                                      "kind": {"type": "categorical"}}},
                "users": {"role": "entity", "primary_key": "user_id",
                          "columns": {"user_id": {"type": "id"}, "rep": {"type": "integer"}}},
                "votes": {"role": "fact", "primary_key": "vote_id",
                          "columns": {"vote_id": {"type": "id"}, "post_id": {"type": "id"},
                                      "user_id": {"type": "id"}, "vote_type": {"type": "categorical"}},
                          "fact": fact}},
            "relationships": [
                {"child": "votes", "child_key": "post_id", "parent": "posts", "parent_key": "post_id"},
                {"child": "votes", "child_key": "user_id", "parent": "users", "parent_key": "user_id"}]}


def _dangling(out):
    return ~out["votes"]["post_id"].isin(out["posts"]["post_id"])


@pytest.mark.parametrize("seed", [1, 2])
def test_keep_returns_the_orphan_rows_with_their_own_attributes(tmp_path, seed):
    db, votes, posts = _db(tmp_path)
    real_dead = ~votes["post_id"].isin(posts["post_id"])
    out = rs.run(_spec(db, "keep"), write=False, privacy=False, seed=seed).data
    v = out["votes"]
    dead = _dangling(out)
    assert "votes__orphans" not in out
    # the share of rows on missing parents and the row count follow the source
    assert abs(dead.mean() - real_dead.mean()) < 0.04
    assert abs(len(v) / len(votes) - 1) < 0.12
    # their attributes are their own: deletion votes sit on missing posts only
    assert (v.loc[dead, "vote_type"] == "deletion").mean() > 0.5
    assert (v.loc[~dead, "vote_type"] == "deletion").mean() < 0.02
    # new keys name no synthetic parent, several rows per missing key as in the source
    per_key = v.loc[dead].groupby("post_id").size()
    assert per_key.mean() > 1.5 and len(per_key) > 20
    assert v["vote_id"].is_unique
    # the other key keeps its null pattern and its values are rows of its parent
    assert v.loc[dead, "user_id"].dropna().isin(out["users"]["user_id"]).all()
    assert 0.15 < v.loc[dead, "user_id"].notna().mean() < 0.45


def test_drop_is_the_default_and_leaves_them_out(tmp_path):
    db, votes, posts = _db(tmp_path)
    out = rs.run(_spec(db), write=False, privacy=False, seed=1).data
    assert not _dangling(out).any()
    assert (out["votes"]["vote_type"] == "deletion").mean() < 0.02


def test_keep_without_orphans_adds_nothing(tmp_path):
    db, votes, posts = _db(tmp_path, orphan_share=0.0)
    base = rs.run(_spec(db), write=False, privacy=False, seed=1).data["votes"]
    kept = rs.run(_spec(db, "keep"), write=False, privacy=False, seed=1).data["votes"]
    assert not _dangling({"votes": kept, "posts": rs.run(_spec(db, "keep"), write=False, privacy=False,
                                                         seed=1).data["posts"]}).any()
    assert len(kept) == len(base)


def test_a_handful_of_orphans_is_dropped_and_integrity_follows_the_source(tmp_path):
    db, votes, posts = _db(tmp_path, orphan_share=0.004)
    assert 0 < (~votes["post_id"].isin(posts["post_id"])).sum() < 30
    m = rs.fit(_spec(db, "keep"), seed=1)
    assert "votes.orphans" not in m.log["decisions"].get("votes", {}) or \
        "fewer than" in m.log["decisions"]["votes"]["orphans"]
    out = rs.run(_spec(db, "keep"), write=False, privacy=False, seed=1).data
    assert not _dangling(out).any()


def test_integrity_check_accepts_the_source_share_of_dangling_keys(tmp_path):
    db, votes, posts = _db(tmp_path)
    res = rs.run(_spec(db, "keep"), write=False, privacy=False, seed=1)
    card = rs.evaluate(_spec(db, "keep"), res.data, privacy=False)
    checks = card.scorecard.get("checks") or card.scorecard.get("items") or []
    items = [c for c in checks if "fk_integrity" in str(c) and "post_id" in str(c)]
    assert items, list(card.scorecard)
    assert not [c for c in card.failed if "fk_integrity" in str(c)]
