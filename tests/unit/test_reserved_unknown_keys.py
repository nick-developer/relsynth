# SPDX-License-Identifier: Apache-2.0
"""Prop. 1910: generated primary keys skip the labels an entity reserves for its unknown members.

Class of data: an entity table whose `unknown_members` (rows copied back as they are, such as a
"no member" row or a system account) carry key values inside the range the engine numbers new
rows with (1..n).  Before the fix the copied row and a generated row could share a key, which
breaks the primary key and every rule read through it."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

import relsynth as rs


def _db(tmp_path, reserved=(-1, 7), n_users=60, n_posts=400, seed=0):
    """Users with two reserved members: -1 (outside the generated range) and 7 (inside it)."""
    rng = np.random.default_rng(seed)
    ids = list(reserved) + [i for i in range(1, n_users + 30) if i not in reserved][: n_users - len(reserved)]
    users = pd.DataFrame({
        "uid": ids,
        "created": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, len(ids)), unit="D"),
        "rep": rng.integers(1, 500, len(ids)),
    })
    owner = rng.choice(users["uid"], size=n_posts)
    base = users.set_index("uid")["created"].reindex(owner).to_numpy()
    posts = pd.DataFrame({
        "pid": np.arange(1, n_posts + 1),
        "owner": owner,
        "created": pd.to_datetime(base) + pd.to_timedelta(rng.integers(0, 300, n_posts), unit="D"),
        "score": rng.integers(-3, 40, n_posts),
    })
    db = tmp_path / "forum.db"
    with sqlite3.connect(db) as con:
        users.assign(created=users["created"].astype(str)).to_sql("users", con, index=False)
        posts.assign(created=posts["created"].astype(str)).to_sql("posts", con, index=False)
    return db


def _spec(db, reserved=(-1, 7)):
    return {
        "version": 1,
        "source": {"kind": "sqlite", "path": str(db)},
        "tables": {
            "users": {"role": "entity", "primary_key": "uid", "unknown_members": list(reserved),
                      "columns": {"uid": {"type": "id"}, "created": {"type": "datetime"},
                                  "rep": {"type": "integer"}}},
            "posts": {"role": "entity", "primary_key": "pid",
                      "columns": {"pid": {"type": "id"}, "owner": {"type": "id"},
                                  "created": {"type": "datetime"}, "score": {"type": "integer"}}},
        },
        "relationships": [{"child": "posts", "child_key": "owner", "parent": "users", "parent_key": "uid"}],
        "rules": [{"table": "posts", "type": "check", "expr": "days(owner.created) <= days(created)"}],
    }


def test_generated_keys_never_repeat_a_reserved_member(tmp_path):
    db = _db(tmp_path)
    for seed in (1, 2, 3):
        out = rs.run(_spec(db), write=False, privacy=False, seed=seed, privacy_check=False).data
        users = out["users"]
        assert users["uid"].is_unique
        # both reserved members are back exactly once, and the generated keys fill the rest
        keys = pd.to_numeric(users["uid"])
        assert (keys == -1).sum() == 1 and (keys == 7).sum() == 1
        assert len(users) == 60
        # every post resolves to exactly one user, so rules read through the key are defined
        assert pd.to_numeric(out["posts"]["owner"]).dropna().isin(keys).all()


def test_reserved_keys_outside_the_range_leave_output_unchanged(tmp_path):
    """Only -1 reserved (outside 1..n): no generated label is skipped, so the draw is the one of a
    run that numbers keys 1..n (the old behaviour)."""
    db = _db(tmp_path, reserved=(-1,))
    out = rs.run(_spec(db, reserved=(-1,)), write=False, privacy=False, seed=4, privacy_check=False).data
    keys = sorted(pd.to_numeric(out["users"]["uid"]).tolist())
    assert keys == [-1] + list(range(1, len(keys)))
