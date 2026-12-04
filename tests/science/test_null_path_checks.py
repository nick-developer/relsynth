# SPDX-License-Identifier: Apache-2.0
"""Check C1900: lookup keys drawn where their path is null (docs/proofs/sec_v78_nullpaths.tex,
Prop. 1900), tested on the shipped code over five seeds.

    pytest -m science tests/science/test_null_path_checks.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.science]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unit.test_null_path_links import _hospital, _spec  # noqa: E402

import relsynth as rs  # noqa: E402


def _per_parent(d):
    nopath = d["aid"].isna()
    return nopath.sum() / max(d.loc[nopath, "pid"].nunique(), 1)


def test_c1900_null_path_keys_exact_valid_and_from_the_null_path_law(tmp_path):
    db = _hospital(tmp_path)
    with sqlite3.connect(db) as con:
        src = pd.read_sql("select * from meds", con)
    share_src, per_src = src["aid"].isna().mean(), _per_parent(src)
    shares, pers = [], []
    for seed in range(1, 6):
        out = rs.run(_spec(db), write=False, privacy=False, seed=seed, privacy_check=False).data
        m = out["meds"]
        a = out["admissions"].set_index("aid")["pid"]
        has = m["aid"].notna()
        # (a) exact on rows with a path, (b) a valid key on every row without one
        assert (m.loc[has, "pid"].to_numpy() == a.reindex(m.loc[has, "aid"]).to_numpy()).all()
        assert m.loc[~has, "pid"].notna().all() and m.loc[~has, "pid"].isin(out["patients"]["pid"]).all()
        shares.append((~has).mean())
        pers.append(_per_parent(m))
    # (c) the null-path rows' share and their rows per patient follow the source's rows without a path
    # (binomial bound on the share; the concentration within a factor of 2 on every seed)
    se = np.sqrt(share_src * (1 - share_src) / len(src))
    assert abs(np.mean(shares) - share_src) < 4 * se + 0.02
    assert all(0.5 * per_src < p < 2 * per_src for p in pers), (per_src, pers)
