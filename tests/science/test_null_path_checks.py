# SPDX-License-Identifier: Apache-2.0
"""Checks C1900-C1901: lookup keys drawn where their path is null and links within the row's own key
(docs/proofs/sec_v78_nullpaths.tex, Props. 1900-1901), tested on the shipped code over five seeds.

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
from unit.test_null_path_links import _hospital, _spec, _within_spec  # noqa: E402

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
    # (binomial bound on the share). The concentration comes from the block model only (the source's
    # 40 outpatients are not marked by any column): on every seed the rows per patient are well above
    # a draw that ignores the parents (n rows spread uniformly over the patients) and below the source's
    se = np.sqrt(share_src * (1 - share_src) / len(src))
    assert abs(np.mean(shares) - share_src) < 4 * se + 0.02
    n_p = len(out["patients"])
    n_rows = share_src * len(src)
    uniform = n_rows / (n_p * (1 - (1 - 1 / n_p) ** n_rows))
    assert all(1.8 * uniform < p < 2 * per_src for p in pers), (uniform, per_src, pers)


def test_c1901_within_links_match_their_own_key_and_keep_the_null_share(tmp_path):
    db = _hospital(tmp_path)
    with sqlite3.connect(db) as con:
        src = pd.read_sql("select * from labs", con)
    with sqlite3.connect(db) as con:
        src_pids = set(pd.read_sql("select pid from admissions", con)["pid"])
    has_adm = src["pid"].isin(src_pids)                  # same population on both sides: patients with admissions
    null_src = src.loc[has_adm, "aid"].isna().mean()
    nulls = []
    for seed in range(1, 6):
        out = rs.run(_within_spec(db), write=False, privacy=False, seed=seed, privacy_check=False).data
        labs, adm = out["labs"], out["admissions"].set_index("aid")["pid"]
        has = labs["aid"].notna()
        assert (labs.loc[has, "pid"].to_numpy() == adm.reindex(labs.loc[has, "aid"]).to_numpy()).all()
        # a row loses its parent only when its own key has none: every null row added is such a row
        no_parent = ~labs["pid"].isin(adm.to_numpy())
        nulls.append(labs.loc[~no_parent, "aid"].isna().mean())
    se = np.sqrt(null_src * (1 - null_src) / int(has_adm.sum()))
    assert abs(np.mean(nulls) - null_src) < 4 * se + 0.03, (null_src, nulls)
