# SPDX-License-Identifier: Apache-2.0
"""The user guide's walk-through (docs/user-guide.md) on examples/quickstart:
what it promises about the synthetic database and the files beside it."""
from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from relsynth.cli import main

QS = Path(__file__).resolve().parents[2] / "examples" / "quickstart"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("qs")
    for f in ("spec.yaml", "shop.db"):
        shutil.copy(QS / f, d / f)
    out = d / "synthetic.db"
    import os
    cwd = os.getcwd()
    os.chdir(d)
    try:
        code = main(["run", "spec.yaml", "--target", f"sqlite:{out}", "--report", str(d / "report")])
    finally:
        os.chdir(cwd)
    assert code in (0, 1)                                         # 1: some quality checks failed
    con = sqlite3.connect(out)
    tabs = {t: pd.read_sql(f'SELECT * FROM "{t}"', con)
            for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    src = sqlite3.connect(d / "shop.db")
    real = {t: pd.read_sql(f'SELECT * FROM "{t}"', src) for t in tabs}
    return d, tabs, real


def test_rules_and_keys_hold_in_the_synthetic_database(run):
    _, s, _ = run
    rels = [("customer", "rep_id", "staff", "staff_id"), ("invoice", "customer_id", "customer", "customer_id"),
            ("invoice_line", "invoice_id", "invoice", "invoice_id"), ("invoice_line", "track_id", "track", "track_id"),
            ("playlist_track", "playlist_id", "playlist", "playlist_id"),
            ("playlist_track", "track_id", "track", "track_id"), ("staff", "reports_to", "staff", "staff_id"),
            ("track", "album_id", "album", "album_id"), ("track", "genre_id", "genre", "genre_id")]
    for c, ck, p, pk in rels:                                     # every key resolves
        assert s[c][ck].dropna().isin(s[p][pk]).all(), (c, ck)
    boss = s["staff"].set_index("staff_id")["reports_to"]         # the manager hierarchy has no cycles
    for start in boss.index:
        seen, cur = set(), start
        while pd.notna(cur):
            assert cur not in seen, start
            seen.add(cur)
            cur = boss.get(cur)
    line = s["invoice_line"]                                      # invoice.total = the sum of its lines
    tot = (line["unit_price"] * line["quantity"]).groupby(line["invoice_id"]).sum()
    inv = s["invoice"].set_index("invoice_id")["total"]
    np.testing.assert_allclose(inv.loc[tot.index], tot, rtol=1e-9, atol=1e-6)
    price = s["track"].set_index("track_id")["unit_price"]       # every line's unit_price is its track's price
    np.testing.assert_allclose(line["unit_price"], price.loc[line["track_id"]].to_numpy())
    assert s["customer"].groupby("city")[["state", "country"]].nunique().max().max() == 1
    assert s["track"].groupby("album_id")["genre_id"].nunique().max() == 1
    bill = s["customer"].set_index("customer_id")["country"]
    assert (s["invoice"]["billing_country"].to_numpy() == bill.loc[s["invoice"]["customer_id"]].to_numpy()).all()


def test_only_copy_tables_hold_source_rows(run):
    _, s, real = run
    for t in ("album", "genre", "playlist"):                      # mode: copy reference lists
        pd.testing.assert_frame_equal(s[t].sort_values(s[t].columns[0]).reset_index(drop=True),
                                      real[t].sort_values(real[t].columns[0]).reset_index(drop=True),
                                      check_dtype=False)
    t = s["track"]                                                # drawn rows: numbers and text are not source rows
    cols = ["milliseconds", "composer"]
    both = t[cols].merge(real["track"][cols].drop_duplicates(), how="inner")
    assert len(both) < 0.05 * len(t), len(both)


def test_bundle_holds_aggregates_only(run):
    d, s, real = run
    b = json.loads((d / "diagnostics_bundle.json").read_text())
    text = json.dumps(b)
    names = real["track"]["composer"].dropna()
    rare = names[names.map(names.value_counts()) == 1].head(50)
    assert not any(n in text for n in rare if len(n) > 12)
    assert "checks" in text or "scorecard" in text
