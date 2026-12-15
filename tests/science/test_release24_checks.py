# SPDX-License-Identifier: Apache-2.0
"""Check C2000: a date offset from a datetime base keeps its calendar day
(docs/proofs/sec_a24_release.tex, Prop. 2000), tested on the shipped code over several seeds.

    pytest -m science tests/science/test_release24_checks.py
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = [pytest.mark.science]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unit.test_date_offset_datetime_base import _db, _gaps, _spec  # noqa: E402

import relsynth as rs  # noqa: E402


def test_c2000_date_offsets_keep_the_calendar_day_of_a_datetime_base(tmp_path):
    db = _db(tmp_path, n=400, seed=11)
    with closing(sqlite3.connect(db)) as con, con:
        real = {t: pd.read_sql(f"select * from {t}", con) for t in ("encounters", "allergies")}
    g_real = _gaps(real)
    for seed in (1, 2, 3):
        out = rs.run(_spec(db), write=False, privacy=False, seed=seed, privacy_check=False).data
        g = _gaps(out)
        assert (g >= 0).all(), (seed, g.value_counts().head())
        assert abs((g == 0).mean() - (g_real == 0).mean()) < 0.1, seed
