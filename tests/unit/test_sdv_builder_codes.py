# SPDX-License-Identifier: Apache-2.0
"""bench/builders/sdv_sqlite.py: integer codes of a categorical column with an empty cell are
stored as the CSV writes them (pandas reads such a column as float)."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

BUILDER = Path(__file__).resolve().parents[2] / "bench" / "builders" / "sdv_sqlite.py"


def test_float_read_integer_codes_are_stored_as_integers(tmp_path):
    csv = tmp_path / "csv"
    csv.mkdir()
    (csv / "careplans.csv").write_text("Id,REASONCODE,AMOUNT\n1,10509002,1.5\n2,,2.25\n3,72892002,\n")
    meta = {"tables": {"careplans": {"columns": {"Id": {"sdtype": "id"}, "REASONCODE": {"sdtype": "categorical"},
                                                 "AMOUNT": {"sdtype": "categorical"}},
                                     "primary_key": "Id"}}, "relationships": []}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    out = tmp_path / "o.db"
    subprocess.run([sys.executable, str(BUILDER), str(csv), str(tmp_path / "meta.json"), str(out)], check=True)
    rows = sqlite3.connect(out).execute("select REASONCODE, typeof(REASONCODE), AMOUNT from careplans order by Id").fetchall()
    assert rows[0][:2] == ("10509002", "text") and rows[2][0] == "72892002"
    assert rows[1][0] is None and rows[1][1] == "null"
    # a fractional column is no code column: left as it was read
    assert rows[0][2] == "1.5" and rows[1][2] == "2.25" and rows[2][2] is None
