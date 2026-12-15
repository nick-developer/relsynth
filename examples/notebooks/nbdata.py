# SPDX-License-Identifier: Apache-2.0
"""Data for the sample notebooks: each source is downloaded once, checked against its pinned SHA-256 and
built into a local database by the benchmark's own code (bench/datasets.py), so the notebooks read the
same data, with the same specs, as the weekly benchmark.

The notebooks run from a clone of the repository (they import `bench` from its root).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import datasets as D  # noqa: E402  (needs ROOT on the path)

CACHE = D.CACHE / "notebooks"


def spec_path(name: str) -> Path:
    """The benchmark spec of a dataset: bench/specs/<name>.yaml."""
    return ROOT / "bench" / "specs" / f"{name}.yaml"


def synthea_1k() -> str:
    """The Synthea 1K sample (1,163 generated patients, 18 tables; Apache-2.0, MITRE; SDV's copy) as a
    SQLite database: a relsynth source location."""
    return D.DATASETS["synthea_1k"].location()


def ibm_aml_subsample(transfers: int | None = None) -> str:
    """The first `transfers` transfers (file order) of IBM's AML data set, variant HI-Small (Altman et al.
    2023; CDLA-Sharing-1.0), with the banks and accounts they touch and every currency, as Parquet tables
    (bank, account, currency, trans): a relsynth source location. The benchmark's builder makes the four
    tables from the whole file first, so each currency keeps the rate it converts at in the full data.
    Reads the authors' Kaggle copy with the KAGGLE_API_TOKEN environment variable (a kaggle.json
    document, "username:key" or an API token). Default size: NB_TRANSFERS or 100,000."""
    import duckdb
    n = int(transfers if transfers is not None else (os.environ.get("NB_TRANSFERS") or 100_000))
    if n < 1:
        raise ValueError("transfers must be a positive number")
    out = CACHE / f"ibm_aml_{n}"
    if (out / "COMPLETE").exists():
        return f"parquet:{out}"
    full = Path(D.DATASETS["ibm_aml"].location().split(":", 1)[1])
    out.mkdir(parents=True, exist_ok=True)     # a folder left by an interrupted build is rewritten
    con = duckdb.connect()
    # paths and the size go through the relation API and a bound parameter: no SQL text is built from a value
    con.read_parquet(str(full / "trans.parquet")).to_view("trans")
    con.read_parquet(str(full / "account.parquet")).to_view("account")
    con.execute("CREATE TEMP TABLE sub AS SELECT * FROM trans WHERE trans_id <= ? ORDER BY trans_id", [n])
    used = con.sql("SELECT a.* FROM account a WHERE a.account_key IN "
                   "(SELECT from_account_key FROM sub UNION SELECT to_account_key FROM sub) ORDER BY a.account_key")
    used.to_view("used")
    used.write_parquet(str(out / "account.parquet"))
    con.sql("SELECT DISTINCT bank_id FROM used ORDER BY bank_id").write_parquet(str(out / "bank.parquet"))
    con.read_parquet(str(full / "currency.parquet")).write_parquet(str(out / "currency.parquet"))
    con.sql("SELECT * FROM sub").write_parquet(str(out / "trans.parquet"), compression="zstd")
    (out / "COMPLETE").write_text(f"{n} transfers\n", encoding="utf-8")
    return f"parquet:{out}"
