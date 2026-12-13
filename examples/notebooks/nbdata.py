# SPDX-License-Identifier: Apache-2.0
"""Data for the sample notebooks: each source is downloaded once, checked against its pinned SHA-256 and
built into a local database by the benchmark's own code (bench/datasets.py), so the notebooks read the
same data, with the same specs, as the weekly benchmark.

The notebooks run from a clone of the repository (they import `bench` from its root).
"""
from __future__ import annotations

import os
import subprocess  # nosec B404 - runs the repository's own builder script, no shell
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
    2023; CDLA-Sharing-1.0), as the benchmark's four Parquet tables (bank, account, currency, trans): a
    relsynth source location. Reads the authors' Kaggle copy with the KAGGLE_API_TOKEN environment
    variable (a kaggle.json document, "username:key" or an API token). Default: NB_TRANSFERS or 100,000."""
    n = int(transfers or os.environ.get("NB_TRANSFERS") or 100_000)
    if n < 1:
        raise ValueError("transfers must be a positive number")
    out = CACHE / f"ibm_aml_{n}"
    if out.is_dir() and any(out.glob("*.parquet")):
        return f"parquet:{out}"
    full = D.download_kaggle("ibm-aml-HI-Small_Trans.csv")
    out.mkdir(parents=True, exist_ok=True)
    head = out.parent / f"ibm_aml_{n}.csv"
    with open(full, encoding="utf-8") as src, open(head, "w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i > n:                       # the header and n rows
                break
            dst.write(line)
    builder = ROOT / "bench" / "builders" / "aml_parquet.py"
    subprocess.run([sys.executable, str(builder), str(head), str(out)], check=True)  # noqa: S603  # nosec B603 - fixed argv: the repository's builder
    head.unlink()
    return f"parquet:{out}"
