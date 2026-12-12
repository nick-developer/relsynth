# SPDX-License-Identifier: Apache-2.0
"""The G7 benchmark matrix: tiers, coverage list, the schema stress generator,
the schema-level checks X1-X6 and the engine findings fixed with it."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.__main__ import coverage_table, matrix
from bench.datasets import DATASETS, FEATURES, REQUIRED_FEATURES, TIERS, tier_datasets

ROOT = Path(__file__).resolve().parents[2]
STRESS = ROOT / "bench" / "builders" / "stress_schema.py"


def test_every_bench_spec_is_valid_and_documented():
    """Specs written from a dataset's documentation load, and name their sources in a header comment."""
    from relsynth.spec import load_spec

    used = {Path(d.spec()) for d in DATASETS.values() if d.spec.__qualname__.startswith("_spec")}
    assert used, "no dataset uses a written spec"
    for path in sorted(used):
        assert path.exists(), path
        load_spec(path)
    for name in ("stackexchange", "mimic_demo", "tpch", "adult", "covtype", "synthea", "nyc_tlc", "online_retail_ii"):
        head = (ROOT / "bench" / "specs" / f"{name}.yaml").read_text().split("\nversion:", 1)[0]
        assert "Sources:" in head and "https://" in head, name


def test_every_dataset_has_a_known_tier_and_known_features():
    for n, d in DATASETS.items():
        assert d.tier in TIERS, n
        assert d.runner in ("github", "maintainer"), n
        assert set(d.coverage) <= set(FEATURES), (n, set(d.coverage) - set(FEATURES))
        assert d.seeds, n
        assert all(set(g) <= set(d.seeds) for g in d.jobs), n


def test_every_required_feature_is_exercised_by_two_datasets():
    counts = Counter(f for d in DATASETS.values() for f in d.coverage)
    assert {f: counts[f] for f in REQUIRED_FEATURES if counts[f] < 2} == {}
    table, short = coverage_table()
    assert short == []
    assert all(f"`{f}`" in table for f in FEATURES)


def test_tiers_follow_the_g7_matrix():
    assert set(tier_datasets("pr")) == {"chinook", "adult", "stress_s", "mongodb_samples"}
    assert "chinook_x2" not in DATASETS
    assert DATASETS["adventureworks"].seeds == (1, 2, 3)
    assert DATASETS["contoso_parquet"].tier == "weekly" and DATASETS["contoso_sqlite"].tier == "monthly"
    assert {"tpch_sf10", "tpch_sf100", "tpcds_sf10", "synthea_1m", "nyc_tlc_12m", "stress_l"} <= \
        set(tier_datasets("monthly"))
    assert set(tier_datasets("local")) == {"bi_corep_lr", "imdb_movielens"}


def test_ci_matrix_splits_seeds_and_leaves_out_bigger_runner_sets():
    weekly = matrix("weekly")
    names = [p["name"] for p in weekly]
    assert {"adventureworks-a", "adventureworks-b", "fake", "stress_m", "tpch_sf1"} <= set(names)
    aw = {p["name"]: p["seeds"] for p in weekly if p["datasets"] == "adventureworks"}
    assert aw == {"adventureworks-a": "1,2", "adventureworks-b": "3"}
    monthly = {p["datasets"] for p in matrix("monthly")}
    assert "stress_l" in monthly and "tpch_sf100" not in monthly and "tpch_sf10" not in monthly and "synthea_1m" not in monthly
    assert all(p["datasets"] not in tier_datasets("local") for t in ("weekly", "monthly") for p in matrix(t))


def _stress(path: Path, *args: str) -> Path:
    subprocess.run([sys.executable, str(STRESS), str(path), *args], check=True, stdout=subprocess.DEVNULL)
    return path


SMALL = ("--tables", "24", "--depth", "4", "--wide", "30", "--rows", "4000")


@pytest.fixture(scope="module")
def stress_db(tmp_path_factory) -> Path:
    return _stress(tmp_path_factory.mktemp("stress") / "s.db", *SMALL)


def _catalog(db: Path):
    con = sqlite3.connect(db)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        fks = {t: con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall() for t in tables}
        cols = {t: con.execute(f'PRAGMA table_info("{t}")').fetchall() for t in tables}
    finally:
        con.close()
    return tables, fks, cols


def test_stress_schema_holds_every_hard_part(stress_db, tmp_path):
    tables, fks, cols = _catalog(stress_db)
    assert len(tables) >= 24
    assert {"b0_l1", "b0_l4", "ck_account", "ck_txn", "employee", "department", "bridge_emp_project",
            "document", "wide_profile", "sensor_reading", "fact_0"} <= set(tables)
    # snowflake depth 4: b0_l1 -> b0_l2 -> b0_l3 -> b0_l4
    assert [(r[2]) for r in fks["b0_l1"]] == ["b0_l2"] and [r[2] for r in fks["b0_l3"]] == ["b0_l4"]
    # composite link: both columns in one constraint
    ck = [r for r in fks["ck_txn"] if r[2] == "ck_account"]
    assert len(ck) == 2 and len({r[0] for r in ck}) == 1
    # a self-reference and a two-table cycle
    assert ("employee", "manager_id") in {(r[2], r[3]) for r in fks["employee"]}
    assert "employee" in {r[2] for r in fks["department"]} and "department" in {r[2] for r in fks["employee"]}
    assert {c[2] for c in cols["document"] if c[1] in ("payload", "thumbnail")} == {"BLOB"}
    assert len(cols["wide_profile"]) == 30
    # the same arguments build the same contents
    again = _stress(tmp_path / "again.db", *SMALL)
    dump = lambda p: hashlib.sha256("\n".join(sqlite3.connect(p).iterdump()).encode()).hexdigest()  # noqa: E731
    assert dump(again) == dump(stress_db)


def test_stress_schema_reaches_the_table_count(tmp_path):
    tables, _, cols = _catalog(_stress(tmp_path / "m.db", "--tables", "120", "--depth", "8", "--wide", "500",
                                       "--rows", "2000"))
    assert len(tables) == 120
    assert len(cols["wide_profile"]) == 500
    assert "b0_l8" in tables


def test_generic_checks_hold_on_a_copy_of_the_real_tables(stress_db, tmp_path):
    import relsynth as rs
    from bench.checks import generic
    from relsynth.spec import load_spec
    spec_path = tmp_path / "spec.yaml"
    rs.introspect(f"sqlite:{stress_db}", name="s").save(spec_path)
    spec = load_spec(str(spec_path))
    syn = tmp_path / "syn"
    syn.mkdir()
    con = sqlite3.connect(stress_db)
    for t in spec["tables"]:
        pd.read_sql_query(f'SELECT * FROM "{t}"', con).to_csv(syn / f"{t}.csv", index=False)
    con.close()
    out = generic.checks(spec_path, f"sqlite:{stress_db}", syn)
    assert out["X5 rows_ratio"] == (None, 1.0)
    ids = [k for k in out if k.startswith(("X1", "X2", "X3"))]
    assert ids and all(out[k][0] == out[k][1] == 0.0 for k in ids), {k: out[k] for k in ids if out[k] != (0.0, 0.0)}
    assert "X3 selfref_cycle|employee.manager_id" in out
    assert any(k.startswith("X4 fanout_top1pct|fact_0.") for k in out)
    # an orphan and a duplicate key in the synthetic copy are caught
    f = pd.read_csv(syn / "fact_0.csv")
    key = next(c for c in f.columns if c.startswith("b") and c.endswith("_id"))
    f.loc[0, key] = 10 ** 9
    f.loc[1, "id"] = f.loc[2, "id"]
    f.to_csv(syn / "fact_0.csv", index=False)
    out = generic.checks(spec_path, f"sqlite:{stress_db}", syn)
    assert out[f"X2 fk_orphans|fact_0.{key}"][1] > 0
    assert out["X1 pk_duplicates|fact_0"][1] > 0


def test_cycle_share_finds_rows_on_a_cycle():
    import duckdb

    from bench.checks.generic import _cycle_share
    con = duckdb.connect()
    con.execute("CREATE SCHEMA s")
    con.execute("CREATE TABLE s.t AS SELECT * FROM (VALUES ('1', NULL), ('2', '1'), ('3', '4'), ('4', '3'), "
                "('5', '3')) v(id, parent)")
    assert _cycle_share(con, "s", "t", "id", "parent") == pytest.approx(2 / 5)


# ---------------------------------------------------------------- engine findings fixed with the matrix (G7)
def _tiny_cycle_db(path: Path) -> Path:
    """department.head_id -> employee and employee.department_id -> department (declared), plus an
    account keyed by a composite (region, no) that only a composite link reaches."""
    from bench.builders.sqlite_ddl import create_table, insert_rows
    con = sqlite3.connect(path)
    create_table(con, "department", [("id", "INTEGER", True), ("head_id", "INTEGER", False)], ["id"],
                 foreign_keys=[(["head_id"], "employee", ["id"])])
    create_table(con, "employee", [("id", "INTEGER", True), ("department_id", "INTEGER", True),
                                   ("salary", "REAL", True)], ["id"],
                 foreign_keys=[(["department_id"], "department", ["id"])])
    create_table(con, "account", [("region", "TEXT", True), ("no", "INTEGER", True), ("tier", "TEXT", True)],
                 ["region", "no"])
    create_table(con, "txn", [("id", "INTEGER", True), ("region", "TEXT", True), ("no", "INTEGER", True),
                              ("amount", "REAL", True)], ["id"],
                 foreign_keys=[(["region", "no"], "account", ["region", "no"])])
    insert_rows(con, "department", ["id", "head_id"], [[d, d * 7 if d % 3 else None] for d in range(1, 11)])
    insert_rows(con, "employee", ["id", "department_id", "salary"],
                [[e, 1 + e % 10, 1000.0 + 13 * e] for e in range(1, 201)])
    insert_rows(con, "account", ["region", "no", "tier"], [[r, n, "gold" if n % 2 else "basic"]
                                                          for r in ("N", "S") for n in range(1, 31)])
    insert_rows(con, "txn", ["id", "region", "no", "amount"],
                [[i, "N" if i % 2 else "S", 1 + i % 30, float(i % 17)] for i in range(1, 401)])
    con.commit()
    con.close()
    return path


def test_introspect_breaks_a_declared_cycle_and_keeps_a_composite_child(tmp_path):
    import relsynth as rs
    spec = rs.introspect(f"sqlite:{_tiny_cycle_db(tmp_path / 'c.db')}", name="c")
    review = "\n".join(spec.raw.get("review", []))
    rels = {(r["child"], r["parent"]) for r in spec.resolved["relationships"]}
    assert ("employee", "department") in rels and ("department", "employee") not in rels
    assert "department.head_id -> employee: declared link closes a cycle" in review
    assert "account" not in spec.tables and "txn" in spec.tables
    assert spec.resolved["tables"]["txn"]["role"] == "entity"
    assert "account: no single-column primary key (only composite links reach it)" in review


def test_discriminator_design_skips_an_all_missing_column():
    import numpy as np

    from relsynth.evaluate import _design
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "blob": pd.Series([None, None, None], dtype="string")})
    tspec = {"columns": {"x": {"type": "float"}, "blob": {"type": "categorical"}}}
    X = _design([a, a], tspec, ["x", "blob"])
    # x gives 3 features plus the intercept; pandas < 3 turns the missing values into one '<NA>' level
    assert X.shape[0] == 6 and X.shape[1] in (4, 5) and np.isfinite(X).all()


def test_bench_readme_lists_the_current_coverage():
    table, _ = coverage_table()
    assert table in (ROOT / "bench" / "README.md").read_text(encoding="utf-8"), \
        "bench/README.md: regenerate the coverage list from `python -m bench coverage`"


def test_introspect_reads_a_large_parquet_file_on_demand(tmp_path, monkeypatch):
    import decimal

    import relsynth as rs
    import relsynth.source as src
    d = tmp_path / "pq"
    d.mkdir()
    pd.DataFrame({"id": range(1, 301), "name": [f"c{i % 40}" for i in range(300)]}).to_parquet(d / "customer.parquet")
    pd.DataFrame({"id": range(1, 3001), "customer_id": [1 + i % 300 for i in range(3000)],
                  "amount": [float(i % 97) for i in range(3000)],
                  "store": [None if i % 7 == 0 else float(i % 13) for i in range(3000)],
                  "qty": [decimal.Decimal(i % 50) for i in range(3000)]}).to_parquet(d / "orders.parquet")
    eager = src.Source({"kind": "parquet", "path": str(d)})
    monkeypatch.setattr(src, "LAZY_PARQUET_ROWS", 0)
    lazy = src.Source({"kind": "parquet", "path": str(d)})
    assert set(lazy._lazy) == {"customer", "orders"} and not eager._lazy
    assert lazy.count("orders") == eager.count("orders") == 3000
    assert lazy.column("orders", "customer_id").equals(eager.column("orders", "customer_id"))
    assert lazy.columns("orders", ["id", "amount"]).equals(eager.columns("orders", ["id", "amount"]))
    pd.testing.assert_frame_equal(lazy.rows_in("orders", "customer_id", [3, 7]),
                                  eager.rows_in("orders", "customer_id", [3, 7]))
    u, n = lazy.int_distinct("orders", "customer_id")
    assert n == 3000 and list(u) == list(range(1, 301)) and eager.int_distinct("orders", "customer_id") is None
    from relsynth.keyfind import _as_int, _keyvals
    for c in ("customer_id", "store", "amount", "qty"):          # the same key set as the whole-column path
        k = _keyvals(eager.column("orders", c))
        old = np.sort(_as_int(np.array(pd.unique(k.astype(object)), dtype=object)))
        assert list(lazy.int_distinct("orders", c)[0]) == list(old), c
    part, whole = lazy.sample("orders", 500)
    assert not whole and 350 < len(part) < 650 and list(part.columns) == ["id", "customer_id", "amount", "store", "qty"]
    spec = rs.introspect(f"parquet:{d}", name="lazy", sample_rows=500)
    assert {(r["child"], r["parent"]) for r in spec.resolved["relationships"]} == {("orders", "customer")}


def test_rows_in_matches_float_keys_of_a_column_with_nulls(tmp_path, monkeypatch):
    """A child key with NULLs comes back from Parquet as floats (2450815.0); the parent's rows are still
    found (TPC-DS SF10: no parent row was found and the lookup search indexed an empty table)."""
    import relsynth as rs
    import relsynth.source as src
    d = tmp_path / "pq"
    d.mkdir()
    pd.DataFrame({"item_sk": range(1, 2001), "category": [f"c{i % 10}" for i in range(2000)]}).to_parquet(
        d / "item.parquet")
    pd.DataFrame({"ticket": range(1, 6001), "item_sk": [None if i % 9 == 0 else float(1 + i * 31 % 2000)
                                                        for i in range(6000)],
                  "price": [float(i % 97) for i in range(6000)]}).to_parquet(d / "sales.parquet")
    for lazy_rows in (10**9, 0):
        monkeypatch.setattr(src, "LAZY_PARQUET_ROWS", lazy_rows)
        s = src.Source({"kind": "parquet", "path": str(d)})
        assert len(s.rows_in("item", "item_sk", [32.0, 63.0, 5.0])) == 3
        assert len(s.rows_in("sales", "item_sk", [32, 63])) == 6
        spec = rs.introspect(f"parquet:{d}", name="nullkeys", sample_rows=500)
        assert {(r["child"], r["parent"]) for r in spec.resolved["relationships"]} == {("sales", "item")}


def test_canonical_keys_keep_codes_beyond_the_int64_range():
    """Open Food Facts barcodes of 20+ digits: canonical_keys raised converting them through floats."""
    from relsynth.data import canonical_keys
    s = pd.Series(["12345678901234567890123", "98765432109876543210", None], dtype=object)
    assert list(canonical_keys(s).dropna()) == ["12345678901234567890123", "98765432109876543210"]
    assert list(canonical_keys(pd.Series([1.0, None, 3.0])).dropna()) == [1, 3]
    assert list(canonical_keys(pd.Series([1e20, 2.0])).dropna()) == [1e20, 2.0]


def test_nulls_and_repeats_of_a_large_parquet_table_match_pandas(tmp_path, monkeypatch):
    """The whole-table uniqueness test of a large Parquet table runs in DuckDB (bounded memory) with the
    answer of the pandas test it replaces."""
    import relsynth.source as src
    d = tmp_path / "pq"
    d.mkdir()
    df = pd.DataFrame({"a": [1, 2, 3, 1, None, 4], "b": [1, 1, 1, 2, 5, 1], "c d": [1, 1, 1, 1, 1, 1],
                       "x": [0.5, 1.5, 2.5, 3.5, 4.5, 0.5]})
    df.to_parquet(d / "t.parquet")
    assert src.Source({"kind": "parquet", "path": str(d)}).nulls_and_repeats("t", ["a"]) is None
    monkeypatch.setattr(src, "LAZY_PARQUET_ROWS", 0)
    s = src.Source({"kind": "parquet", "path": str(d)})
    for cols in (["a"], ["a", "b"], ["b", "c d"], ["x"], ["x", "b"], ["c d"]):
        full = df[cols]
        assert s.nulls_and_repeats("t", cols) == (bool(full.isna().any().any()),
                                                  bool(full.dropna().duplicated().any())), cols


def test_introspect_keeps_one_self_reference_per_table(tmp_path):
    """posts.parent_id and posts.accepted_answer_id both point at posts (Stack Exchange): the run
    supports one self-reference, so the draft keeps the one with fewer NULLs."""
    import relsynth as rs
    from bench.builders.sqlite_ddl import create_table, insert_rows
    db = tmp_path / "p.db"
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys = OFF")
    create_table(con, "posts", [("id", "INTEGER", True), ("parent_id", "INTEGER", False),
                                ("accepted_answer_id", "INTEGER", False), ("score", "INTEGER", True)], ["id"],
                 foreign_keys=[(["parent_id"], "posts", ["id"]), (["accepted_answer_id"], "posts", ["id"])])
    rows = []
    for q in range(1, 201):                      # questions 1..200, answers 201..800
        rows.append([q, None, 200 + q if q % 4 == 0 else None, q % 9])
    for a in range(201, 801):
        rows.append([a, 1 + a % 200, None, a % 5])
    insert_rows(con, "posts", ["id", "parent_id", "accepted_answer_id", "score"], rows)
    con.commit()
    con.close()
    spec = rs.introspect(f"sqlite:{db}", name="p")
    selfs = [r for r in spec.resolved["relationships"] if r["child"] == r["parent"] == "posts"]
    assert [r["child_key"] for r in selfs] == ["parent_id"]
    from relsynth.spec import load_spec, validate
    spec.save(tmp_path / "p.yaml")
    assert validate(load_spec(str(tmp_path / "p.yaml"))) == []
    assert any("posts.accepted_answer_id -> posts: a second self-reference" in x for x in spec.raw.get("review", []))


def test_group_rows_reads_at_most_about_a_million_rows_of_a_large_table():
    import pandas as pd

    from relsynth import discovery
    from relsynth.discovery import Discovery

    class Src:
        def rows_in(self, t, col, keys):
            self.keys = list(keys)
            return pd.DataFrame({col: self.keys})

    d = Discovery()
    d.df = {"f": pd.DataFrame({"store": [1, 1, 2, 2, 3, 3, 4, 5]})}
    d.whole, d.counts, d.src = {"f": False}, {"f": 8_000_000}, Src()
    d.group_rows("f", "store", [3, 1, 2, 4])                 # 2M rows a store by the sample
    assert d.src.keys == [3]
    d.group_rows("f", "store", [4, 5, 1])                    # 1M each: the first key alone fits
    assert d.src.keys == [4]
    d.counts["f"] = 80_000                                   # small enough: every key, in order
    d.group_rows("f", "store", [2, 4, 5, 1])
    assert d.src.keys == [2, 4, 5, 1]
    assert discovery.GROUP_ROWS == 1_000_000


def test_coerce_keeps_typed_text_columns_as_they_are():
    import numpy as np
    import pandas as pd

    from relsynth.data import coerce

    dtypes: list = ["str", "string"]
    try:                                    # na_value is new in pandas 2.3; the declared range starts at 2.2
        dtypes.append(pd.StringDtype("python", na_value=np.nan))
    except TypeError:
        pass
    for dt in dtypes:
        df = pd.DataFrame({"c": pd.Series(["a", None, "b c"], dtype=dt)})
        out = coerce(df, {"columns": {"c": {"type": "text"}}})
        assert out["c"].dtype == df["c"].dtype and out["c"].equals(df["c"])
    # Parquet text as normalise_frame leaves it: objects that are strings or missing
    s = pd.Series(["a", None, "b c", np.nan], dtype=object)
    df = pd.DataFrame({"c": s})
    out = coerce(df, {"columns": {"c": {"type": "categorical"}}})
    assert out["c"].equals(s.where(s.isna(), s.astype(str))) and out["c"].dtype == object
    mixed = pd.DataFrame({"c": pd.Series([1, "a", None], dtype=object)})
    assert coerce(mixed, {"columns": {"c": {"type": "text"}}})["c"].tolist() == ["1", "a", None]


def test_duckdb_files_default_to_half_the_memory():
    from relsynth.connectors.duckfiles import _half_memory

    v = _half_memory()
    assert v is None or (v.endswith("MB") and int(v[:-2]) >= 256)


def test_text_metrics_in_chunks_match_the_whole_corpus():
    import importlib
    import random

    import pandas as pd

    ev = importlib.import_module("relsynth.evaluate")
    rnd = random.Random(0)
    words = ["a", "B", "b", "x", "of", "42", "abc123", ",", "."]
    real = [" ".join(rnd.choice(words) for _ in range(rnd.randint(0, 12))) for _ in range(80)]
    syn = [rnd.choice(real) if rnd.random() < 0.4 else " ".join(rnd.choice(words) for _ in range(5)) for _ in range(60)]
    rd, sd = pd.DataFrame({"t": real}), pd.DataFrame({"t": syn})
    whole = ev.text_metrics(rd, sd, "t", None, L=3)
    old = ev.TEXT_ROWS
    try:
        ev.TEXT_ROWS = 7
        assert ev.text_metrics(rd, sd, "t", None, L=3) == whole
    finally:
        ev.TEXT_ROWS = old
    assert whole["rare_exact_copies"] >= 0 and 0 < whole["distinct2_syn"] <= 1


def test_introspect_drafts_no_rule_over_column_names_the_language_cannot_write(tmp_path):
    """census_kdd (SDV): 'num persons worked for employer' <= age held on the sample, and the
    draft wrote it as a check the expression parser refuses (introspect failed). Rules leave
    such columns out; columns with plain names still get theirs."""
    import relsynth as rs
    rng = np.random.default_rng(3)
    lo = rng.integers(0, 50, 3000)
    det = rng.integers(0, 60, 3000)
    df = pd.DataFrame({"id": np.arange(3000), "num persons": lo, "age": lo + rng.integers(1, 40, 3000),
                       "low": lo, "high": lo + rng.integers(1, 40, 3000), "detailed code": det,
                       "major code": np.array([f"m{i}" for i in range(10)])[det // 6]})
    db = tmp_path / "s.db"
    with sqlite3.connect(db) as con:
        df.to_sql("people", con, index=False)
    spec = rs.introspect(f"sqlite:{db}", name="s")
    exprs = [r.get("expr", "") for r in spec.raw.get("rules", [])]
    assert not any("num persons" in e for e in exprs)
    assert "low < high" in exprs
    # a code that determines a label (a virtual dimension anchored by a rule) is not drafted either
    assert all("detailed code" not in d["key"] for d in spec.raw["tables"]["people"].get("dimensions", []))
    r = rs.run(spec, write=False, privacy=False, seed=1)
    assert r.ok, r.errors if hasattr(r, "errors") else r


def test_cramers_v_of_many_levels_uses_observed_cells_and_matches_the_dense_table():
    import importlib
    E = importlib.import_module("relsynth.evaluate")
    rng = np.random.default_rng(5)
    for t in range(50):
        n = int(rng.integers(20, 2000))
        a = rng.integers(0, int(rng.integers(2, 40)), n)
        b = (a + rng.integers(0, 5, n)) % 37 if t % 2 else rng.integers(0, 30, n)
        ok = np.ones(n, bool)
        assert abs(E._assoc_fast((ok, a), (ok, b), True, True) - E._cramers_v_sparse(a, b)) < 1e-12
    a = rng.integers(0, 30000, 20000)
    ok = np.ones(20000, bool)
    assert 0 <= E._assoc_fast((ok, a), (ok, a[::-1].copy()), True, True) < 0.2   # 9e8 cells, sparse


def test_joined_view_gathers_the_merged_columns(tmp_path):
    import importlib
    E = importlib.import_module("relsynth.evaluate")
    spec = {"tables": {"f": {"primary_key": "id", "columns": {"id": {"type": "id"}, "d": {"type": "id"},
                                                                 "x": {"type": "integer"}}},
                       "d": {"primary_key": "k", "columns": {"k": {"type": "id"}, "g": {"type": "id"},
                                                             "w": {"type": "float"}, "c": {"type": "categorical"}}},
                       "g": {"primary_key": "k", "columns": {"k": {"type": "id"}, "n": {"type": "integer"}}}},
            "relationships": [{"child": "f", "child_key": "d", "parent": "d", "kind": "many_to_one"},
                              {"child": "d", "child_key": "g", "parent": "g", "kind": "many_to_one"}]}
    tables = {"f": pd.DataFrame({"id": range(6), "d": [1, 2, None, 9, 1, 3], "x": range(6)}),
              "d": pd.DataFrame({"k": [1, 2, 3], "g": [10, 11, 99], "w": [0.5, 1.5, 2.5], "c": ["a", "b", None]}),
              "g": pd.DataFrame({"k": [10, 11], "n": [7, 8]})}
    lazy, frame = E.joined_view(spec, tables, "f"), E._joined_frame(spec, tables, "f")
    assert list(lazy.columns) == list(frame.columns)
    for c in frame.columns:
        pd.testing.assert_series_equal(lazy[c], frame[c], check_names=False)


def test_a_watchdog_abort_keeps_its_traceback_in_the_record():
    from bench.runner import _tail
    err = ("Fatal Python error: Aborted\n\nCurrent thread 0x1 (most recent call first):\n"
           '  File "evaluate.py", line 297 in _assoc_fast\n\nExtension modules: ' + "m, " * 2000 + "(total: 2000)\n")
    assert _tail(err, 1500).endswith("in _assoc_fast")
    assert _tail("plain error text", 5) == " text"


def test_open_food_facts_extract_keeps_a_quoted_column_name_as_one_identifier(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("off", ROOT / "bench" / "builders" / "openfoodfacts_extract.py")
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    evil = "x\" FROM pick) TO '" + str(tmp_path / "escaped.parquet") + "' (FORMAT parquet) --"
    pd.DataFrame({"code": ["1", "2"], evil: [1, 2], "last_modified_t": [5, 6]}).to_parquet(tmp_path / "f.parquet")
    off.main(["x", str(tmp_path / "f.parquet"), str(tmp_path / "out")])
    assert not (tmp_path / "escaped.parquet").exists()
    assert evil in pd.read_parquet(tmp_path / "out" / "product.parquet").columns


def test_generic_checks_keep_text_keys_and_report_missing_tables(tmp_path):
    from bench.checks import generic
    db = tmp_path / "r.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE sku (code TEXT PRIMARY KEY)")
    con.execute("CREATE TABLE sale (id INTEGER PRIMARY KEY, code TEXT REFERENCES sku(code))")
    con.execute("CREATE TABLE extra (id INTEGER PRIMARY KEY)")
    con.executemany("INSERT INTO sku VALUES (?)", [("SKU",), ("12",)])
    con.executemany("INSERT INTO sale VALUES (?, ?)", [(1, "SKU"), (2, "12")])
    con.executemany("INSERT INTO extra VALUES (?)", [(1,), (2,), (3,)])
    con.commit()
    con.close()
    import relsynth as rs
    spec_path = tmp_path / "spec.yaml"
    rs.introspect(f"sqlite:{db}", name="k").save(spec_path)
    syn = tmp_path / "syn"
    syn.mkdir()
    pd.DataFrame({"code": ["SKU", "12"]}).to_csv(syn / "sku.csv", index=False)
    pd.DataFrame({"id": [1, 2], "code": ["SKU.0", "12.0"]}).to_csv(syn / "sale.csv", index=False)
    out = generic.checks(spec_path, f"sqlite:{db}", syn)
    assert out["X2 fk_orphans|sale.code"] == (0.0, 0.5)             # 'SKU.0' is not 'SKU'; 12.0 is 12
    assert out["X0 table_missing|extra"] == (0.0, 1.0)
    assert out["X5 rows_ratio"] == (None, round(4 / 7, 6))           # the missing table's rows count


def test_stress_schema_refers_to_every_code_list_once(stress_db):
    _, fks, _ = _catalog(stress_db)
    refs = [r[2] for r in fks["wide_profile"] if r[2].startswith("ref_")]
    assert refs and len(refs) == len(set(refs))


def test_matrix_seed_override_runs_each_dataset_seed_pair_once():
    jobs = [p for p in matrix("weekly", seeds=[1]) if p["datasets"]]
    assert len(jobs) == len({p["datasets"] for p in jobs}) and all(p["seeds"] == "1" for p in jobs)
    assert any(len(DATASETS[n].jobs) > 1 for n in tier_datasets("weekly"))


def test_key_text_maps_each_value_on_its_own():
    from relsynth.data import canonical_keys
    from relsynth.source import _key_text
    col = _key_text(pd.Series(["001", "2.0", None]))
    assert set(_key_text(["2.0"])) <= set(col) and set(_key_text([2])) <= set(col)
    assert list(col) == ["001", "2", "<NA>"]
    assert canonical_keys(pd.Series([-(2.0 ** 63), None])).dtype == "Int64"


def test_int_distinct_leaves_floats_beyond_int64_to_the_object_path(tmp_path, monkeypatch):
    import relsynth.source as src
    d = tmp_path / "pq"
    d.mkdir()
    pd.DataFrame({"id": [1.0, 2.0, 3.0], "big": [1e20, 2e20, None]}).to_parquet(d / "t.parquet")
    monkeypatch.setattr(src, "LAZY_PARQUET_ROWS", 0)
    lazy = src.Source({"kind": "parquet", "path": str(d)})
    assert lazy.int_distinct("t", "big") is None
    assert list(lazy.int_distinct("t", "id")[0]) == [1, 2, 3]


def test_unique_where_set_counts_in_the_store(tmp_path, monkeypatch):
    """The whole-table minimality test of a drafted composite key (Prop. 1842) is counted in the
    store, with the pandas answer, for SQL, small files and a large Parquet table."""
    import sqlite3

    import relsynth.source as src
    df = pd.DataFrame({"a": [1, 2, 3, 1, None, 4, 7], "b": [1, 1, None, 2, 5, 3, 9], "c d": [1, 2, 3, 4, 5, 6, None]})
    d = tmp_path / "pq"
    d.mkdir()
    df.to_parquet(d / "t.parquet")
    db = tmp_path / "t.db"
    with sqlite3.connect(db) as con:
        df.to_sql("t", con, index=False)

    def want(cols):
        sub = df[cols].dropna()
        return len(sub), [bool(sub[c].is_unique) for c in cols]
    plain = src.Source({"kind": "parquet", "path": str(d)})
    sql = src.Source({"kind": "sqlite", "path": str(db)})
    monkeypatch.setattr(src, "LAZY_PARQUET_ROWS", 0)
    lazy = src.Source({"kind": "parquet", "path": str(d)})
    for cols in (["a", "b"], ["b", "c d"], ["a", "c d"]):
        for s in (plain, sql, lazy):
            assert s.unique_where_set("t", cols) == want(cols), (cols, s.kind)


def test_selections_table_lists_choices_and_missing_runs(tmp_path):
    from bench.__main__ import selections_table
    rec = {"runs": [
        {"dataset": "adult", "seed": 1, "scorecard": {"passed": 9, "total": 10},
         "generator_selection": {"mode": "trial", "chosen": {"adult": "cart"}, "candidates": [
             {"generator": "copula", "score": 80.0, "privacy_failed": 0, "seconds": 3.0},
             {"generator": "cart", "score": 90.0, "privacy_failed": 0, "seconds": 4.0},
             {"generator": "ddpm", "error": "cannot model every table"}]}},
        {"dataset": "chinook", "seed": 1, "scorecard": {"passed": 1, "total": 2}},
        {"dataset": "stress_s", "seed": 1, "error": "boom", "generator_selection": {"mode": "trial", "chosen": {}}},
    ]}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(rec))
    table, missing = selections_table([p])
    assert "| adult seed 1 | trial | cart | 9/10 |" in table and "cart 90.0 (0 privacy, 4.0 s)" in table
    assert "ddpm: cannot model" in table
    assert missing == ["chinook seed 1", "stress_s seed 1"]


def test_error_summary_keeps_a_watchdog_dumps_innermost_frames():
    from bench.regress import error_summary

    dump = ('quality assessment failed (-6): Current thread 0x07 (most recent call first):\n'
            '  File "/home/runner/site-packages/relsynth/quality/multi.py", line 120 in _pair_trend\n'
            '  File "/home/runner/site-packages/relsynth/quality/report.py", line 88 in _relationship_checks\n'
            '  File "/home/')
    s = error_summary(dump, 400)
    assert s.startswith("quality assessment failed (-6):")
    assert "multi.py:120 in _pair_trend < report.py:88 in _relationship_checks" in s
    assert error_summary("Traceback\n  x\nValueError: boom") == "Traceback ... ValueError: boom"


def test_bench_pins_numerics_before_numpy_loads():
    import os
    import platform
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items()
           if k not in ("NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES", "OPENBLAS_CORETYPE",
                        "RELSYNTH_BENCH_NATIVE_SIMD")}
    code = "import bench.numerics, os, numpy; print(os.environ.get('OPENBLAS_CORETYPE'), " \
           "os.environ.get('NPY_DISABLE_CPU_FEATURES'))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    if platform.machine().lower() in ("x86_64", "amd64"):
        # OpenBLAS keeps its own kernel choice (OPENBLAS_CORETYPE=Haswell crashed on Zen 4 runners)
        # X86_V4 on NumPy 2.4+, the per-target names before; AVX512_SPR is in both
        assert out.split()[0] == "None" and "AVX512_SPR" in out
    out = subprocess.run([sys.executable, "-c", code], env={**env, "RELSYNTH_BENCH_NATIVE_SIMD": "1"},
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "None None"
    if platform.machine().lower() in ("x86_64", "amd64"):
        # an enable list set by the caller wins (NumPy refuses both lists at once); SSE2 is in every
        # x86-64 baseline, so the run never stops on a CPU without the feature
        out = subprocess.run([sys.executable, "-c", code], env={**env, "NPY_ENABLE_CPU_FEATURES": "SSE2"},
                             capture_output=True, text=True, check=True).stdout
        assert out.strip() == "None None"
        # the effective dispatch: of the targets NumPy was built with, no AVX-512 one is enabled
        probe = ("import bench.numerics\n"
                 "try:\n    from numpy._core import _multiarray_umath as m\n"
                 "except ImportError:\n    from numpy.core import _multiarray_umath as m\n"
                 "print(sorted(k for k in m.__cpu_dispatch__ if m.__cpu_features__.get(k)\n"
                 "             and (k.startswith('AVX512') or k == 'X86_V4')))")
        out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True,
                             check=True).stdout
        assert out.strip() == "[]"


def test_coerce_leaves_the_callers_frame_unchanged_and_coerce_each_casts_in_place():
    import numpy as np
    import pandas as pd

    from relsynth.data import coerce, coerce_each

    spec = {"tables": {"t": {"columns": {"k": {"type": "id"}, "x": {"type": "float"}, "c": {"type": "categorical"},
                                         "d": {"type": "date"}}}}}
    df = pd.DataFrame({"k": [1.0, 2.0, np.nan], "x": ["1.5", "x", None], "c": [1.0, np.nan, 3.0],
                       "d": ["2020-01-02", "bad", None], "drop": [1, 2, 3]})
    before = df.copy()
    out = coerce(df, spec["tables"]["t"])
    pd.testing.assert_frame_equal(df, before)            # no deep copy first, yet the input is never written to
    assert list(out.columns) == ["k", "x", "c", "d"]
    assert out["x"].tolist()[0] == 1.5 and np.isnan(out["x"].tolist()[1])
    assert out["c"].tolist()[0] == "1" and out["k"].dtype == "Int64"
    tables = {"t": df}
    same = coerce_each(tables, spec)
    assert same is tables and tables["t"] is not df      # the dict is updated table by table
    pd.testing.assert_frame_equal(tables["t"], out)
    pd.testing.assert_frame_equal(df, before)
