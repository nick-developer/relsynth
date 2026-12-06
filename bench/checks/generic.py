# SPDX-License-Identifier: Apache-2.0
"""Schema-level domain checks for any database of the matrix (G7).

The checks need no knowledge of the domain: they read the links and keys from
the spec the run used (the frozen spec or the introspect draft) and measure the
same things on the real source and on the synthetic CSV files, in DuckDB, so
that a 60-million-row TPC-H fact is never loaded into pandas.

| Check | Value | Judged |
|---|---|---|
| `X0 table_missing\\|<table>` | 1 when the synthetic output has no file for a real table | identity (real 0) |
| `X1 pk_duplicates\\|<table>` | share of rows whose primary key repeats | identity (real 0) |
| `X2 fk_orphans\\|<child>.<key>` | share of non-NULL keys without a parent row | identity (real 0) |
| `X3 selfref_cycle\\|<table>.<key>` | share of rows of a self-reference that sit on a cycle | identity (real 0) |
| `X4 fanout_top1pct\\|<child>.<key>` | share of child rows on the top 1% of parents (skew) | recorded |
| `X5 rows_ratio` | synthetic rows / real rows over all tables | recorded |
| `X6 null_share_mad\\|<table>` | mean absolute difference of the columns' NULL shares | recorded |

A value of exactly 0 or 1 on the real data makes a check an identity
(bench/runner.py `domain_item`); X4 to X6 are recorded without a verdict
(real value None where it would otherwise look like an identity).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from relsynth.sqltext import SQL, compose, ident, join, literal

LIMIT_SELFREF_ROWS = 2_000_000     # the cycle walk loads parent links into memory


def _under(root: Path, p: Path) -> Path | None:
    """p when it resolves inside root, else None: a table name from a spec cannot reach another folder."""
    r = root.resolve()
    q = p.resolve()
    return p if q == r or q.is_relative_to(r) else None


def _connect(location: str, syn_dir: Path, tables: list[str]):
    """One DuckDB connection with real.<t> and syn.<t> views of every table."""
    import duckdb
    import pandas as pd
    con = duckdb.connect()
    con.execute("CREATE SCHEMA real")
    con.execute("CREATE SCHEMA syn")
    kind, path = location.split(":", 1)
    src = Path(path)
    for t in tables:
        f = _under(syn_dir, syn_dir / f"{t}.csv")
        if f is not None and f.exists():
            # every column as text: keys compare as written, whatever type the sniffer would guess
            # a view cannot take a bound parameter: the path goes in as a quoted literal
            con.execute(compose("CREATE VIEW syn.{} AS SELECT * FROM read_csv({}, header = true, "
                                "all_varchar = true)", ident(t), literal(f)))
    if kind == "sqlite":
        lite = sqlite3.connect(src)
        try:
            for t in tables:
                df = pd.read_sql_query(compose("SELECT * FROM {}", ident(t)), lite)
                for c in df.columns:            # binary values: only whether they are present matters here
                    if df[c].map(lambda v: isinstance(v, bytes | bytearray | memoryview)).any():
                        df[c] = df[c].map(lambda v: None if v is None else len(v))
                con.register(f"_real_{t}", df)
                con.execute(compose("CREATE VIEW real.{} AS SELECT * FROM {}", ident(t), ident("_real_" + t)))
        finally:
            lite.close()
    else:
        reader = SQL({"parquet": "read_parquet", "csv": "read_csv"}[kind])
        for t in tables:
            hits = [p for ext in (kind, "pq") for p in (src / f"{t}.{ext}", src / t)
                    if _under(src, p) is not None and p.exists()]
            if not hits:
                continue
            p = hits[0]
            glob = str(p / f"*.{kind}") if p.is_dir() else str(p)
            con.execute(compose("CREATE VIEW real.{} AS SELECT * FROM {}({})", ident(t), reader, literal(glob)))
    return con


def _has(con, schema: str, t: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
                            [schema, t]).fetchone()[0])


def _txt(col: str) -> SQL:
    """A key column as text, so 12, 12.0 and '12' compare equal; only a number loses its '.0' ('SKU.0' stays)."""
    return compose("regexp_replace(CAST({} AS VARCHAR), '^([+-]?[0-9]+)\\.0+$', '\\1')", ident(col))


def _tab(schema: str, t: str) -> SQL:
    """schema.table, both quoted (the schema is real or syn, the table name comes from the spec)."""
    return compose("{}.{}", ident(schema), ident(t))


def _count(con, schema: str, t: str) -> int:
    return con.execute(compose("SELECT count(*) FROM {}", _tab(schema, t))).fetchone()[0]


def checks(spec_path: Path, location: str, syn_dir: Path) -> dict:
    """{check: (real, synthetic)} for the runner's domain items."""
    from relsynth.spec import load_spec
    spec = load_spec(str(spec_path))
    tables = [t for t, ts in spec["tables"].items() if ts.get("mode") != "skip"]
    con = _connect(location, Path(syn_dir), tables)
    out: dict = {}
    try:
        real = [t for t in tables if _has(con, "real", t)]
        both = [t for t in real if _has(con, "syn", t)]
        n_real = n_syn = 0
        for t in real:                  # a real table the run did not write: reported, and its rows count
            if t not in both:
                out[f"X0 table_missing|{t}"] = (0.0, 1.0)
                n_real += _count(con, "real", t)
        for t in both:
            nr = _count(con, "real", t)
            ns = _count(con, "syn", t)
            n_real, n_syn = n_real + nr, n_syn + ns
            pk = spec["tables"][t].get("primary_key")
            if isinstance(pk, str):
                vals = []
                for s, n in (("real", nr), ("syn", ns)):
                    d = con.execute(compose("SELECT count(DISTINCT {}) FROM {}", _txt(pk), _tab(s, t))).fetchone()[0]
                    vals.append(round(1 - d / n, 6) if n else 0.0)
                out[f"X1 pk_duplicates|{t}"] = tuple(vals)
            cols = [c for c in con.execute(compose("SELECT * FROM {} LIMIT 0", _tab("real", t))).fetchdf().columns]
            scols = set(con.execute(compose("SELECT * FROM {} LIMIT 0", _tab("syn", t))).fetchdf().columns)
            cols = [c for c in cols if c in scols]
            if cols and nr and ns:
                def shares(s, n, cols=cols, t=t):
                    sel = join(", ", (compose("count({})", ident(c)) for c in cols))
                    row = con.execute(compose("SELECT {} FROM {}", sel, _tab(s, t))).fetchone()
                    return [1 - v / n for v in row]
                r, s_ = shares("real", nr), shares("syn", ns)
                out[f"X6 null_share_mad|{t}"] = (None, round(sum(abs(a - b) for a, b in zip(r, s_)) / len(cols), 6))
        if n_real:
            out["X5 rows_ratio"] = (None, round(n_syn / n_real, 6))
        for rel in spec["relationships"]:
            c, p, ck, pk = rel["child"], rel["parent"], rel["child_key"], rel.get("parent_key")
            if c not in both or p not in both or not isinstance(ck, str) or not isinstance(pk, str):
                continue
            name = f"{c}.{ck}"
            vals, top = [], []
            for s in ("real", "syn"):
                n, orphans = con.execute(compose(
                    "SELECT count(*), count(*) FILTER (WHERE p.k IS NULL) FROM "
                    "(SELECT {} AS k FROM {} WHERE {} IS NOT NULL) ch "
                    "LEFT JOIN (SELECT DISTINCT {} AS k FROM {}) p USING (k)",
                    _txt(ck), _tab(s, c), ident(ck), _txt(pk), _tab(s, p))).fetchone()
                vals.append(round(orphans / n, 6) if n else 0.0)
                share = con.execute(compose(
                    "WITH f AS (SELECT {} AS k, count(*) AS n FROM {} WHERE {} IS NOT NULL "
                    "GROUP BY 1), r AS (SELECT n, row_number() OVER (ORDER BY n DESC) AS i, count(*) OVER () AS m "
                    "FROM f) SELECT sum(n) FILTER (WHERE i <= greatest(1, ceil(m * 0.01))) / sum(n) FROM r",
                    _txt(ck), _tab(s, c), ident(ck))).fetchone()[0]
                top.append(None if share is None else round(float(share), 6))
            out[f"X2 fk_orphans|{name}"] = tuple(vals)
            if c != p:
                real_top = top[0] if top[0] not in (0.0, 1.0) else None
                out[f"X4 fanout_top1pct|{name}"] = (real_top, top[1])
            else:
                out[f"X3 selfref_cycle|{name}"] = tuple(_cycle_share(con, s, c, pk, ck) for s in ("real", "syn"))
    finally:
        con.close()
    return out


def _cycle_share(con, schema: str, table: str, pk: str, ck: str) -> float | None:
    """Share of rows whose chain of parents comes back to a row it passed."""
    rows = con.execute(compose("SELECT {}, {} FROM {} LIMIT ?", _txt(pk), _txt(ck), _tab(schema, table)),
                       [LIMIT_SELFREF_ROWS + 1]).fetchall()
    if not rows or len(rows) > LIMIT_SELFREF_ROWS:
        return None
    parent = {k: v for k, v in rows if k is not None}
    state: dict = {}                       # 1 on the current path, 2 done (no cycle), 3 on a cycle
    for start in parent:
        path, u = [], start
        while u in parent and u not in state:
            state[u] = 1
            path.append(u)
            u = parent[u]
        cyc = u in state and state[u] == 1
        hit = path.index(u) if cyc else len(path)
        for i, v in enumerate(path):
            state[v] = 3 if cyc and i >= hit else 2
    return round(sum(1 for v in state.values() if v == 3) / len(parent), 6)
