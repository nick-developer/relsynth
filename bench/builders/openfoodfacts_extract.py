# SPDX-License-Identifier: Apache-2.0
"""An extract of the Open Food Facts product database (ODbL; contents DbCL) (G7).

    python openfoodfacts_extract.py food.parquet OUTDIR [ROWS]

The Hugging Face Parquet export (8 GB, one row per product) is read with DuckDB
and ROWS products (default 200,000; one row per barcode, the latest when the
export repeats one; a fixed hash order, so the same file gives the same extract) are written to OUTDIR/product.parquet with the scalar and
long-text columns, and OUTDIR/product_tag.parquet with one row per product and
category tag (the nested list as a child table).  Derived databases are ODbL:
the harness keeps them in the ignored cache and publishes aggregates only.  Run with the
interpreter that has relsynth installed (the bench harness does), for relsynth.sqltext.
"""
import sys
from pathlib import Path

import duckdb

from relsynth.sqltext import SQL, compose, ident, join, literal


def main(argv: list[str]) -> None:
    src, out = Path(argv[1]), Path(argv[2])
    rows = int(argv[3]) if len(argv) > 3 else 200_000
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    cols = {r[0]: r[1] for r in con.execute(compose("DESCRIBE SELECT * FROM read_parquet({})", literal(src))).fetchall()}
    scalar = [c for c, t in cols.items() if not t.endswith("[]") and not t.startswith(("STRUCT", "MAP"))
              and c != "code"]
    # the export repeats some barcodes: one row per code, or the extract has no key (introspect then leaves
    # both tables out of the draft)
    latest = SQL("last_modified_t DESC NULLS LAST, " if "last_modified_t" in cols else "")
    con.execute(compose("CREATE TABLE pick AS SELECT * FROM read_parquet({}) AS f WHERE code IS NOT NULL "
                        "QUALIFY row_number() OVER (PARTITION BY code ORDER BY {}md5(CAST(f AS VARCHAR))) = 1 "
                        "ORDER BY hash(code), code LIMIT {}", literal(src), latest, literal(int(rows))))
    sel = join(", ", (ident(c) for c in scalar))
    con.execute(compose("COPY (SELECT code, {} FROM pick ORDER BY code) TO {} (FORMAT parquet)",
                        sel, literal(out / "product.parquet")))
    if "categories_tags" in cols:
        con.execute(compose("COPY (SELECT code, unnest(categories_tags) AS tag FROM pick ORDER BY code, tag) "
                            "TO {} (FORMAT parquet)", literal(out / "product_tag.parquet")))
    for f in sorted(out.glob("*.parquet")):
        print(f.stem, con.execute(compose("SELECT count(*) FROM read_parquet({})", literal(f))).fetchone()[0], "rows")


if __name__ == "__main__":
    main(sys.argv)
