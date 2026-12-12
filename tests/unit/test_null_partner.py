# SPDX-License-Identifier: Apache-2.0
"""Facts whose partner link is optional: rows with a NULL partner key are modelled
as rows without a partner (facts.null_partner, Prop. 1843), not left out."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest


def _header_detail_db(path, n=600, seed=0, header_nurse=True, headers=1, unique=False):
    """emar (anchor) -> detail <- pharmacy (partner): each emar row has `headers` header
    rows (or 1 to `headers`; no pharmacy, a status) and one to three detail rows (a
    pharmacy, a dose); unique declares UNIQUE (emar_id, pharmacy_id)."""
    rng = np.random.default_rng(seed)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ward (ward_id INTEGER PRIMARY KEY, kind TEXT)")
    con.execute("CREATE TABLE nurse (nurse_id INTEGER PRIMARY KEY, grade TEXT)")
    con.execute("CREATE TABLE pharmacy (pharmacy_id INTEGER PRIMARY KEY, drug TEXT, strength REAL)")
    con.execute("CREATE TABLE emar (emar_id INTEGER PRIMARY KEY, ward_id INTEGER REFERENCES ward(ward_id), route TEXT)")
    con.execute("CREATE TABLE detail (detail_id INTEGER PRIMARY KEY, emar_id INTEGER REFERENCES emar(emar_id), "
                "pharmacy_id INTEGER REFERENCES pharmacy(pharmacy_id), nurse_id INTEGER REFERENCES nurse(nurse_id), "
                "status TEXT, dose REAL" + (", UNIQUE (emar_id, pharmacy_id))" if unique else ")"))
    con.executemany("INSERT INTO ward VALUES (?, ?)", [(i, str(rng.choice(["icu", "gen"]))) for i in range(20)])
    con.executemany("INSERT INTO nurse VALUES (?, ?)", [(i, str(rng.choice(["a", "b"]))) for i in range(10)])
    con.executemany("INSERT INTO pharmacy VALUES (?, ?, ?)",
                    [(i, f"d{i % 15}", float(rng.gamma(2, 5))) for i in range(200)])
    con.executemany("INSERT INTO emar VALUES (?, ?, ?)",
                    [(i, int(rng.integers(0, 20)), str(rng.choice(["iv", "po"]))) for i in range(n)])
    rows, j = [], 0
    for i in range(n):
        # the header row is signed by a senior nurse (0-2), detail rows by any nurse
        for _ in range(1 if headers == 1 else int(rng.integers(1, headers + 1))):
            nurse = int(rng.integers(0, 3)) if header_nurse else None
            rows.append((j, i, None, nurse, str(rng.choice(["given", "held", "refused"], p=[.8, .15, .05])), None))
            j += 1
        for ph in rng.choice(200, int(rng.integers(1, 4)), replace=not unique):
            rows.append((j, i, int(ph), int(rng.integers(0, 10)), None, float(np.round(rng.gamma(2, 3), 1))))
            j += 1
    con.executemany("INSERT INTO detail VALUES (?, ?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    return f"sqlite:{path}"


def _shares(df):
    # the two kinds' attribute patterns: a few cross-overs come from the Dirichlet prior
    # of the segment marginals (dirichlet_prior), which puts a little mass on every level
    return {"rows": len(df), "null_partner": float(df["pharmacy_id"].isna().mean()),
            "header_per_anchor": float(df["pharmacy_id"].isna().groupby(df["emar_id"]).sum().mean()),
            "status_with_partner": int((df["status"].notna() & df["pharmacy_id"].notna()).sum()),
            "dose_without_partner": int((df["dose"].notna() & df["pharmacy_id"].isna()).sum()),
            "junior_on_header": float((df.loc[df["pharmacy_id"].isna(), "nurse_id"].astype(float) >= 3).mean())
            if df["pharmacy_id"].isna().any() else 0.0}


@pytest.mark.parametrize("mode,pushdown", [("model", "off"), ("model", "on"), ("drop", "off")])
def test_null_partner_rows(tmp_path, mode, pushdown):
    import relsynth as rs
    src = _header_detail_db(tmp_path / "hd.db")
    spec = rs.introspect(src, name="hd").set("synthesis.facts.null_partner", mode)
    spec = spec.set("synthesis.pushdown.mode", pushdown).set("synthesis.pushdown.sample_rows", 500)
    assert spec.raw["tables"]["detail"]["fact"]["partner"] == "pharmacy"
    model = rs.fit(spec)
    syn = model.sample()["detail"]
    real = pd.read_sql("SELECT * FROM detail", sqlite3.connect(tmp_path / "hd.db"))
    r, s = _shares(real), _shares(syn)
    if mode == "drop":                                     # 2.2: the header rows are lost
        assert s["null_partner"] == 0
        return
    assert abs(s["null_partner"] - r["null_partner"]) < 0.03
    assert s["header_per_anchor"] == pytest.approx(1.0, abs=0.02)   # exactly one in the source
    assert s["status_with_partner"] + s["dose_without_partner"] <= 0.005 * s["rows"]
    assert s["junior_on_header"] < 0.05                    # the extra link's law given a missing partner
    assert "null_partner" in model.log["decisions"]["detail"]


def test_extra_key_null_only_without_a_partner(tmp_path):
    """The extra link is NULL on every row without a partner and set on every row with
    one: the law given no partner keeps its own null level."""
    import relsynth as rs
    src = _header_detail_db(tmp_path / "hd.db", header_nurse=False)
    syn = rs.fit(rs.introspect(src, name="hd")).sample()["detail"]
    head = syn["pharmacy_id"].isna()
    assert head.any()
    assert syn.loc[head, "nurse_id"].isna().mean() > 0.95
    assert syn.loc[~head, "nurse_id"].notna().all()


def test_pushdown_sample_without_null_partner_rows(tmp_path):
    """With push-down, a sample that holds no row without a partner cannot fit their
    attributes: they are left out with a warning, not drawn from the table's marginals."""
    import relsynth as rs
    con_path = tmp_path / "hd.db"
    src = _header_detail_db(con_path, n=300)
    con = sqlite3.connect(con_path)          # only 3 rows without a partner in about 900
    con.execute("DELETE FROM detail WHERE pharmacy_id IS NULL AND emar_id >= 3")
    con.commit()
    con.close()
    spec = rs.introspect(src, name="hd").set("synthesis.pushdown.mode", "on").set("synthesis.pushdown.sample_rows", 50)
    fit = rs.fit(spec)
    syn = fit.sample()["detail"]
    assert "null_partner" not in fit.log["decisions"].get("detail", {})
    assert any("left out of the model: the sample holds none" in w for w in fit.log["warnings"])
    assert syn["pharmacy_id"].notna().all()


@pytest.mark.parametrize("headers", [1, 3])
def test_unique_key_with_a_null_partner(tmp_path, headers):
    """UNIQUE (anchor, partner): when the source repeats (anchor, NULL), as SQL allows
    (NULLs distinct), the rows without a partner are kept; when it never does, at most
    one row without a partner per anchor is kept (NULLs equal, as SQL Server)."""
    import relsynth as rs
    src = _header_detail_db(tmp_path / "hd.db", headers=headers, unique=True)
    spec = rs.introspect(src, name="hd")
    assert ["emar_id", "pharmacy_id"] in spec.raw["tables"]["detail"].get("unique", [])
    syn = rs.fit(spec).sample()["detail"]
    # emar_id 0 reads as an unknown member: its rows are drawn by the unknown-row step,
    # which does not check unique keys (outside this test)
    syn = syn[syn["emar_id"] != 0]
    real = pd.read_sql("SELECT * FROM detail WHERE emar_id <> 0", sqlite3.connect(tmp_path / "hd.db"))
    r, s = _shares(real), _shares(syn)
    assert not syn.dropna(subset=["pharmacy_id"]).duplicated(["emar_id", "pharmacy_id"]).any()
    if headers == 1:
        assert not syn[syn["pharmacy_id"].isna()].duplicated("emar_id").any()
    else:
        assert abs(s["header_per_anchor"] - r["header_per_anchor"]) < 0.1, (r, s)
        assert abs(s["null_partner"] - r["null_partner"]) < 0.03, (r, s)


@pytest.mark.skipif(__import__("sys").platform != "linux", reason="forked process executor")
def test_rows_without_a_partner_do_not_depend_on_the_worker_count(tmp_path):
    """The bootstrap weights of the no-partner count law come from a stream keyed by the fact and segment, not
    from whichever partition reaches the segment first in a worker."""
    import relsynth as rs
    src = _header_detail_db(tmp_path / "hd.db", headers=3)
    spec = rs.introspect(src, name="hd").set("synthesis.runtime.partition_rows", 150)
    model = rs.fit(spec.set("synthesis.runtime.executor", "process"))
    assert model.synthesizer.fact_info["detail"]["null2"]["count_dp"]
    outs = []
    for w in (1, 3):
        model.synthesizer.cfg["runtime"]["workers"] = w
        outs.append(model.sample(dataset=0)["detail"])
    pd.testing.assert_frame_equal(outs[0], outs[1])


def test_count_law_names_cannot_collide_across_kinds():
    """A fact named like another fact's null-partner law (or an edge) keeps its own bootstrap stream."""
    from types import SimpleNamespace

    from relsynth.runtime.streams import KeyedRunCache

    a, b, c, d = object(), object(), object(), object()
    syn = SimpleNamespace(
        fact_info={"x": {"count_dp": a, "null2": {"count_dp": b}}, "x#null_partner": {"count_dp": c}},
        edge_info={"x": {"count_dp": d}})
    cache = KeyedRunCache(SimpleNamespace(mode="keyed", store={}), seed=1, index=0).bind(syn)
    labels = [cache._label(("dp", id(o), 0)) for o in (a, b, c, d)]
    assert len(set(labels)) == 4
    assert cache._label(("dp", id(b), 0)) == cache._label(("dp", id(b), 0))
