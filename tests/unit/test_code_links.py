# SPDX-License-Identifier: Apache-2.0
"""Links of an entity to a small copied code list drawn with the row's attributes
(structure.code_links: attributes).

Class: entities whose foreign key names a row of a small public code list (a product's subcategory,
an employee's department, a track's genre) and whose own attributes depend on that code. Drawn as a
link, the code is chosen from the segment's share of each code row independently of the row's
attributes, so a segment that mixes codes mixes their attributes (AdventureWorks bikes with the cost
of gloves). Drawn as an attribute, the code keeps its dependence on the other columns.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
import pandas as pd
from scipy.stats import spearmanr

import relsynth as rs


def _catalogue_db(tmp_path, n_codes=30, per_code=12, seed=5):
    """Code rows with a price level; products of a code cost about its level; sales favour cheap codes."""
    rng = np.random.default_rng(seed)
    level = np.round(np.exp(rng.uniform(0, 6, n_codes)), 2)
    codes = pd.DataFrame({"code_id": np.arange(1, n_codes + 1), "code_name": [f"c{i}" for i in range(n_codes)],
                          "level": level})
    rows = []
    for c in range(n_codes):
        for _ in range(per_code):
            rows.append((c + 1, float(level[c] * rng.lognormal(0, 0.08)), str(rng.choice(["red", "blue", "black"]))))
    prod = pd.DataFrame(rows, columns=["code_id", "cost", "color"])
    prod.insert(0, "product_id", np.arange(1, len(prod) + 1))
    w = 1.0 / prod["cost"].to_numpy()
    sales = pd.DataFrame({"sale_id": np.arange(1, 6001),
                          "product_id": rng.choice(prod["product_id"], size=6000, p=w / w.sum())})
    db = tmp_path / "catalogue.db"
    with sqlite3.connect(db) as con:
        codes.to_sql("code", con, index=False)
        prod.to_sql("product", con, index=False)
        sales.to_sql("sale", con, index=False)
    return db, codes


def _catalogue_spec(db, mode):
    return {"version": 1, "name": "cat", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {
                "code": {"role": "entity", "primary_key": "code_id", "mode": "copy",
                         "columns": {"code_id": {"type": "id"}, "code_name": {"type": "categorical"},
                                     "level": {"type": "float"}}},
                "product": {"role": "entity", "primary_key": "product_id",
                            "columns": {"product_id": {"type": "id"}, "code_id": {"type": "id"},
                                        "cost": {"type": "float"}, "color": {"type": "categorical"}}},
                "sale": {"role": "fact", "primary_key": "sale_id",
                         "columns": {"sale_id": {"type": "id"}, "product_id": {"type": "id"}}}},
            "relationships": [{"child": "product", "child_key": "code_id", "parent": "code", "parent_key": "code_id"},
                              {"child": "sale", "child_key": "product_id", "parent": "product",
                               "parent_key": "product_id"}],
            "synthesis": {"structure": {"code_links": mode}}}


def _cost_code_dependence(prod, codes):
    lv = prod["code_id"].map(codes.set_index("code_id")["level"]).astype(float)
    return spearmanr(lv, prod["cost"].astype(float)).correlation


def test_a_code_drawn_with_the_attributes_keeps_its_dependence_on_them(tmp_path):
    db, codes = _catalogue_db(tmp_path)
    src = pd.read_sql("select * from product", sqlite3.connect(db))
    real = _cost_code_dependence(src, codes)
    got = {}
    for mode in ("segments", "attributes"):
        out = rs.run(_catalogue_spec(db, mode), write=False, privacy=False, seed=1).data
        p = out["product"]
        # every code is a key of the copied code list, with the key's own type
        assert p["code_id"].dropna().isin(codes["code_id"]).all()
        assert {type(x) for x in p["code_id"].dropna()} <= {int, np.int64}
        assert out["sale"]["product_id"].isin(p["product_id"]).all()
        got[mode] = _cost_code_dependence(p, codes)
    assert real > 0.99
    # by segment the code is drawn apart from the cost; with the attributes it follows it
    assert got["attributes"] > got["segments"] + 0.05
    assert got["attributes"] > 0.9


def test_default_and_unsuitable_links_keep_the_link_model(tmp_path):
    db, _ = _catalogue_db(tmp_path, n_codes=24, per_code=12)
    spec = _catalogue_spec(db, "attributes")
    m = rs.fit(spec, seed=1)
    assert m.synthesizer.code_links == {"product": {"code_id"}}
    assert m.log["decisions"]["product"]["code links as attributes"] == ["code_id"]
    # a code list longer than code_links_max_levels keeps the link model, as does the default
    spec["synthesis"]["structure"]["code_links_max_levels"] = 23
    assert rs.fit(spec, seed=1).synthesizer.code_links == {}
    spec["synthesis"]["structure"] = {}
    assert rs.fit(spec, seed=1).synthesizer.code_links == {}


def test_code_links_survive_model_export_and_replica(tmp_path):
    import json

    from relsynth.replica import generate
    db, codes = _catalogue_db(tmp_path, n_codes=24, per_code=10)
    rs.export_model(_catalogue_spec(db, "attributes"), tmp_path / "m", formats=("json",), draws=1,
                    replica_check=False)
    model = json.loads(next((tmp_path / "m").glob("*.json")).read_text())
    assert model["structure"]["entities"]["product"]["code_links"] == {"code_id": "code"}
    p = generate(model, seed=2, reference={"code": codes})["product"]
    assert p["code_id"].dropna().isin(codes["code_id"]).all() and p["code_id"].notna().mean() > 0.9


def test_rows_redrawn_by_a_rule_keep_code_keys_of_the_parent_type(tmp_path):
    # a check rule on the product's attributes redraws rows after the links are set; the redrawn code is a
    # text level of the attribute model and must come back as the code row's key before later steps
    # (aggregates, scenarios, late rules) join on it
    db, codes = _catalogue_db(tmp_path)
    spec = _catalogue_spec(db, "attributes")
    spec["rules"] = [{"table": "product", "type": "check", "expr": "(code_id > 15) | (cost < 100)"}]
    syn = rs.fit(spec, seed=1).synthesizer
    out = syn.sample()
    for p in (syn.internal_out["product"], out["product"]):
        assert p["code_id"].dropna().isin(codes["code_id"]).all()
        assert {type(x) for x in p["code_id"].dropna()} <= {int, np.int64}


def _staff_db(tmp_path, seed=2):
    """Staff with a territory: 24 territories of one to three sales staff each, most staff in the
    head-office territory (AdventureWorks DimEmployee, with more territories than a stratification
    takes); salary depends on the territory."""
    rng = np.random.default_rng(seed)
    terr = pd.DataFrame({"territory_id": np.arange(1, 26), "region": [f"r{i}" for i in range(25)]})
    sizes = [int(x) for x in rng.integers(1, 4, 24)] + [282]
    rows = [(t + 1, float(rng.normal(50 + 5 * t, 3)), t < 24) for t, n in enumerate(sizes) for _ in range(n)]
    staff = pd.DataFrame(rows, columns=["territory_id", "salary", "sales"])
    staff.insert(0, "staff_id", np.arange(1, len(staff) + 1))
    db = tmp_path / "staff.db"
    with sqlite3.connect(db) as con:
        terr.to_sql("territory", con, index=False)
        staff.to_sql("staff", con, index=False)
    return db, terr


def _staff_spec(db):
    return {"version": 1, "name": "staff", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {
                "territory": {"role": "entity", "primary_key": "territory_id", "mode": "copy",
                              "columns": {"territory_id": {"type": "id"}, "region": {"type": "categorical"}}},
                "staff": {"role": "entity", "primary_key": "staff_id",
                          "columns": {"staff_id": {"type": "id"}, "territory_id": {"type": "id"},
                                      "salary": {"type": "float"}, "sales": {"type": "boolean"}}}},
            "relationships": [{"child": "staff", "child_key": "territory_id", "parent": "territory",
                               "parent_key": "territory_id"}],
            "synthesis": {"structure": {"code_links": "attributes"}}}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rare_codes_keep_the_source_participation(tmp_path, seed):
    # every territory has staff in the source; drawn as an attribute, the rare territories got no row in
    # many draws (AdventureWorks: 2 to 4 of 11 sales territories without an employee); the participation
    # moves now cover code links too
    db, terr = _staff_db(tmp_path)
    syn = rs.fit(_staff_spec(db), seed=seed).synthesizer
    assert syn.code_links == {"staff": {"territory_id"}}
    s = syn.sample()["staff"]
    assert set(terr["territory_id"]) <= set(s["territory_id"].dropna())


def test_a_code_list_that_stratifies_the_entity_keeps_the_link_model(tmp_path):
    # 11 territories (<= segments.stratify_max_levels): the entity's strata are its territories, so the
    # link is fixed by them and not also drawn as an attribute
    db, _ = _catalogue_db(tmp_path, n_codes=11, per_code=30)
    syn = rs.fit(_catalogue_spec(db, "attributes"), seed=1).synthesizer
    assert syn.code_links == {} and syn.strata_info["product"]["by"] == ["code_id"]


def test_a_primary_key_that_names_a_code_row_keeps_the_link_model(tmp_path):
    # a one-to-one extension of a code list (the entity's key is the code's key): the key is not an
    # attribute, so it is not inserted twice
    db, codes = _catalogue_db(tmp_path, n_codes=30)
    rng = np.random.default_rng(3)
    with sqlite3.connect(db) as con:
        pd.DataFrame({"code_id": codes["code_id"], "note": rng.choice(["x", "y", "z"], len(codes)),
                      "size": rng.normal(10, 2, len(codes))}).to_sql("code_ext", con, index=False)
    spec = _catalogue_spec(db, "attributes")
    spec["tables"]["code_ext"] = {"role": "entity", "primary_key": "code_id",
                                  "columns": {"code_id": {"type": "id"}, "note": {"type": "categorical"},
                                              "size": {"type": "float"}}}
    spec["relationships"].append({"child": "code_ext", "child_key": "code_id", "parent": "code",
                                  "parent_key": "code_id"})
    spec["synthesis"]["segments"] = {"stratify": "none"}
    m = rs.fit(spec, seed=1)
    assert "code_ext" not in m.synthesizer.code_links
    out = rs.run(spec, write=False, privacy=False, seed=1).data
    assert out["code_ext"].columns.tolist().count("code_id") == 1


def test_a_unique_code_link_stays_unique_after_rule_redraws(tmp_path):
    # rows redrawn by a rule come back as text levels; they are mapped to the code keys before the
    # unique check compares them with the kept rows (10 and "10" are one key)
    db, codes = _catalogue_db(tmp_path, n_codes=40, per_code=2)
    rng = np.random.default_rng(7)
    with sqlite3.connect(db) as con:
        prod = pd.read_sql("select * from product", con)
        # two products per code in two different colours of six: (code, colour) is unique in the source
        prod["color"] = np.concatenate([rng.choice(["c0", "c1", "c2", "c3", "c4", "c5"], 2, replace=False)
                                        for _ in range(40)])
        prod.to_sql("product", con, index=False, if_exists="replace")
    spec = _catalogue_spec(db, "attributes")
    spec["tables"]["product"]["unique"] = [["code_id", "color"]]
    spec["rules"] = [{"table": "product", "type": "check", "expr": "(code_id > 15) | (cost < 100)"}]
    out = rs.fit(spec, seed=1).synthesizer.sample()
    p = out["product"].dropna(subset=["code_id"])
    assert {type(x) for x in p["code_id"]} <= {int, np.int64}
    assert not p.duplicated(["code_id", "color"]).any()


def test_rows_redrawn_by_a_late_rule_keep_code_keys_of_the_parent_type(tmp_path):
    # a late rule (it reads a parent's aggregate, so it is enforced after every table is drawn) redraws a
    # review's attributes, its topic code among them; the redrawn levels must come back as topic keys
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_late_rules_unique_links import _late_viol, _shop
    spec = _shop(tmp_path)
    rng = np.random.default_rng(7)
    with sqlite3.connect(spec["source"]["path"]) as con:
        r = pd.read_sql("select * from review", con)
        r["topic_id"] = rng.integers(1, 31, len(r))
        r["stars"] = np.clip(np.round(r["topic_id"] / 7 + rng.normal(0, .4, len(r))), 1, 5).astype(int)
        r.to_sql("review", con, index=False, if_exists="replace")
        pd.DataFrame({"topic_id": np.arange(1, 31), "topic": [f"t{i}" for i in range(30)]}).to_sql("topic", con,
                                                                                                    index=False)
    spec["tables"]["topic"] = {"role": "entity", "primary_key": "topic_id", "mode": "copy",
                               "columns": {"topic_id": {"type": "id"}, "topic": {"type": "categorical"}}}
    spec["tables"]["review"]["columns"]["topic_id"] = {"type": "id"}
    spec["relationships"].append({"child": "review", "child_key": "topic_id", "parent": "topic",
                                  "parent_key": "topic_id"})
    spec["synthesis"]["structure"] = {"code_links": "attributes"}
    m = rs.fit(spec, seed=1)
    syn = m.synthesizer
    assert syn.code_links == {"review": {"topic_id"}}
    out = m.sample().to_dict()
    assert syn.sample_log["late_rules"]["review"]["redrawn"] > 0 and _late_viol(out) == 0
    for p in (syn.internal_out["review"], out["review"]):
        assert p["topic_id"].dropna().isin(range(1, 31)).all()
        assert {type(x) for x in p["topic_id"].dropna()} <= {int, np.int64}
