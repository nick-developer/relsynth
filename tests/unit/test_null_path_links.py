# SPDX-License-Identifier: Apache-2.0
"""Lookup keys read through an optional link (`on_null_path: link`, Prop. 1900): the class of tables
where a key is a function of another key when that key is set and is its own link when it is not (a
medication given outside any admission still belongs to a patient; an online order with no store
still belongs to a sales region; a payment with no invoice still belongs to a customer).  Read
through the path alone, those rows lost the key (and every date offset from it)."""
from __future__ import annotations

import copy
import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.spec import SpecError, load_spec


def _hospital(tmp_path, n=240, seed=5):
    """Patients, admissions, medications given in an admission or outside one (a quarter, by a
    few patients), and lab results (a fact anchored on the lab item) with the same optional
    admission."""
    rng = np.random.default_rng(seed)
    year = rng.integers(2120, 2180, n)
    pats = pd.DataFrame({"pid": np.arange(1, n + 1), "anchor_year": year, "sex": rng.choice(["F", "M"], n)})
    adm = []
    for p, y in zip(pats.pid, year):
        for _ in range(int(rng.integers(1, 4))):
            t = pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=float(rng.uniform(0, 5 * 365)))
            adm.append((len(adm) + 1, p, t.strftime("%Y-%m-%d %H:%M:%S"), rng.choice(["ER", "ELECTIVE"])))
    adm = pd.DataFrame(adm, columns=["aid", "pid", "atime", "kind"])
    outpat = rng.choice(pats.pid, size=n // 6, replace=False)       # the patients treated outside admissions
    meds, labs = [], []
    for a, p, t in zip(adm.aid, adm.pid, adm.atime):
        for _ in range(int(rng.integers(2, 6))):
            mt = pd.Timestamp(t) + pd.Timedelta(hours=float(rng.uniform(0, 72)))
            meds.append((len(meds) + 1, a, p, mt.strftime("%Y-%m-%d %H:%M:%S"), rng.choice(["iv", "po"]),
                         float(rng.gamma(2, 5))))
        for _ in range(int(rng.integers(1, 4))):
            labs.append((len(labs) + 1, int(rng.integers(1, 9)), a, p, float(rng.normal(5, 1))))
    for p in outpat:
        y = int(pats.anchor_year[pats.pid == p].iloc[0])
        for _ in range(int(rng.integers(8, 20))):
            mt = pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=float(rng.uniform(0, 5 * 365)))
            meds.append((len(meds) + 1, None, p, mt.strftime("%Y-%m-%d %H:%M:%S"), "po", float(rng.gamma(2, 2))))
        for _ in range(int(rng.integers(2, 6))):
            labs.append((len(labs) + 1, int(rng.integers(1, 9)), None, p, float(rng.normal(4, 1))))
    meds = pd.DataFrame(meds, columns=["mid", "aid", "pid", "mtime", "route", "dose"])
    labs = pd.DataFrame(labs, columns=["lid", "item", "aid", "pid", "value"])
    items = pd.DataFrame({"item": np.arange(1, 9), "label": [f"test{i}" for i in range(1, 9)]})
    db = tmp_path / "hospital.db"
    with sqlite3.connect(db) as con:
        for name, d in [("patients", pats), ("admissions", adm), ("meds", meds), ("labs", labs), ("items", items)]:
            d.to_sql(name, con, index=False)
    return db


def _spec(db, link=True):
    on = {"on_null_path": "link"} if link else {}
    return {
        "version": 1, "name": "hospital", "source": {"kind": "sqlite", "path": str(db)},
        "tables": {
            "patients": {"role": "entity", "primary_key": "pid",
                         "columns": {"pid": {"type": "id"}, "anchor_year": {"type": "integer"},
                                     "sex": {"type": "categorical"}}},
            "admissions": {"role": "entity", "primary_key": "aid",
                           "columns": {"aid": {"type": "id"}, "pid": {"type": "id"},
                                       "atime": {"type": "datetime", "offset_from": "pid.anchor_year"},
                                       "kind": {"type": "categorical"}}},
            "meds": {"role": "entity", "primary_key": "mid",
                     "columns": {"mid": {"type": "id"}, "aid": {"type": "id", "nullable": True},
                                 "pid": {"type": "lookup", "lookup": "aid.pid", **on},
                                 "mtime": {"type": "datetime", "offset_from": "aid.atime",
                                           "offset_fallback": "pid.anchor_year"},
                                 "route": {"type": "categorical"}, "dose": {"type": "float"}}},
            "items": {"role": "entity", "mode": "copy", "primary_key": "item",
                      "columns": {"item": {"type": "id"}, "label": {"type": "categorical"}}},
            "labs": {"role": "fact", "primary_key": "lid", "fact": {"anchor": "item"},
                     "columns": {"lid": {"type": "id"}, "item": {"type": "id"},
                                 "aid": {"type": "id", "nullable": True},
                                 "pid": {"type": "lookup", "lookup": "aid.pid", **on},
                                 "value": {"type": "float"}}},
        },
        "relationships": [
            {"child": "admissions", "child_key": "pid", "parent": "patients", "parent_key": "pid"},
            {"child": "meds", "child_key": "aid", "parent": "admissions", "parent_key": "aid"},
            {"child": "meds", "child_key": "pid", "parent": "patients", "parent_key": "pid"},
            {"child": "labs", "child_key": "item", "parent": "items", "parent_key": "item"},
            {"child": "labs", "child_key": "aid", "parent": "admissions", "parent_key": "aid"},
            {"child": "labs", "child_key": "pid", "parent": "patients", "parent_key": "pid"},
        ],
    }


def _consistent(out, t):
    d = out[t].merge(out["admissions"][["aid", "pid"]].rename(columns={"pid": "apid"}), on="aid", how="left")
    has = d["aid"].notna()
    return bool((d.loc[has, "pid"].astype("Int64") == d.loc[has, "apid"].astype("Int64")).all())


@pytest.mark.slow
def test_lookup_key_drawn_where_its_path_is_null(tmp_path):
    db = _hospital(tmp_path)
    with sqlite3.connect(db) as con:
        src = {t: pd.read_sql(f"select * from {t}", con) for t in ("meds", "labs")}
    out = rs.run(_spec(db), write=False, privacy=False, seed=1, privacy_check=False).data
    pids = set(out["patients"]["pid"])
    for t in ("meds", "labs"):
        d, nopath = out[t], out[t]["aid"].isna()
        # the rows without an admission are kept at about the source share, and each has a patient
        assert abs(nopath.mean() - src[t]["aid"].isna().mean()) < 0.08, t
        assert nopath.any() and d.loc[nopath, "pid"].notna().all(), t
        assert set(d["pid"].dropna()) <= pids, t                     # referential integrity
        assert _consistent(out, t), t                                # rows with an admission: its patient
    m = out["meds"]
    assert m["mtime"].notna().all()                                  # the offset_fallback now has a base
    # concentrated on a few patients, as in the source (40 of 240 patients, 8-19 rows each)
    nopath = m["aid"].isna()
    per = nopath.sum() / m.loc[nopath, "pid"].nunique()
    src_per = src["meds"]["aid"].isna().sum() / src["meds"].loc[src["meds"]["aid"].isna(), "pid"].nunique()
    # (a uniform draw would spread the ~550 rows over most of the 240 patients)
    assert per > 0.4 * src_per
    assert m.loc[nopath, "pid"].nunique() < 0.5 * len(out["patients"])


def test_scoped_link_exposes_only_its_own_rows():
    """A link fitted on a subset of the child rows (Prop. 1900): only those rows are exposed in
    its rates and its likelihood, so the other rows' segments are not pushed by an absent edge."""
    from relsynth.relational import Entity, PairRel
    rng = np.random.default_rng(0)
    n1, n2 = 200, 20
    e1 = Entity("c", n1, 2, np.zeros((n1, 0)), np.zeros((n1, 0), np.int64), [])
    e2 = Entity("p", n2, 2, np.zeros((n2, 0)), np.zeros((n2, 0), np.int64), [])
    e1.z, e2.z = np.repeat([0, 1], n1 // 2), np.repeat([0, 1], n2 // 2)
    scope = np.zeros(n1, dtype=bool)
    scope[:20] = True                                   # 20 rows of segment 0 hold the link
    u = np.flatnonzero(scope)
    rel = PairRel("c.k", "edge", e1, e2, u, rng.integers(0, n2, len(u)), np.ones(len(u)))
    rel.set_scope(scope)
    rel.draw_params(rng)
    L = rel.loglik_rows(0)
    assert np.all(L[~scope] == 0)                       # rows outside the scope: no evidence
    # rate of segment 0 is about one edge per row and parent count, not diluted by the 80 others
    assert 0.5 < rel.eta[0].sum() * (n2 / 2) < 2
    st, _ = rel.merge_stats(e1.z, e2.z, 2, 2)
    assert st["n1"].tolist() == [20.0, 0.0]


@pytest.mark.slow
def test_default_leaves_the_key_null_as_before(tmp_path):
    db = _hospital(tmp_path)
    out = rs.run(_spec(db, link=False), write=False, privacy=False, seed=1, privacy_check=False).data
    m = out["meds"]
    assert m.loc[m["aid"].isna(), "pid"].isna().all()
    assert m.loc[m["aid"].isna(), "mtime"].isna().all()


def test_source_audit_counts_only_rows_with_a_path():
    from relsynth.prepare import lookup_column
    spec = {"tables": {"p": {"primary_key": "pid", "columns": {"pid": {"type": "id"}}},
                       "a": {"primary_key": "aid", "columns": {"aid": {"type": "id"}, "pid": {"type": "id"}}},
                       "m": {"columns": {"aid": {"type": "id"},
                                         "pid": {"type": "lookup", "lookup": "aid.pid", "on_null_path": "link"}}}},
            "relationships": [{"child": "a", "child_key": "pid", "parent": "p", "parent_key": "pid",
                               "kind": "many_to_one", "name": "a.pid"},
                              {"child": "m", "child_key": "aid", "parent": "a", "parent_key": "aid",
                               "kind": "many_to_one", "name": "m.aid"},
                              {"child": "m", "child_key": "pid", "parent": "p", "parent_key": "pid",
                               "kind": "many_to_one", "name": "m.pid"}]}
    out = {"p": pd.DataFrame({"pid": [1, 2, 3]}), "a": pd.DataFrame({"aid": [10, 20], "pid": [1, 2]})}
    m = pd.DataFrame({"aid": [10, None, 20, None], "pid": [9, 3, 9, None]})
    out["m"] = m
    v = lookup_column(spec, "m", "pid", m, out)
    assert list(v[[0, 2]]) == [1, 2]              # read through the admission, whatever the row held
    assert v[1] == 3 and pd.isna(v[3])            # kept where the admission is null
    spec["tables"]["m"]["columns"]["pid"].pop("on_null_path")
    v0 = lookup_column(spec, "m", "pid", m, out)
    assert pd.isna(v0[1]) and pd.isna(v0[3])


@pytest.mark.parametrize("change, msg", [
    (lambda c, s: c.update(on_null_path="draw"), "must be null or link"),
    (lambda c, s: c.update(type="id"), "needs a lookup column"),
    (lambda c, s: c.update(map={"1": "x"}), "cannot be used with map"),
    (lambda c, s: s["relationships"].pop(2), "needs a relationship"),
])
def test_on_null_path_is_validated(tmp_path, change, msg):
    spec = copy.deepcopy(_spec(tmp_path / "x.db"))
    change(spec["tables"]["meds"]["columns"]["pid"], spec)
    with pytest.raises(SpecError) as e:
        load_spec(spec)
    assert msg in str(e.value)


@pytest.mark.slow
def test_run_warns_when_the_source_holds_keys_on_null_paths(tmp_path):
    db = _hospital(tmp_path)
    log = rs.run(_spec(db, link=False), write=False, privacy=False, seed=1, privacy_check=False).model.synthesizer.log
    warn = [w for w in log["warnings"] if "on_null_path: link" in w]
    assert any(w.startswith("meds.pid:") for w in warn) and any(w.startswith("labs.pid:") for w in warn)
    log1 = rs.run(_spec(db), write=False, privacy=False, seed=1, privacy_check=False).model.synthesizer.log
    assert not [w for w in log1["warnings"] if "on_null_path: link" in w]


# ---- links within the row's own key (`within`, Prop. 1901): the class of rows that hang from one
# parent and name an optional second parent that must belong to the first (a lab result's
# admission among its patient's admissions, an order's delivery address among its customer's
# addresses, a claim's policy among its holder's policies)

def _within_spec(db, within=True):
    s = _spec(db, link=False)
    labs = s["tables"]["labs"]
    labs["fact"] = {"anchor": "pid", "partner": "item"}
    labs["columns"]["pid"] = {"type": "id"}
    for r in s["relationships"]:
        if r["child"] == "labs" and r["child_key"] == "aid" and within:
            r["within"] = "pid"
    return s


@pytest.mark.slow
def test_within_keeps_the_parent_among_the_rows_own_key(tmp_path):
    db = _hospital(tmp_path)
    with sqlite3.connect(db) as con:
        src = pd.read_sql("select * from labs", con)
    out = rs.run(_within_spec(db, within=False), write=False, privacy=False, seed=1, privacy_check=False).data
    assert not _consistent(out, "labs")                    # drawn independently, most rows mismatch
    run = rs.run(_within_spec(db), write=False, privacy=False, seed=1, privacy_check=False)
    out = run.data
    assert _consistent(out, "labs")
    labs = out["labs"]
    assert labs["aid"].isna().any() and labs["aid"].notna().mean() > 0.5
    assert abs(labs["aid"].isna().mean() - src["aid"].isna().mean()) < 0.15
    assert set(labs["aid"].dropna()) <= set(out["admissions"]["aid"])


def test_within_redraw_is_idempotent_and_nulls_keys_without_parents():
    from types import SimpleNamespace

    from relsynth.engine import Synthesizer
    fake = SimpleNamespace(
        spec={"tables": {"a": {"primary_key": "aid"}},
              "relationships": [{"child": "f", "child_key": "aid", "parent": "a", "name": "f.aid",
                                 "within": {"pid": "pid"}}]},
        rng=np.random.default_rng(0), sample_log={})
    out = {"a": pd.DataFrame({"aid": [10, 11, 20], "pid": [1, 1, 2]})}
    df = pd.DataFrame({"pid": [1, 1, 2, 3, 2], "aid": [10, 20, 11, 10, None]})
    got = Synthesizer._within_links(fake, "f", df.copy(), out)
    assert got["aid"].iloc[0] == 10                                   # matching rows are kept
    assert got["aid"].iloc[1] in (10, 11) and got["aid"].iloc[2] == 20  # moved into their own key
    assert pd.isna(got["aid"].iloc[3]) and pd.isna(got["aid"].iloc[4])  # no parent of key 3; null kept
    assert fake.sample_log["within_redrawn"]["f.aid"] == 3
    again = Synthesizer._within_links(fake, "f", got.copy(), out)
    assert [None if pd.isna(x) else x for x in again["aid"]] == [None if pd.isna(x) else x for x in got["aid"]]
    assert fake.sample_log["within_redrawn"]["f.aid"] == 3            # nothing redrawn the second time


@pytest.mark.parametrize("within, msg", [
    ("nope", "is not another column"),
    ("aid", "is not another column"),
    ({"pid": "nope"}, "is not a column of admissions"),
    ({"pid": "pid", "item": "item"}, "one {column: parent column} pair"),
    ({"pid": ["pid"]}, "must be column names"),
])
def test_within_is_validated(tmp_path, within, msg):
    spec = _within_spec(tmp_path / "x.db")
    next(r for r in spec["relationships"] if r["child"] == "labs" and r["child_key"] == "aid")["within"] = within
    with pytest.raises(SpecError) as e:
        load_spec(spec)
    assert msg in str(e.value)


def test_within_refuses_keys_computed_after_the_redraw(tmp_path):
    """within runs before lookups and offsets: a link or own key they compute is refused."""
    spec = _within_spec(tmp_path / "x.db")
    spec["tables"]["labs"]["columns"]["pid"] = {"type": "lookup", "lookup": "aid.pid"}
    spec["relationships"] = [r for r in spec["relationships"] if not (r["child"] == "labs" and r["child_key"] == "pid")]
    spec["tables"]["labs"]["fact"] = {"anchor": "item"}
    with pytest.raises(SpecError, match="own key pid is a lookup column"):
        load_spec(spec)


def test_within_and_on_null_path_survive_the_ir_round_trip(tmp_path):
    from relsynth import ir
    spec = _within_spec(tmp_path / "x.db")
    spec["tables"]["meds"]["columns"]["pid"]["on_null_path"] = "link"
    back, lost = ir.lower(ir.lift(load_spec(copy.deepcopy(spec))))
    assert not lost
    assert back["tables"]["meds"]["columns"]["pid"].get("on_null_path") == "link"
    r = next(r for r in back["relationships"] if r["child"] == "labs" and r["child_key"] == "aid")
    assert r.get("within") == {"pid": "pid"}


@pytest.mark.parametrize("change, msg", [
    (lambda s: s.setdefault("rules", []).append({"table": "labs", "type": "derive", "expr": "aid = item"}),
     "the link aid is computed"),
    (lambda s: s["tables"]["labs"].__setitem__("unique", [["aid", "item"]]), "part of a unique key"),
])
def test_within_refuses_computed_or_unique_links(tmp_path, change, msg):
    spec = _within_spec(tmp_path / "x.db")
    change(spec)
    with pytest.raises(SpecError, match=msg):
        load_spec(spec)
