# SPDX-License-Identifier: Apache-2.0
"""fact.null_anchor: keep (Prop. 1902): fact rows whose anchor key is null (a lab result taken
outside any admission, an ED visit that led to none) are modelled with the orphan rows and
returned with a null anchor, instead of being left out."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs
from relsynth.spec import SpecError, load_spec

from test_null_path_links import _hospital, _spec  # noqa: E402  (tests/unit is on sys.path)


def _labs_spec(db, keep=True, link=True):
    s = _spec(db, link=link)
    s["tables"]["labs"]["fact"] = {"anchor": "admissions", **({"null_anchor": "keep"} if keep else {})}
    return s


def _src(db):
    with sqlite3.connect(db) as con:
        return pd.read_sql("select * from labs", con)


@pytest.mark.slow
def test_null_anchor_rows_are_kept_with_their_share(tmp_path):
    db = _hospital(tmp_path)
    src = _src(db)
    out = rs.run(_labs_spec(db), write=False, privacy=False, seed=1, privacy_check=False).data
    labs, pats = out["labs"], set(out["patients"]["pid"])
    none = labs["aid"].isna()
    # the source's share of rows without an admission, within sampling error
    assert abs(none.mean() - src["aid"].isna().mean()) < 0.05
    # the other link stays valid, and the patient (on_null_path: link) is set on every such row
    assert labs["item"].notna().all() and labs.loc[none, "pid"].notna().all()
    assert set(labs.loc[none, "pid"]) <= pats
    # rows with an admission still read their patient through it
    adm = out["admissions"].set_index("aid")["pid"]
    has = ~none
    assert (labs.loc[has, "pid"].to_numpy() == adm.reindex(labs.loc[has, "aid"]).to_numpy()).all()
    # the rows' own column keeps its law in those rows (lower values outside admissions)
    assert abs(labs.loc[none, "value"].mean() - src.loc[src["aid"].isna(), "value"].mean()) < 0.4
    # primary keys stay unique across both kinds of rows
    assert labs["lid"].is_unique


@pytest.mark.slow
def test_keys_held_by_the_rows_stay_and_other_lookups_are_null(tmp_path):
    """Without on_null_path the patient key, which the source rows hold, is still set (its state is
    modelled); a plain value read through the null anchor (the admission kind) is null."""
    db = _hospital(tmp_path)
    s = _labs_spec(db, link=False)
    s["tables"]["labs"]["columns"]["akind"] = {"type": "lookup", "lookup": "aid.kind"}
    with sqlite3.connect(db) as con:
        con.execute("alter table labs add column akind text")
        con.execute("update labs set akind = (select kind from admissions a where a.aid = labs.aid)")
    out = rs.run(s, write=False, privacy=False, seed=1, privacy_check=False).data
    labs = out["labs"]
    none = labs["aid"].isna()
    assert none.any() and labs.loc[none, "pid"].notna().all() and labs.loc[none, "akind"].isna().all()
    assert labs.loc[~none, "akind"].notna().all()


def test_default_drops_null_anchor_rows_as_before(tmp_path):
    db = _hospital(tmp_path)
    a = rs.run(_labs_spec(db, keep=False), write=False, privacy=False, seed=2, privacy_check=False).data
    s = _labs_spec(db, keep=False)
    s["tables"]["labs"]["fact"]["null_anchor"] = "drop"
    b = rs.run(s, write=False, privacy=False, seed=2, privacy_check=False).data
    assert not a["labs"]["aid"].isna().any()
    for t in a:
        pd.testing.assert_frame_equal(a[t], b[t])


def test_null_anchor_is_validated(tmp_path):
    s = _labs_spec(tmp_path / "x.db")
    s["tables"]["labs"]["fact"]["null_anchor"] = "yes"
    with pytest.raises(SpecError, match="fact.null_anchor must be one of"):
        load_spec(s)


@pytest.mark.slow
def test_null_anchor_rows_naming_a_missing_parent_stay_dropped(tmp_path):
    """orphans: drop is kept for null-anchor rows whose other key names no parent row: they are
    left out, and no output key dangles."""
    db = _hospital(tmp_path)
    with sqlite3.connect(db) as con:
        con.execute("update labs set item = 999 where aid is null and lid % 3 = 0")
    out = rs.run(_labs_spec(db), write=False, privacy=False, seed=1, privacy_check=False).data
    labs = out["labs"]
    assert labs["aid"].isna().any()
    assert labs["item"].isin(out["items"]["item"]).all()


def test_anchor_key_names_the_null_anchor_column(tmp_path):
    """With two links to the anchor table, fact.anchor naming a key column picks that column."""
    from relsynth.transform import Plan
    s = _labs_spec(tmp_path / "x.db")
    s["tables"]["labs"]["columns"]["aid2"] = {"type": "id", "nullable": True}
    s["relationships"].append({"child": "labs", "child_key": "aid2", "parent": "admissions", "parent_key": "aid"})
    s["tables"]["labs"]["fact"]["anchor"] = "aid2"
    plan = Plan(load_spec(s))
    assert plan.orphans["labs"]["null_key"] == "aid2"


@pytest.mark.slow
def test_null_anchor_rows_keep_offsets_from_their_own_columns(tmp_path):
    """An offset from another column of the same row (a transfer's out time from its in time) holds
    on the null-anchor rows too: the side table models the gap, not the two dates apart."""
    db = _hospital(tmp_path)
    rng = np.random.default_rng(3)
    with sqlite3.connect(db) as con:
        n = con.execute("select count(*) from labs").fetchone()[0]
        tin = pd.Timestamp("2150-01-01") + pd.to_timedelta(rng.uniform(0, 3000, n), unit="D")
        tout = tin + pd.to_timedelta(rng.gamma(2.0, 1.5, n), unit="D")
        con.execute("alter table labs add column tin text")
        con.execute("alter table labs add column tout text")
        con.executemany("update labs set tin = ?, tout = ? where lid = ?",
                        [(a.strftime("%Y-%m-%d %H:%M:%S"), b.strftime("%Y-%m-%d %H:%M:%S"), i + 1)
                         for i, (a, b) in enumerate(zip(tin, tout))])
    s = _labs_spec(db)
    s["tables"]["labs"]["columns"]["tin"] = {"type": "datetime"}
    s["tables"]["labs"]["columns"]["tout"] = {"type": "datetime", "offset_from": "tin"}
    out = rs.run(s, write=False, privacy=False, seed=1, privacy_check=False).data
    labs = out["labs"]
    none = labs["aid"].isna()
    assert none.sum() >= 10
    gap = (pd.to_datetime(labs["tout"]) - pd.to_datetime(labs["tin"])).dt.total_seconds() / 86400
    # every row keeps a non-negative gap of the source's size (mean 3 days), not two unrelated dates
    assert (gap[none] >= 0).all() and gap[none].mean() < 8


@pytest.mark.slow
def test_null_anchor_rows_keep_their_rows_per_patient(tmp_path):
    """A key the anchor determines (the patient of a lab result taken outside any admission) keeps
    the source's clumping on the null-anchor rows: a few patients with several such rows each, not
    one borrowed patient per row."""
    db = _hospital(tmp_path)
    src = _src(db)
    per_src = src[src["aid"].isna()].groupby("pid").size().mean()
    out = rs.run(_labs_spec(db, link=False), write=False, privacy=False, seed=1, privacy_check=False).data
    labs = out["labs"]
    none = labs[labs["aid"].isna()]
    per_syn = none.groupby("pid").size().mean()
    assert len(none) >= 30 and none["pid"].notna().all()
    assert per_syn > 0.6 * per_src and per_syn > 2.0
    assert set(none["pid"]) <= set(out["patients"]["pid"])


def test_default_anchor_skips_lookup_links(tmp_path):
    """Without fact.anchor, the null anchor is the first modelled link: a lookup key with a
    relationship (on_null_path: link) listed first is not taken for the anchor."""
    from relsynth.transform import Plan
    s = _labs_spec(tmp_path / "x.db")
    s["tables"]["labs"]["fact"] = {"null_anchor": "keep"}
    rel = s["relationships"]
    rel.insert(0, rel.pop(next(i for i, r in enumerate(rel) if r["child"] == "labs" and r["child_key"] == "pid")))
    rel.insert(1, rel.pop(next(i for i, r in enumerate(rel) if r["child"] == "labs" and r["child_key"] == "aid")))
    plan = Plan(load_spec(s))
    assert plan.orphans["labs"]["null_key"] == "aid"


@pytest.mark.slow
def test_kept_null_anchors_stay_null_beside_unknown_members(tmp_path):
    """A fact whose anchor table has an unknown member: the rows kept with a genuine null anchor
    stay null, and the unknown member keeps its share among the rows with an anchor."""
    db = _hospital(tmp_path)
    with sqlite3.connect(db) as con:
        con.execute("insert into admissions values (-1, 1, '2120-01-01 00:00:00', 'UNK')")
        con.execute("update labs set aid = -1, pid = 1 where aid is not null and lid % 8 = 0")
    src = _src(db)
    s = _labs_spec(db)
    s["tables"]["admissions"]["unknown_members"] = [-1]
    out = rs.run(s, write=False, privacy=False, seed=1, privacy_check=False).data
    labs = out["labs"]
    # before: a third of the kept null anchors became unknown members (null share 8.7% vs 12.9%)
    assert abs(labs["aid"].isna().mean() - src["aid"].isna().mean()) < 0.025
    set_src = src["aid"].notna()
    unk_src = (src.loc[set_src, "aid"] == -1).mean()
    has = labs["aid"].notna()
    assert abs((labs.loc[has, "aid"] == -1).mean() - unk_src) < 0.03


def test_null_anchor_rows_without_synthetic_fact_rows():
    """No synthetic fact row to borrow from (or none setting a key the row needs): the kept
    rows still come back, with their set keys naming synthetic parent rows."""
    from relsynth.transform import Plan
    plan = Plan.__new__(Plan)
    plan.user = {"tables": {"labs": {"primary_key": "lid", "columns": {
        "lid": {"type": "id"}, "item": {"type": "id"}, "aid": {"type": "id"}, "value": {"type": "float"}}}}}
    plan.orphans = {"labs": {"table": "labs__orphans", "row": "_row", "null_key": "aid",
                             "fks": [("item", "items", "item"), ("aid", "admissions", "aid")],
                             "flags": {"item": "_f_item", "aid": "_f_aid"}}}
    plan.orphan_src = {"labs": {}}
    od = pd.DataFrame({"_row": [1, 2, 3], "_f_item": ["valid"] * 3, "_f_aid": ["null"] * 3, "value": [1.0, 2.0, 3.0]})
    items = pd.DataFrame({"item": [7, 8]})
    for labs in (pd.DataFrame({"lid": pd.Series([], dtype="int64"), "item": [], "aid": [], "value": []}),
                 pd.DataFrame({"lid": [1, 2], "item": [None, None], "aid": [5, 6], "value": [0.0, 0.0]})):
        res = {"labs": labs, "items": items, "admissions": pd.DataFrame({"aid": [5, 6]})}
        res = plan.orphans_external(res, {"labs__orphans": od}, np.random.default_rng(0))
        new = res["labs"].iloc[len(labs):]
        assert len(new) == 3 and new["aid"].isna().all() and new["item"].isin([7, 8]).all()
        assert list(new["value"]) == [1.0, 2.0, 3.0] and res["labs"]["lid"].is_unique
