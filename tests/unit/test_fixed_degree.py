# SPDX-License-Identifier: Apache-2.0
"""Pair facts whose source gives every row of a side the same number of links (fixed degree).

Class: link tables with a fixed cardinality per row (TPC-H: 4 suppliers per part and 80 parts per
supplier; every student in exactly 3 courses; every match between exactly 2 teams).  The block
model draws the rows of each block independently, so neither a fitted degree law nor the block
totals can give every row its c links; the fixed degree is kept exactly instead.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import relsynth as rs


def _db(tmp_path, n_students=240, n_courses=24, per_student=3, seed=3, regular=True):
    """Enrolments: each student takes per_student courses; with regular=True every course has the
    same number of students (n_students * per_student / n_courses), else course popularity varies."""
    rng = np.random.default_rng(seed)
    st = pd.DataFrame({"student_id": np.arange(1, n_students + 1),
                       "age": rng.integers(18, 40, n_students),
                       "track": rng.choice(["a", "b", "c"], n_students)})
    co = pd.DataFrame({"course_id": np.arange(1, n_courses + 1),
                       "level": rng.integers(1, 5, n_courses)})
    if regular:
        per_course = n_students * per_student // n_courses
        rows = []
        # a biregular bipartite graph: student i takes courses i, i+1, ... (mod n_courses) in blocks
        for i in range(n_students):
            for j in range(per_student):
                rows.append((i + 1, (i * per_student + j) % n_courses + 1))
        assert pd.DataFrame(rows)[1].value_counts().eq(per_course).all()
    else:
        w = rng.gamma(0.7, size=n_courses)
        rows = [(i + 1, int(c) + 1) for i in range(n_students)
                for c in rng.choice(n_courses, per_student, replace=False, p=w / w.sum())]
    en = pd.DataFrame(rows, columns=["student_id", "course_id"])
    en.insert(0, "enrol_id", np.arange(1, len(en) + 1))
    en["grade"] = np.round(rng.normal(70, 10, len(en)), 1)
    db = tmp_path / "school.db"
    with sqlite3.connect(db) as con:
        st.to_sql("student", con, index=False)
        co.to_sql("course", con, index=False)
        en.to_sql("enrolment", con, index=False)
    return db


def _spec(db, **facts):
    return {"version": 1, "name": "school", "source": {"kind": "sqlite", "path": str(db)},
            "tables": {
                "student": {"role": "entity", "primary_key": "student_id",
                            "columns": {"student_id": {"type": "id"}, "age": {"type": "integer"},
                                        "track": {"type": "categorical"}}},
                "course": {"role": "entity", "primary_key": "course_id",
                           "columns": {"course_id": {"type": "id"}, "level": {"type": "integer"}}},
                "enrolment": {"role": "fact", "primary_key": "enrol_id",
                              "unique": [["student_id", "course_id"]],
                              "columns": {"enrol_id": {"type": "id"}, "student_id": {"type": "id"},
                                          "course_id": {"type": "id"}, "grade": {"type": "float"}},
                              "fact": {"anchor": "student", "partner": "course", **facts}}},
            "relationships": [
                {"child": "enrolment", "child_key": "student_id", "parent": "student", "parent_key": "student_id"},
                {"child": "enrolment", "child_key": "course_id", "parent": "course", "parent_key": "course_id"}]}


@pytest.mark.parametrize("seed", [1, 2])
def test_both_sides_fixed_keep_every_degree(tmp_path, seed):
    db = _db(tmp_path)
    m = rs.fit(_spec(db), seed=seed)
    dec = m.log["decisions"]["enrolment"]
    assert dec["student_id degree_model"] == "fixed (3)"
    assert dec["course_id degree_model"] == "fixed (30)"
    out = rs.run(_spec(db), write=False, privacy=False, seed=seed).data
    e = out["enrolment"]
    assert e.groupby("student_id").size().eq(3).all() and len(e) == 3 * len(out["student"])
    assert e.groupby("course_id").size().eq(30).all()
    assert not e.duplicated(["student_id", "course_id"]).any()
    assert e["student_id"].isin(out["student"]["student_id"]).all()


def test_scale_that_does_not_divide_moves_the_difference_to_the_partner(tmp_path):
    db = _db(tmp_path)
    # 252 students x 3 = 756 links over 24 courses: 31.5 each, so a remainder to allocate
    out = rs.run(_spec(db), write=False, privacy=False, seed=1, scale={"student": 1.05}).data
    e = out["enrolment"]
    assert len(out["student"]) == 252 and len(out["course"]) == 24
    assert e.groupby("student_id").size().eq(3).all()
    per_course = e.groupby("course_id").size().reindex(out["course"]["course_id"], fill_value=0)
    assert sorted(per_course.value_counts().items()) == [(31, 12), (32, 12)]


def test_one_fixed_side_keeps_its_degree_and_the_other_varies(tmp_path):
    db = _db(tmp_path, regular=False)
    m = rs.fit(_spec(db), seed=1)
    dec = m.log["decisions"]["enrolment"]
    assert dec["student_id degree_model"] == "fixed (3)"
    assert not str(dec.get("course_id degree_model", "")).startswith("fixed")
    e = rs.run(_spec(db), write=False, privacy=False, seed=1).data["enrolment"]
    assert e.groupby("student_id").size().eq(3).all()
    assert e.groupby("course_id").size().std() > 1


def test_segment_setting_keeps_the_block_model(tmp_path):
    db = _db(tmp_path)
    m = rs.fit(_spec(db, link_degree="segment"), seed=1)
    assert not any(str(v).startswith("fixed") for k, v in m.log["decisions"]["enrolment"].items()
                   if k.endswith("degree_model"))


@pytest.mark.parametrize("seed", range(6))
def test_round_margins_keeps_both_margins(seed):
    from relsynth.engine import _round_margins
    rng = np.random.default_rng(seed)
    K1, K2 = rng.integers(2, 7, 2)
    N0 = rng.integers(0, 9, (K1, K2)) * (rng.random((K1, K2)) < 0.7)
    R, C = N0.sum(1), N0.sum(0)
    X = N0 + rng.uniform(-0.45, 0.45, N0.shape) * (N0 > 0)
    N = _round_margins(X, R, C)
    assert (N >= 0).all() and np.array_equal(N.sum(1), R) and np.array_equal(N.sum(0), C)
    assert not (N[X <= 0] > 0).any()            # every unit on a cell X allows


def test_round_margins_moves_units_along_allowed_cells_only():
    # no row allows both the column over its total (0) and the one under it (2): the unit moves
    # through column 1 (row 0: 0 -> 1, row 2 or 3: 1 -> 2), never onto a forbidden cell
    from relsynth.engine import _round_margins
    X = np.array([[.5, .5, 0], [.5, .5, 0], [0, .5, .5], [0, .5, .5]])
    R, C = np.array([1, 1, 1, 1]), np.array([1, 2, 1])
    N = _round_margins(X, R, C)
    assert np.array_equal(N.sum(1), R) and np.array_equal(N.sum(0), C) and not (N[X == 0] > 0).any()


def test_round_margins_leaves_unreachable_margins_on_the_support():
    # column 1 is allowed in no row with a unit to give: the margins cannot be met on the support,
    # so no unit is forced onto a forbidden cell (the caller then keeps the draw)
    from relsynth.engine import _round_margins
    X = np.array([[1.0, 0.0], [1.0, 0.0]])
    N = _round_margins(X, np.array([1, 1]), np.array([1, 1]))
    assert not (N[X == 0] > 0).any()


def test_round_margins_with_rows_over_their_total():
    # X not yet on its margins (IPF stopped early): floors above a row's total are taken back, never
    # below zero
    from relsynth.engine import _round_margins
    X = np.array([[3.9, 2.8], [0.2, 1.1]])
    R, C = np.array([4, 4]), np.array([4, 4])         # row 0 floors to 5 > 4, row 1 to 1, 3 short
    N = _round_margins(X, R, C)
    assert (N >= 0).all() and np.array_equal(N.sum(1), R) and np.array_equal(N.sum(0), C)
