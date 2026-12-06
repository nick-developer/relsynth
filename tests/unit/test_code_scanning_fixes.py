# SPDX-License-Identifier: Apache-2.0
"""Fixes for the code scanning alerts of December 2026: SQL composition, compute-file
confinement and the names that moved from relsynth.cli to relsynth.pipeline."""
from __future__ import annotations

import importlib
import os
import sys
import warnings

import duckdb
import pytest

from relsynth.compute import ComputeError, _compute_file
from relsynth.sqltext import SQL, compose, ident, join, literal


# ------------------------------------------------------------------ relsynth.sqltext
def test_ident_and_literal_quote_every_character():
    assert ident('a"b') == '"a""b"'
    assert literal("it's") == "'it''s'"
    assert literal(None) == "NULL" and literal(True) == "TRUE" and literal(3) == "3"
    assert literal(0.5) == "0.5"
    assert literal(-5) == "(-5)" and literal(-0.5) == "(-0.5)"
    assert compose("SELECT 1-{}", literal(-5)) == "SELECT 1-(-5)"
    import numpy as np
    assert literal(np.int64(5)) == "5" and literal(np.float32(0.5)) == "0.5"
    with pytest.raises(TypeError):
        literal(b"x")
    with pytest.raises(ValueError):
        literal(float("nan"))
    with pytest.raises(ValueError):
        ident("a\x00b")
    with pytest.raises(ValueError):
        literal("a\x00b")


def test_compose_refuses_a_plain_string_and_counts_holes():
    with pytest.raises(TypeError):
        compose("SELECT * FROM {}", "t; DROP TABLE x")
    with pytest.raises(TypeError):
        join(", ", ["a"])
    with pytest.raises(ValueError):
        compose("SELECT {} {}", ident("a"))
    with pytest.raises(ValueError):
        compose("SELECT {0}", ident("a"))
    assert compose("SELECT '{{}}', {}", ident("a")) == "SELECT '{}', \"a\""
    assert compose("{{{}}}", ident("x")) == '{"x"}'
    for bad in ("{", "}", "{x}", "a}b"):
        with pytest.raises(ValueError):
            compose(bad)
    assert isinstance(compose("SELECT 1"), SQL)


def test_composed_sql_keeps_hostile_names_as_one_identifier(tmp_path):
    evil = 'x" FROM t) TO \'' + str(tmp_path / "escaped.csv") + "' --"
    path = tmp_path / "it's.parquet"
    con = duckdb.connect()
    con.execute(compose("CREATE TABLE t ({} INTEGER)", ident(evil)))
    con.execute(compose("INSERT INTO t VALUES ({})", literal(7)))
    con.execute(compose("COPY (SELECT {} FROM t) TO {} (FORMAT parquet)", ident(evil), literal(path)))
    cols = join(", ", (compose("max({})", ident(c)) for c in [evil]))
    assert con.execute(compose("SELECT {} FROM read_parquet({})", cols, literal(path))).fetchone() == (7,)
    assert not (tmp_path / "escaped.csv").exists()


# ------------------------------------------------------------------ compute file
def test_compute_file_stays_inside_the_spec_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    assert _compute_file("sub/c.yaml", tmp_path) == os.path.join(os.path.realpath(tmp_path), "sub", "c.yaml")
    sibling = tmp_path.parent / (tmp_path.name + "x")       # shares the folder's name as a prefix
    for bad in ("../c.yaml", f"../{sibling.name}/c.yaml", str(tmp_path.parent / "c.yaml")):
        with pytest.raises(ComputeError):
            _compute_file(bad, tmp_path)
    with pytest.raises(ComputeError):
        _compute_file("c.txt", tmp_path)


def test_compute_file_symlink_out_of_the_folder_is_refused(tmp_path):
    outside = tmp_path / "outside"
    spec_dir = tmp_path / "spec"
    outside.mkdir()
    spec_dir.mkdir()
    (outside / "c.yaml").write_text("presets: {}\n")
    if sys.platform == "win32":
        pytest.skip("creating symlinks needs a privilege on Windows")
    (spec_dir / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ComputeError):
        _compute_file("link/c.yaml", spec_dir)


# ------------------------------------------------------------------ moved names
def test_moved_cli_names_resolve_with_a_deprecation_warning():
    cli = importlib.import_module("relsynth.cli")
    pipeline = importlib.import_module("relsynth.pipeline")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        from relsynth.cli import _dataset_target, run_pipeline
        from relsynth.pipeline import _dataset_target as old
    assert _dataset_target is pipeline.dataset_target and run_pipeline is pipeline.run_pipeline
    assert old is pipeline.dataset_target
    assert sum(issubclass(x.category, DeprecationWarning) for x in w) == 3
    with pytest.raises(AttributeError):
        cli.no_such_name  # noqa: B018
