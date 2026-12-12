# SPDX-License-Identifier: Apache-2.0
"""coerce() casts a table without a deep copy of it first, and never changes the
caller's frame; coerce_tables() casts a dict of tables in place, one at a time."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from relsynth.data import coerce, coerce_tables

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conftest import scenario  # noqa: E402

SPEC = {"columns": {"n": {"type": "integer"}, "d": {"type": "date"}, "c": {"type": "categorical"},
                    "t": {"type": "text"}}}


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"n": ["1", "2", None], "d": ["2020-01-02", "x", None], "c": [1.0, np.nan, 3.0],
                         "t": ["a", "b", None], "extra": [1, 2, 3]})


def test_coerce_leaves_the_input_unchanged():
    df = _frame()
    before = df.copy(deep=True)
    out = coerce(df, SPEC)
    pd.testing.assert_frame_equal(df, before)
    assert list(out.columns) == ["n", "d", "c", "t"]
    assert out["n"].tolist()[:2] == [1.0, 2.0]
    assert str(out["d"].dtype) == "datetime64[ns]" and out["d"].isna().tolist() == [False, True, True]
    assert out["c"].tolist()[0] == "1" and pd.isna(out["c"].tolist()[1])


def test_writing_to_the_result_does_not_reach_the_input():
    df = _frame()
    out = coerce(df, SPEC)
    out.loc[0, "t"] = "changed"                 # a column coerce() left as it was
    assert df.loc[0, "t"] == "a"


def test_coerce_tables_replaces_each_table_in_place():
    tables = {"a": _frame(), "b": _frame()}
    spec = {"tables": {"a": SPEC, "b": SPEC}}
    got = coerce_tables(tables, spec)
    assert got is tables
    for t in ("a", "b"):
        pd.testing.assert_frame_equal(tables[t], coerce(_frame(), SPEC))



def test_release_sample_state_drops_the_last_dataset_only(tmp_path):
    """After release_sample_state() the model holds no copy of the dataset it sampled, and
    sampling again gives the same dataset as before (the state is per dataset)."""
    import copy

    import relsynth as rs
    from relsynth.data import write_tables
    from relsynth.engine import Synthesizer
    from relsynth.spec import load_spec

    t, s, _ = scenario("S2_star")
    t, s = copy.deepcopy(t), copy.deepcopy(s)
    s["synthesis"].update({"gibbs": {"iterations": 20, "final_iterations": 5}})
    db = tmp_path / "shop.db"
    write_tables(load_spec(copy.deepcopy(s)), t, {"kind": "sqlite", "path": str(db), "structure": "infer"})
    s["source"] = {"kind": "sqlite", "path": str(db)}
    m = rs.fit(s, seed=3)
    syn = m.synthesizer
    first = m.sample(dataset=0).to_dict()
    assert getattr(syn, "internal_out", None) is not None
    syn.release_sample_state()
    for name in Synthesizer._SAMPLE_STATE:
        assert name not in vars(syn)
    again = m.sample(dataset=0).to_dict()
    for name in first:
        pd.testing.assert_frame_equal(first[name], again[name])
