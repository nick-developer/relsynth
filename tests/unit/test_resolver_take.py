# SPDX-License-Identifier: Apache-2.0
"""relsynth.prepare._take: parent values looked up along a path are the same Series (values, dtype, index)
as the objects-then-typed construction it replaces, for date-time columns of every unit and zone, nulls,
missing parents and columns of other types."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from relsynth.prepare import _take


def _old(col, ix, index):
    vals = np.append(col.to_numpy(dtype=object), None)
    return pd.Series(vals[ix], index=index)


def _cols():
    d = pd.to_datetime(["2020-01-01 00:00", "2021-05-03 10:30", None, "1999-12-31 00:00"])
    for unit in ("ns", "us", "ms", "s"):
        yield pd.Series(d.as_unit(unit))
    yield pd.Series(d.tz_localize("UTC"))
    yield pd.Series(d.tz_localize("Europe/Athens").as_unit("us"))
    yield pd.Series(pd.to_datetime([None, None, None, None]).as_unit("ns"))
    yield pd.Series([1, 2, 3, 4])
    yield pd.Series([1.5, np.nan, 3.0, 4.0])
    yield pd.Series(["a", None, "c", "d"], dtype="string")
    yield pd.Series([True, False, None, True], dtype="boolean")


@pytest.mark.parametrize("col", list(_cols()), ids=lambda c: str(c.dtype))
@pytest.mark.parametrize("ix", [[3, -1, 0, 2, 1, 1], [-1, -1], [2, 2], [0, 1, 2, 3]])
def test_take_matches_the_object_construction(col, ix):
    ix = np.array(ix)
    index = pd.Index([10 + i for i in range(len(ix))][::-1])
    pd.testing.assert_series_equal(_take(col, ix, index), _old(col, ix, index), check_exact=True)


def test_days_to_datetime_matches_to_datetime():
    import warnings

    from relsynth.expr import days_to_datetime
    rng = np.random.default_rng(0)
    v = np.r_[rng.uniform(-100_000, 100_000, 5000), rng.uniform(-1, 1, 500) * 1e-9, [np.nan, np.inf, -np.inf],
              [1e30, -1e30, 2.0 ** 63 / 86400e9, -(2.0 ** 63) / 86400e9, 106_751.99, -106_751.99, 0.0, -0.0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        want = pd.to_datetime(v * 86400e9, errors="coerce")
    got = days_to_datetime(v)
    assert got.dtype == want.dtype
    # beyond the nanosecond range pandas' float cast is platform-dependent (NaT on x86-64, clipped values on
    # arm64); there the new path is NaT everywhere, inside the range it matches pandas exactly
    inside = np.isfinite(v) & (np.abs(v * 86400e9) < 2.0 ** 63)
    assert got[inside].equals(want[inside])
    assert got[~inside].isna().all()


def _set_old(df, c, idx, values):
    dt = df[c].dtype
    col = df[c].to_numpy(dtype=object, copy=True)
    col[idx] = values.to_numpy(dtype=object)
    try:
        df[c] = pd.Series(col, index=df.index).astype(dt)
    except (TypeError, ValueError):
        df[c] = col


def _frames():
    d = pd.to_datetime(["2020-01-01 00:00", None, "2021-01-01 12:00", "2022-02-02 00:00"])
    yield pd.Series(d.as_unit("ns")), pd.Series(pd.to_datetime(["1999-01-01 00:00", None]))
    yield pd.Series(d.as_unit("us").tz_localize("UTC")), pd.Series(pd.to_datetime(["1999-01-01"]).tz_localize("UTC"))
    yield pd.Series([1.5, 2.0, np.nan, 4.0]), pd.Series([7.25, None], dtype=object)
    yield pd.Series([1, 2, None, 4], dtype="Int64"), pd.Series([9.0, np.nan])
    yield pd.Series([1, 2, 3, 4]), pd.Series([5, 6])
    yield pd.Series(["a", None, "c", "d"], dtype="string"), pd.Series(["x", None], dtype=object)
    yield pd.Series(["a", "b", "c", "d"]), pd.Series(["x", "y"])
    yield pd.Series([True, False, None, True], dtype="boolean"), pd.Series([None, False], dtype=object)
    yield pd.Series(["a", "b", "a", "b"], dtype="category"), pd.Series(["b", "z"])
    yield pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series(["not a number", "1"])


@pytest.mark.parametrize("col,new", list(_frames()), ids=lambda x: str(getattr(x, "dtype", x)))
def test_refill_row_writes_match_the_object_path(col, new):
    from relsynth.engine import _set_rows
    idx = np.array([3, 1][: len(new)])
    index = pd.Index([5, 3, 9, 1])
    new = new.set_axis(index[idx])
    a = pd.DataFrame({"c": col.set_axis(index)})
    b = a.copy()
    _set_old(a, "c", idx, new)
    if not _set_rows(b, "c", idx, new, b["c"].dtype):
        _set_old(b, "c", idx, new)
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_take_keeps_dates_beyond_the_inferred_unit():
    """An open-end date (9999-12-31) in a microsecond column: no OutOfBoundsDatetime, same Series as before."""
    col = pd.Series(np.array(["2020-01-01", "9999-12-31"], dtype="datetime64[us]"))   # no ns parse (pandas 2)
    ix = np.array([0, 1, -1])
    index = pd.RangeIndex(3)
    pd.testing.assert_series_equal(_take(col, ix, index), _old(col, ix, index), check_exact=True)


def test_take_keeps_none_when_the_objects_stay_objects():
    """First value beyond the nanosecond range: pandas keeps the objects, so a missing parent is None, not NaT."""
    col = pd.Series(np.array(["9999-12-31", "2020-01-01"], dtype="datetime64[us]"))
    ix = np.array([0, 1, -1])
    index = pd.RangeIndex(3)
    old = _old(col, ix, index)
    got = _take(col, ix, index)
    pd.testing.assert_series_equal(got, old, check_exact=True)
    assert got.iloc[2] is old.iloc[2]
