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
