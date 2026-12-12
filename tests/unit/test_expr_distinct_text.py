# SPDX-License-Identifier: Apache-2.0
"""Rules read repeated text (a date literal over every row, a date column) once per distinct value
(expr._per_distinct_text); the result equals the elementwise conversion exactly, errors included."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from relsynth import expr


def _outcome(fn, x):
    """fn(x), or the type and message of the error it raises."""
    try:
        return fn(x)
    except Exception as e:  # noqa: BLE001 (the error itself is the outcome compared)
        return type(e), str(e)


def _plain(monkeypatch, fn, x):
    with monkeypatch.context() as m:
        m.setattr(expr, "_per_distinct_text", lambda f, v: None)
        return _outcome(fn, x)


def _same(a, b):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return a == b
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("values", [
    ["1995-06-17", "1992-01-01", None, "1998-08-02T10:30:00", "1994-02-28 00:00:00"],
    ["1", "2.5", "true", " False", None, "-3e2"],
    ["2020-01-01T10:00:00+02:00", "2020-01-01T08:00:00Z", None],
])
def test_same_values_as_elementwise(monkeypatch, values):
    rng = np.random.default_rng(3)
    x = np.array(values, dtype=object)[rng.integers(0, len(values), 5000)]
    for fn in (expr._days, expr._text_as_number):
        assert _same(_outcome(fn, x), _plain(monkeypatch, fn, x)), fn.__name__
    assert pd.api.types.infer_dtype(x, skipna=True) == "string" and len(set(x)) * 2 < len(x)   # fast path taken


def test_same_error_for_text_that_is_neither_number_nor_date(monkeypatch):
    x = np.array(["1995-06-17"] * 100 + ["soon"] + ["1995-06-18"] * 100, dtype=object)
    fast = _outcome(expr._text_as_number, x)
    assert fast[0] is expr.ExprError and fast == _plain(monkeypatch, expr._text_as_number, x)


def test_not_taken_for_mixed_types_short_or_mostly_distinct_arrays():
    assert expr._per_distinct_text(expr._days, np.array(["2020-01-01", 5] * 100, dtype=object)) is None
    assert expr._per_distinct_text(expr._days, np.array(["2020-01-01"] * 10, dtype=object)) is None
    assert expr._per_distinct_text(expr._days, np.array([f"a{i}" for i in range(200)], dtype=object)) is None


def test_rule_on_a_broadcast_date_literal():
    ev = expr.Evaluator(pd.DataFrame({"d": ["1995-06-18", "1995-06-16", None] * 50, "n": [1.0] * 150}))
    out = ev.eval("days(d) > days('1995-06-17')")
    assert list(out[:2]) == [1.0, 0.0] and len(out) == 150
