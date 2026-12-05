# SPDX-License-Identifier: Apache-2.0
"""TimescaleDB targets without a server: which tables become hypertables
(target.timescale.hypertables) and the plain-table rule for keys without the
time column.  The load itself runs in tests/integration/test_timescale.py."""
from __future__ import annotations

import logging

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from relsynth.connectors.postgres import PostgresConnector


def _target(opt, version="2.17.2"):
    c = PostgresConnector.__new__(PostgresConnector)
    c.timescale = opt
    c._tsv = version
    return c


SPEC = {"tables": {
    "meter": {"columns": {"meter_id": {"type": "id"}}},
    "reading": {"columns": {"ts": {"type": "datetime"}, "kw": {"type": "float"}}, "series": {"time": "ts"}},
    "visit": {"columns": {"day": {"type": "date"}}, "sequence": {"time": "day"}},
    "sale": {"columns": {"when": {"type": "datetime"}}, "fact": {"time_column": "when"}},
    "batch": {"columns": {"n": {"type": "integer"}}, "fact": {"time_column": "n"}},       # not a date
}}
NAMES = list(SPEC["tables"])


def test_auto_takes_series_sequence_and_fact_time_columns_that_are_dates():
    assert _target({}).plan_hypertables(SPEC, NAMES) == {"reading": "ts", "visit": "day", "sale": "when"}


def test_auto_adds_the_source_hypertables():
    src = PostgresConnector.__new__(PostgresConnector)
    src.hypertables = lambda: {"meter": {"time_column": "installed"}, "gone": {"time_column": "t"}}
    plan = _target({"hypertables": "auto"}).plan_hypertables(SPEC, NAMES, source=src)
    assert plan["meter"] == "installed" and "gone" not in plan


def test_none_explicit_and_no_extension():
    assert _target({"hypertables": "none"}).plan_hypertables(SPEC, NAMES) == {}
    assert _target({"hypertables": {"sale": "when", "absent": "t"}}).plan_hypertables(SPEC, NAMES) == {"sale": "when"}
    assert _target({}, version=None).plan_hypertables(SPEC, NAMES) == {}


class _Con:
    class dialect:                                                    # noqa: N801
        identifier_preparer = postgresql.dialect().identifier_preparer

    def __init__(self):
        self.calls = []

    def execute(self, stmt, args):
        self.calls.append((str(stmt), args))


def _table(name, *, key):
    md = sa.MetaData()
    cols = [sa.Column("id", sa.Integer), sa.Column("ts", sa.DateTime)]
    t = sa.Table(name, md, *cols, schema="tgt")
    t.append_constraint(sa.PrimaryKeyConstraint(*key))
    return t


def test_a_key_without_the_time_column_keeps_a_plain_table(caplog):
    c = _target({"chunk_interval": "7 days"})
    c._hyper = {"r": "ts", "p": "ts"}
    con = _Con()
    c.before_load(con, _table("r", key=["id", "ts"]))
    assert len(con.calls) == 1
    sql, args = con.calls[0]
    assert "create_hypertable" in sql and "if_not_exists => TRUE" in sql
    assert args == {"t": "tgt.r", "c": "ts", "i": "7 days"}
    with caplog.at_level(logging.WARNING):
        c.before_load(con, _table("p", key=["id"]))
    assert len(con.calls) == 1 and "not a hypertable" in caplog.text
