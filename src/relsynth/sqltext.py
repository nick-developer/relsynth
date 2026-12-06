# SPDX-License-Identifier: Apache-2.0
"""Compose SQL text from quoted fragments only (ANSI quoting: DuckDB, SQLite, PostgreSQL).

Identifiers (table and column names) can never be bound as parameters, and some
statements (DuckDB ``COPY ... TO``, views over ``read_parquet``) cannot take a
bound value either.  Instead of interpolating such names into an f-string, build
the statement with :func:`compose`: its template is a plain string with ``{}``
holes, and every hole must be filled with a :class:`SQL` fragment made by
:func:`ident`, :func:`literal`, :func:`join` or another :func:`compose`.  A
plain ``str`` in a hole raises ``TypeError``, so a raw value cannot slip into
the text by mistake (the same contract as ``psycopg.sql``).  Bind values as
parameters wherever the database allows it; use :func:`literal` only where it
does not.

    >>> compose("SELECT count(*) FROM {}.{}", ident("main"), ident('od"d'))
    SQL('SELECT count(*) FROM "main"."od""d"')
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Iterable

__all__ = ["SQL", "compose", "ident", "join", "literal"]


class SQL(str):
    """A fragment of SQL text that is safe to place in a statement as it is."""

    __slots__ = ()

    def __repr__(self) -> str:
        return f"SQL({str.__repr__(self)})"


def ident(name) -> SQL:
    """``name`` as one quoted identifier: inner double quotes doubled, NUL refused."""
    s = str(name)
    if "\x00" in s:
        raise ValueError("an SQL identifier cannot contain a NUL character")
    return SQL('"' + s.replace('"', '""') + '"')


def literal(value) -> SQL:
    """``value`` as an SQL literal: NULL, TRUE/FALSE, a finite number, or a quoted string.

    A negative number is parenthesised (``1-{}`` must not become the comment ``1--5``);
    bytes are refused; anything else (a path, a date) is written as the quoted string of
    ``str(value)``."""
    if value is None:
        return SQL("NULL")
    if isinstance(value, bool):
        return SQL("TRUE" if value else "FALSE")
    if isinstance(value, bytes | bytearray | memoryview):
        raise TypeError("sqltext.literal: bind binary values as parameters")
    if isinstance(value, numbers.Real):
        if isinstance(value, numbers.Integral):
            text = str(int(value))
        else:
            if not math.isfinite(float(value)):
                raise ValueError(f"{value!r} has no SQL literal")
            text = repr(float(value))
        return SQL(f"({text})" if text.startswith("-") else text)
    s = str(value)
    if "\x00" in s:
        raise ValueError("an SQL string literal cannot contain a NUL character")
    return SQL("'" + s.replace("'", "''") + "'")


def join(sep: str, parts: Iterable[SQL]) -> SQL:
    """The fragments ``parts`` joined by the plain separator ``sep`` (such as ``", "``)."""
    if "\x00" in str(sep):
        raise ValueError("sqltext.join: the separator cannot contain a NUL character")
    items = list(parts)
    for p in items:
        if not isinstance(p, SQL):
            raise TypeError(f"sqltext.join: {type(p).__name__} is not an SQL fragment")
    return SQL(str(sep).join(items))


def compose(template: str, *parts: SQL) -> SQL:
    """``template`` with each ``{}`` replaced by the next fragment of ``parts``.

    The template is written in the code, never taken from data; only ``{}``
    holes are allowed (``{{`` and ``}}`` stand for literal braces)."""
    for p in parts:
        if not isinstance(p, SQL):
            raise TypeError(f"sqltext.compose: {type(p).__name__} is not an SQL fragment; "
                            "wrap names with ident() and values with literal()")
    out: list[str] = []
    buf: list[str] = []
    holes = 0
    i, n = 0, len(template)
    while i < n:                        # left to right, as str.format reads {{, }} and {}
        ch = template[i]
        nxt = template[i + 1] if i + 1 < n else ""
        if ch == "{" and nxt == "{":
            buf.append("{")
        elif ch == "}" and nxt == "}":
            buf.append("}")
        elif ch == "{" and nxt == "}":
            if holes >= len(parts):
                raise ValueError(f"sqltext.compose: more holes than the {len(parts)} fragments")
            out += ["".join(buf), parts[holes]]
            buf, holes = [], holes + 1
        elif ch in "{}":
            raise ValueError("sqltext.compose: the template may hold only {} holes")
        else:
            buf.append(ch)
            i += 1
            continue
        i += 2
    if holes != len(parts):
        raise ValueError(f"sqltext.compose: {holes} holes for {len(parts)} fragments")
    out.append("".join(buf))
    return SQL("".join(out))
