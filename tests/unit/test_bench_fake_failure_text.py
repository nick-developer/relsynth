# SPDX-License-Identifier: Apache-2.0
"""The bench prints why a statistical check failed (the junit failure message, on one line)."""
from __future__ import annotations

import defusedxml.ElementTree as ET

from bench.runner import _failure_text


def test_message_attribute_on_one_line():
    el = ET.fromstring('<failure message="AssertionError: C00 layer 1 = 13/14&#10;(failed: T4 cost)">trace</failure>')
    assert _failure_text(el) == "AssertionError: C00 layer 1 = 13/14 (failed: T4 cost)"


def test_last_line_of_the_text_without_a_message():
    el = ET.fromstring("<error>Traceback\n  frame\nValueError: bad input</error>")
    assert _failure_text(el) == "ValueError: bad input"


def test_long_messages_are_cut():
    el = ET.fromstring(f'<failure message="{"x" * 1000}"/>')
    out = _failure_text(el, limit=50)
    assert len(out) == 50 and out.endswith("...")


def test_empty_failure():
    assert _failure_text(ET.fromstring("<failure/>")) == "no message"
