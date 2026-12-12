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


def test_long_messages_keep_their_start_and_the_exception():
    msg = "C00 Layer 1 checks: " + "frame " * 300 + "ValueError: bad input"
    out = _failure_text(ET.fromstring(f'<failure message="{msg}"/>'), limit=80)
    assert len(out) == 80 and " ... " in out
    assert out.startswith("C00 Layer 1") and out.endswith("ValueError: bad input")


def test_empty_failure():
    assert _failure_text(ET.fromstring("<failure/>")) == "no message"
