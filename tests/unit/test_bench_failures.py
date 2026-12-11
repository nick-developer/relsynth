# SPDX-License-Identifier: Apache-2.0
"""The generation failure counter (bench/failures.py; Prop. 1937)."""
from __future__ import annotations

import json
import math

from bench import failures as F


def _rec(runs, sha="abc1234", started="2026-12-07T00:00:00Z"):
    return {"git": {"sha": sha}, "started": started, "label": "weekly", "runs": runs}


def test_outcome_classifies_new_and_old_records():
    assert F.outcome({"generation": "ok"}) == "ok"
    assert F.outcome({"generation": "failed", "returncode": 4}) == "failed"
    assert F.outcome({"error": "build: download failed"}) is None              # never reached relsynth
    assert F.outcome({"error": "spec: introspect failed"}) is None
    assert F.outcome({"skipped": "no data"}) is None
    assert F.outcome({"dataset": "mongodb_samples"}) is None                  # document sets are not counted
    assert F.outcome({"exit_code": 0}) == "ok"
    assert F.outcome({"exit_code": 0, "error": "domain checks failed: KeyError()"}) == "ok"   # a quality result
    assert F.outcome({"exit_code": 0, "error": "quality assessment failed (-9): oom"}) == "ok"
    assert F.outcome({"exit_code": 2, "error": "relsynth exited with 2: invalid spec"}) == "failed"
    assert F.outcome({"exit_code": 4, "error": '[{"stage": "fit"}]'}) == "failed"
    assert F.outcome({"error": "Traceback ... MemoryError"}) == "failed"        # no JSON result


def test_failure_classes():
    assert F.failure_class({"returncode": 4}) == "engine"
    assert F.failure_class({"error": "relsynth exited with 2: x"}) == "spec"
    assert F.failure_class({"returncode": 3}) == "io"
    assert F.failure_class({"returncode": -9, "error": "killed"}) == "crash"


def test_ledger_dedupes_and_summarises(tmp_path):
    led = F.empty()
    rec = _rec([{"dataset": "chinook", "seed": 1, "generation": "ok",
                 "checks": [{"id": "scorecard:a|rows_removed_share", "value": 0.02}]},
                {"dataset": "chinook", "seed": 2, "generation": "failed", "returncode": 4, "error": "boom"},
                {"dataset": "adult", "seed": 1, "error": "build: x"}])
    assert F.add(led, rec) == 2 and F.add(led, rec) == 0                       # same record twice adds nothing
    # a rerun of the same commit, dataset and seed is not a new trial (Prop. 1937)
    assert F.add(led, _rec(rec["runs"], started="2026-12-14T00:00:00Z")) == 0
    assert F.add(led, _rec(rec["runs"], sha="def5678")) == 2                   # a new commit is
    s = F.summary(led)
    assert (s["runs"], s["failures"], s["classes"]["engine"]) == (4, 2, 2)
    assert s["removed_over_limit"] == 2 and s["datasets"]["chinook"] == {"runs": 4, "failures": 2}
    assert not s["supported"] and "Generation failures" in F.to_markdown(s)
    p = tmp_path / "l.json"
    p.write_text(json.dumps(led))
    assert F.load(p) == led and F.load(tmp_path / "missing.json") == F.empty()


def test_upper_bound_rule_of_three_and_runs_needed():
    assert math.isclose(F.upper_bound(0, 3000), 1 - 0.05 ** (1 / 3000))
    assert F.upper_bound(0, 3000) < 0.001 <= F.upper_bound(0, 2994)
    assert F.runs_needed(0) == 2995
    n1 = F.runs_needed(1)
    assert F.upper_bound(1, n1) < 0.001 <= F.upper_bound(1, n1 - 1)
    assert F.upper_bound(0, 0) == 1.0 and F.upper_bound(5, 5) == 1.0


def test_cli_writes_the_ledger(tmp_path, capsys):
    from bench.__main__ import main
    r = tmp_path / "r.json"
    r.write_text(json.dumps(_rec([{"dataset": "chinook", "seed": 1, "generation": "ok"}])))
    out = tmp_path / "ledger.json"
    assert main(["failures", str(r), "--out", str(out)]) == 0
    assert len(json.loads(out.read_text())["runs"]) == 1
    assert main(["failures", str(r), "--ledger", str(out), "--out", str(out)]) == 0
    assert len(json.loads(out.read_text())["runs"]) == 1
    assert "0 new trial(s)" in capsys.readouterr().out


def test_rerun_failure_wins_and_overrides_make_a_new_trial():
    led = F.empty()
    F.add(led, _rec([{"dataset": "chinook", "seed": 1, "generation": "ok"}]))
    F.add(led, _rec([{"dataset": "chinook", "seed": 1, "generation": "failed", "returncode": -9, "error": "x"}],
                    started="2026-12-08T00:00:00Z"))
    s = F.summary(led)
    assert (s["runs"], s["failures"]) == (1, 1)                                # never hides a failure
    rec = _rec([{"dataset": "chinook", "seed": 1, "generation": "ok", "overrides": ["synthesis.scale.default=2"]}])
    assert F.add(led, rec) == 1


def test_interrupted_generation_counts_and_fake_is_excluded():
    led = F.empty()
    rec = _rec([{"dataset": "fake", "seed": 1, "error": "pytest wrote no junit report"}])
    rec["pending"] = {"tpcds_sf1|1": {"dataset": "tpcds_sf1", "seed": 1, "generation": None},
                      "mimic_demo|1": {"dataset": "mimic_demo", "seed": 1, "generation": "ok"}}
    assert F.add(led, rec) == 2
    s = F.summary(led)
    assert (s["runs"], s["failures"], s["classes"]["interrupted"]) == (2, 1, 1)
    assert "fake" not in s["datasets"]
