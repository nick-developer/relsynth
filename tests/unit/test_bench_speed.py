# SPDX-License-Identifier: Apache-2.0
"""The speed gate's comparison (bench/speed.py): normalised by calibration, band, judged stages."""
import json

from bench import speed


def _doc(cal, synth, stage, quality, cli=0.3):
    return {"calibration_s": {"mean": cal},
            "datasets": {"chinook": {"synthesis": {"exit_code": 0, "wall_s": synth,
                                                   "stages": [{"stage": "fit: Gibbs sweep", "wall_s": stage},
                                                              {"stage": "fit: tiny", "wall_s": 0.5 * stage / 10}]},
                                     "quality": {"exit_code": 0, "wall_s": quality}}},
            "cli": {"help_wall_s": {"median": cli}}}


def test_same_times_on_a_slower_runner_pass():
    base = _doc(1.0, 100.0, 40.0, 50.0)
    head = _doc(1.6, 160.0, 64.0, 80.0, cli=0.48)          # everything 1.6x on a runner 1.6x slower
    res = speed.compare(head, base)
    assert not res["failed"] and all(abs(r["ratio"] - 1) < 1e-9 for r in res["rows"])


def test_a_stage_over_the_band_fails_and_small_stages_are_not_judged():
    base = _doc(1.0, 100.0, 40.0, 50.0)
    head = _doc(1.0, 112.0, 52.0, 50.0)                     # the Gibbs stage 30% slower, the run 12%
    head["datasets"]["chinook"]["synthesis"]["stages"][1]["wall_s"] = 10.0   # a 2 s stage, now 10 s: info only
    res = speed.compare(head, base)
    assert res["failed"] == ["chinook / synthesis / fit: Gibbs sweep"]
    tiny = next(r for r in res["rows"] if r["time"].endswith("fit: tiny"))
    assert tiny["status"] == "info" and not tiny["judged"]
    assert "1 slower than the band" in speed.report(res)


def test_a_failed_part_is_not_compared_and_fails_the_check(tmp_path):
    base = _doc(1.0, 100.0, 40.0, 50.0)
    head = _doc(1.0, 100.0, 40.0, 50.0)
    head["datasets"]["chinook"]["quality"]["exit_code"] = 1
    res = speed.compare(head, base)
    assert "chinook / quality" in res["only_baseline"] and res["errors"] == ["chinook / quality (exit 1)"]
    assert "1 measurement(s) failed" in speed.report(res)
    rec, b = tmp_path / "speed.json", tmp_path / "base.json"
    rec.write_text(json.dumps(head))
    b.write_text(json.dumps(base))
    assert speed.main(["check", str(rec), "--baseline", str(b)]) == 1
    assert speed.main(["check", str(rec), "--baseline", str(tmp_path / "none.json")]) == 1
    # a dataset that was not measured (AdventureWorks on pull requests) is not a failure
    del head["datasets"]["chinook"]
    rec.write_text(json.dumps(head))
    assert speed.main(["check", str(rec), "--baseline", str(b)]) == 0


def test_check_without_baseline_passes_and_update_writes_it(tmp_path, capsys):
    rec = tmp_path / "speed.json"
    rec.write_text(json.dumps(_doc(1.0, 100.0, 40.0, 50.0)))
    base = tmp_path / "base.json"
    assert speed.main(["check", str(rec), "--baseline", str(base)]) == 0
    assert "no baseline" in capsys.readouterr().out
    assert speed.main(["check", str(rec), "--baseline", str(base), "--update"]) == 0
    assert speed.main(["check", str(rec), "--baseline", str(base)]) == 0
    slow = _doc(1.0, 130.0, 40.0, 50.0)
    rec.write_text(json.dumps(slow))
    assert speed.main(["check", str(rec), "--baseline", str(base)]) == 1
