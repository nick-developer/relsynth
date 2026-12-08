# SPDX-License-Identifier: Apache-2.0
"""Generation failure counter (docs/acceptance-metrics.md, generation_failures < 0.1%; Prop. 1937).

A *generation run* is one `relsynth run` of a bench dataset and seed (fit, sample and write). It fails when
relsynth ends with an error: no JSON result, errors in the result, or an exit code other than 0 or 1
(1 is a quality gate, reported by the scorecard). This is stricter than the documented definition (an
engine error, exit code 4): an invalid spec (2), a connection or file error (3) and a crash (no result, a
signal) count too, so a rate supported here is supported for engine errors alone. Each failure is
classed (engine, spec, io, crash) in the summary. Runs that never reached relsynth (the dataset could not be
built or its spec drafted) and the document sets are not generation runs. A failed domain, schema or
quality check after a successful run is a quality result, not a generation failure.

The counter keeps a ledger of trials keyed by (commit, dataset, seed, overrides): relsynth draws the same
dataset again for the same seed, so a rerun is not a new trial, and the same record counted twice adds
nothing. A rerun that fails turns its trial into a failure. A generation that a record marks as started but
not finished (cut off by the job's time limit) counts as an interrupted failure. The claim "fewer than
0.1% of runs fail" is supported at 95% confidence when the
one-sided Clopper-Pearson upper bound on the failure rate is below 0.001; with no failures in N runs that
bound is 1 - 0.05^(1/N), about 3/N, so it needs about 3,000 runs.

    python -m bench failures RECORDS... [--ledger IN.json] [--out OUT.json]
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

TARGET = 0.001            # the claimed failure rate (docs/acceptance-metrics.md)
CONFIDENCE = 0.95
REMOVED_LIMIT = 0.01      # rows_removed_share per table (same document)
SCHEMA = 1
_CLASSES = ("engine", "spec", "io", "reported", "crash", "interrupted")

_NOT_GENERATION = ("build:", "spec:")
_AFTER_GENERATION = ("domain checks failed", "schema checks failed", "quality assessment failed",
                     "privacy assessment failed")


def outcome(run: dict) -> str | None:
    """'ok', 'failed', or None when the record is not a generation run. Records written before the
    `generation` field existed are classified from their error text and exit code."""
    g = run.get("generation")
    if g in ("ok", "failed"):
        return g
    if "skipped" in run or str(run.get("dataset", "")).startswith("mongodb") or run.get("dataset") == "fake":
        return None                      # not a `relsynth run`: skipped, document sets, the statistical suite
    err = str(run.get("error") or "")
    if err.startswith(_NOT_GENERATION):
        return None
    if "documents set" in err:
        return None
    if "exit_code" not in run:
        # relsynth was started (a spec existed) but wrote no result
        return "failed" if err else None
    if err and not err.startswith(_AFTER_GENERATION) and (err.startswith("[") or err.startswith("relsynth exited")):
        return "failed"
    return "ok"


def failure_class(run: dict) -> str:
    """engine (exit 4), spec (2), io (3), reported (a result listing errors, other exit code),
    interrupted (cut off by the job's time limit) or crash (anything else, including no result)."""
    err = str(run.get("error") or "")
    if run.get("interrupted"):
        return "interrupted"
    rc = run.get("returncode")
    for code, name in ((4, "engine"), (2, "spec"), (3, "io")):
        if rc == code or err.startswith(f"relsynth exited with {code}:"):
            return name
    if "invalid spec" in err:
        return "spec"
    if err.startswith("["):
        return "reported"            # relsynth wrote a result that lists errors, with another exit code
    return "crash"


def removed_max(run: dict) -> float | None:
    """The largest per-table rows_removed_share of the run's scorecard (None when not reported)."""
    vals = [c.get("value") for c in run.get("checks") or [] if str(c.get("id", "")).endswith("|rows_removed_share")]
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return max(vals) if vals else None


def upper_bound(failures: int, runs: int, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson upper confidence bound on a binomial rate (1.0 with no runs)."""
    if runs <= 0:
        return 1.0
    if failures >= runs:
        return 1.0
    if failures == 0:
        return 1.0 - (1.0 - confidence) ** (1.0 / runs)
    from scipy.stats import beta
    return float(beta.ppf(confidence, failures + 1, runs - failures))


def runs_needed(failures: int = 0, target: float = TARGET, confidence: float = CONFIDENCE) -> int:
    """Smallest N with the upper bound below target, given `failures` failures among the N runs."""
    if failures == 0:
        return math.floor(math.log(1.0 - confidence) / math.log(1.0 - target)) + 1
    lo, hi = failures + 1, failures + 1
    while upper_bound(failures, hi, confidence) >= target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if upper_bound(failures, mid, confidence) < target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def empty() -> dict:
    return {"schema": SCHEMA, "runs": {}}


def _overrides_id(record: dict, run: dict) -> str:
    """A short digest of the spec overrides of a run (its own, else its record's): a run with other
    overrides draws another dataset, so it is another trial."""
    ov = run.get("overrides") or record.get("overrides") or []
    return hashlib.sha256(json.dumps(sorted(map(str, ov))).encode()).hexdigest()[:12] if ov else "-"


def add(ledger: dict, record: dict, source: str = "") -> int:
    """Add the generation runs of one bench record to the ledger; returns how many trials were new.

    A trial is one (commit, dataset, seed, overrides): relsynth draws the same dataset again for the same
    seed, so a rerun is not an independent trial (Prop. 1937). A rerun that fails where the trial had
    succeeded turns the trial into a failure (the count never hides a failure). A generation the record
    marks as started but not finished (the job's time limit cut it off) is an interrupted failure."""
    g = record.get("git")
    git = str((g.get("sha") if isinstance(g, dict) else g) or "")[:12]
    started = str(record.get("started") or "")
    done = {(r.get("dataset"), r.get("seed")) for r in record.get("runs") or []}
    runs = list(record.get("runs") or [])
    for p in (record.get("pending") or {}).values():
        if (p.get("dataset"), p.get("seed")) in done:
            continue
        o = p.get("generation")
        runs.append({"dataset": p.get("dataset"), "seed": p.get("seed"),
                     "generation": o if o in ("ok", "failed") else "failed",
                     **({} if o in ("ok", "failed") else {"error": "interrupted: the generation did not finish "
                                                                    "before the job ended", "interrupted": True})})
    new = 0
    for r in runs:
        o = outcome(r)
        if o is None:
            continue
        key = f"{git}|{r.get('dataset')}|{r.get('seed')}|{_overrides_id(record, r)}"
        e = {"dataset": r.get("dataset"), "seed": r.get("seed"), "git": git, "started": started,
             "label": record.get("label", ""), "outcome": o, "removed_max": removed_max(r)}
        if o == "failed":
            e["error"] = " ".join(str(r.get("error") or "").split())[:300]
            e["class"] = failure_class(r)
        if source:
            e["source"] = source
        old = ledger["runs"].get(key)
        if old is None:
            ledger["runs"][key] = e
            new += 1
        elif old["outcome"] == "ok" and o == "failed":
            ledger["runs"][key] = {**e, "reruns": old.get("reruns", 0) + 1}
        else:
            old["reruns"] = old.get("reruns", 0) + 1
    return new


def summary(ledger: dict) -> dict:
    runs = list(ledger["runs"].values())
    n = len(runs)
    f = sum(e["outcome"] == "failed" for e in runs)
    rem = [e["removed_max"] for e in runs if e.get("removed_max") is not None]
    ub = upper_bound(f, n)
    per: dict[str, list[int]] = {}
    for e in runs:
        c = per.setdefault(str(e["dataset"]), [0, 0])
        c[0] += 1
        c[1] += e["outcome"] == "failed"
    return {"runs": n, "failures": f, "rate": (f / n) if n else None, "upper_bound": ub,
            "confidence": CONFIDENCE, "target": TARGET, "supported": n > 0 and ub < TARGET,
            "runs_needed": runs_needed(f), "removed_runs": len(rem),
            "removed_over_limit": sum(v > REMOVED_LIMIT for v in rem),
            "classes": {c: sum(e.get("class") == c for e in runs) for c in _CLASSES},
            "datasets": {k: {"runs": v[0], "failures": v[1]} for k, v in sorted(per.items())},
            "failed": [e for e in runs if e["outcome"] == "failed"][-20:]}


def to_markdown(s: dict) -> str:
    rate = "n/a" if s["rate"] is None else f"{s['rate']:.4%}"
    verdict = ("supported" if s["supported"] else
               f"not yet supported: about {max(0, s['runs_needed'] - s['runs']):,} more runs without a failure"
               if s["failures"] == 0 else f"not yet supported: needs {s['runs_needed']:,} runs at {s['failures']} "
               "failure(s)")
    L = ["## Generation failures (target < 0.1%)", "",
         f"{s['runs']:,} generation runs, {s['failures']} failed ({rate}); one-sided {s['confidence']:.0%} upper "
         f"bound {s['upper_bound']:.4%}. Claim: {verdict}.", "",
         "Failures by class: " + ", ".join(f"{k} {v}" for k, v in s["classes"].items())
         + " (every exit code other than 0 and 1 counts; engine errors alone are exit code 4).", "",
         f"Rows removed by the sampler: {s['removed_over_limit']} of the {s['removed_runs']} runs that report "
         f"removed rows had a table above {REMOVED_LIMIT:.0%}.", "", "| Dataset | Runs | Failures |", "|---|---|---|"]
    L += [f"| {k} | {v['runs']} | {v['failures']} |" for k, v in s["datasets"].items()]
    if s["failed"]:
        L += ["", "Latest failures:", ""]
        L += [f"- {e['dataset']} seed {e['seed']} at {e['git']} ({e['started']}), {e.get('class')}: "
              f"{e.get('error', '')[:160]}"
              for e in s["failed"]]
    return "\n".join(L)


def load(path: str | Path | None) -> dict:
    if not path or not Path(path).exists():
        return empty()
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA or not isinstance(d.get("runs"), dict):
        raise ValueError(f"{path}: not a failure ledger (schema {SCHEMA})")
    return d
