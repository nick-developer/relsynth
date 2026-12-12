# SPDX-License-Identifier: Apache-2.0
"""Speed gate (2.4.0 Alpha, workstream C): synthesis, assessment and CLI start against a stored baseline.

    python -m bench.speed run DATASET [DATASET ...] [--out speed.json]    # measure (no profiler)
    python -m bench.speed check speed.json [--baseline bench/speed_baseline.json] [--band 0.25]
    python -m bench.speed check speed.json --update                       # write the baseline instead

`run` measures each dataset as bench.profile does (`relsynth run`, then the bench's quality assessment;
wall, CPU and time per stage) without py-spy, the CLI start, and a fixed calibration workload before and
after (single-threaded NumPy, pandas and pure Python, so it reads the speed of one core of this runner).

`check` compares every measured time with the baseline after dividing both by their run's calibration
seconds, so a slower or busier runner does not read as a regression and a faster one does not hide one:

    ratio = (seconds / calibration) / (baseline seconds / baseline calibration)

It fails (exit 1) when a part (synthesis, quality, CLI start) or a stage that took at least --min-seconds in
the baseline has a ratio above 1 + band (default 0.25: more than 25% slower).  Stages and datasets that
are not in both records are listed, not judged.  Without a baseline file it passes and says so.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .numerics import pin as pin_numerics  # first: pins the numerics before NumPy loads, as python -m bench does

pin_numerics()          # done by the import already; explicit, and a no-op once NumPy is loaded

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "bench" / "speed_baseline.json"

# one core of fixed work: sorting, a small matrix product, a group-by, text factorising and a Python loop
_CALIBRATION = r"""
import time, numpy as np, pandas as pd
rng = np.random.default_rng(0)
t0 = time.perf_counter()
x = rng.standard_normal(6_000_000); np.sort(x)
a = rng.standard_normal((300, 300))
for _ in range(60):
    a = a @ a.T; a /= np.abs(a).max()
df = pd.DataFrame({"k": rng.integers(0, 1000, 3_000_000), "v": rng.standard_normal(3_000_000)})
df.groupby("k")["v"].agg(["mean", "std", "count"])
s = pd.Series(rng.integers(0, 5000, 1_500_000)).astype(str); pd.factorize(s)
t = 0
for i in range(6_000_000):
    t += i % 7
print(time.perf_counter() - t0)
"""


def calibrate(runs: int = 5) -> float:
    """Median seconds of the calibration workload, each run in a fresh single-threaded interpreter."""
    env = {**os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    times = []
    for _ in range(runs):
        r = subprocess.run([sys.executable, "-c", _CALIBRATION], capture_output=True, text=True,  # noqa: S603
                           check=True, env=env)
        times.append(float(r.stdout.strip().splitlines()[-1]))
    return statistics.median(times)


def measure_all(datasets: list[str], seed: int = 1) -> dict:
    """Calibration before, every dataset (synthesis and quality), the CLI start, calibration after."""
    from .profile import _version, cli_start, machine, profile_dataset
    doc: dict = {"machine": machine(), "relsynth": _version(), "calibration_s": {"before": calibrate()}}
    doc["datasets"] = {}
    for name in datasets:
        with tempfile.TemporaryDirectory(prefix=f"speed-{name}-") as tmp:
            doc["datasets"][name] = profile_dataset(name, seed, ["quality"], 0, Path(tmp), lambda rec: None)
    doc["cli"] = cli_start()
    doc["calibration_s"]["after"] = calibrate()
    doc["calibration_s"]["mean"] = round(statistics.fmean(doc["calibration_s"][k] for k in ("before", "after")), 4)
    return doc


def times(doc: dict) -> dict[str, float]:
    """Every judged time of a speed record: dataset parts, their stages, and the CLI start."""
    out: dict[str, float] = {}
    for name, rec in (doc.get("datasets") or {}).items():
        for part in ("synthesis", "quality"):
            r = rec.get(part)
            if not isinstance(r, dict) or r.get("exit_code") not in (0, None) or r.get("wall_s") is None:
                continue
            out[f"{name} / {part}"] = float(r["wall_s"])
            for st in r.get("stages") or []:
                if part == "synthesis" and st.get("wall_s") is not None:
                    out[f"{name} / {part} / {st['stage']}"] = float(st["wall_s"])
    cli = (doc.get("cli") or {}).get("help_wall_s") or {}
    if cli.get("median") is not None:
        out["cli / --help"] = float(cli["median"])
    return out


def errors(doc: dict) -> list[str]:
    """Measured parts of a speed record that did not finish (a non-zero exit or no time): a run that fails is
    not fast, so the check fails on it instead of leaving it out of the comparison."""
    out = []
    for name, rec in (doc.get("datasets") or {}).items():
        for part in ("synthesis", "quality"):
            r = rec.get(part)
            if isinstance(r, dict) and (r.get("exit_code") not in (0, None) or r.get("wall_s") is None):
                out.append(f"{name} / {part} (exit {r.get('exit_code')})")
    return out


def compare(head: dict, base: dict, band: float = 0.25, min_seconds: float = 5.0) -> dict:
    """Ratios of head's normalised times to base's; failures are judged times with a ratio above 1 + band
    (parts and CLI start always; stages when their baseline time is at least min_seconds)."""
    ch, cb = float(head["calibration_s"]["mean"]), float(base["calibration_s"]["mean"])
    th, tb = times(head), times(base)
    rows, failed = [], []
    for k in sorted(set(th) & set(tb)):
        stage = k.count(" / ") >= 2
        judged = not stage or tb[k] >= min_seconds
        ratio = (th[k] / ch) / (tb[k] / cb) if tb[k] > 0 else float("inf")
        row = {"time": k, "baseline_s": round(tb[k], 2), "head_s": round(th[k], 2), "ratio": round(ratio, 3),
               "judged": judged, "status": ("slower" if ratio > 1 + band else "ok") if judged else "info"}
        rows.append(row)
        if row["status"] == "slower":
            failed.append(k)
    return {"band": band, "min_seconds": min_seconds, "calibration": {"head": ch, "baseline": cb}, "rows": rows,
            "failed": failed, "errors": errors(head),
            "only_head": sorted(set(th) - set(tb)), "only_baseline": sorted(set(tb) - set(th))}


def report(res: dict) -> str:
    """The comparison as Markdown."""
    c = res["calibration"]
    lines = [f"Speed check: band +{res['band']:.0%}, stages judged from {res['min_seconds']:g} s; calibration "
             f"{c['head']:.3f} s here vs {c['baseline']:.3f} s in the baseline (times are compared per "
             "calibration second).", "", "| time | baseline s | this run s | normalised ratio | status |",
             "|---|---|---|---|---|"]
    for r in res["rows"]:
        if r["judged"] or r["ratio"] > 1 + res["band"]:
            lines.append(f"| {r['time']} | {r['baseline_s']} | {r['head_s']} | {r['ratio']:.2f} | {r['status']} |")
    if res["only_head"] or res["only_baseline"]:
        lines += ["", f"Not compared (in one record only): {len(res['only_head'])} new, "
                  f"{len(res['only_baseline'])} gone."]
    if res.get("errors"):
        lines += ["", f"**{len(res['errors'])} measurement(s) failed:** " + "; ".join(res["errors"])]
    lines += ["", f"**{len(res['failed'])} slower than the band**" if res["failed"] else "**all within the band**"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.speed", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure datasets, the CLI start and the calibration workload")
    r.add_argument("datasets", nargs="+")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--out", default="speed.json")
    c = sub.add_parser("check", help="compare a speed record with the baseline")
    c.add_argument("record")
    c.add_argument("--baseline", default=str(BASELINE))
    c.add_argument("--band", type=float, default=0.25)
    c.add_argument("--min-seconds", type=float, default=5.0)
    c.add_argument("--update", action="store_true", help="write the record as the baseline instead")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        t0 = time.monotonic()
        doc = measure_all(a.datasets, a.seed)
        doc["seconds"] = round(time.monotonic() - t0, 1)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(json.dumps({k: doc[k] for k in ("machine", "calibration_s", "seconds")}))
        print(json.dumps({k: round(v, 2) for k, v in times(doc).items()}, indent=1))
        return 0
    head = json.loads(Path(a.record).read_text(encoding="utf-8"))
    if a.update:
        Path(a.baseline).write_text(json.dumps(head, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {a.baseline}")
        return 0
    if not Path(a.baseline).exists():
        print(f"no baseline at {a.baseline}: nothing to compare (record one with --update)")
        for e in errors(head):
            print(f"measurement failed: {e}")
        return 1 if errors(head) else 0
    res = compare(head, json.loads(Path(a.baseline).read_text(encoding="utf-8")), a.band, a.min_seconds)
    print(report(res))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report(res) + "\n")
    return 1 if res["failed"] or res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
