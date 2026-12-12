# SPDX-License-Identifier: Apache-2.0
"""Speed profile of synthesis and assessment (2.4.0 Alpha, workstream C, step 1: measure first).

    python -m bench.profile DATASET [--seed 1] [--out profile.json] [--py-spy HZ] [--suites quality,privacy]
    python -m bench.profile --cli [--out cli.json]          # CLI start time and its slowest imports

For one bench dataset it runs `relsynth run` (as the bench does: same spec, source and seed) and then the
bench's quality and privacy assessments, each as a child process, and records for each:

* wall seconds, CPU seconds and peak resident memory of the whole process tree;
* the time per stage: the engine logs one progress line per stage on stderr; each line is time-stamped
  here when it arrives, and the CPU seconds and memory of the tree between two lines belong to the
  earlier line's stage;
* cores busy: CPU seconds / wall seconds, per stage and over the run, next to the cores of the machine,
  so a serial stage on a 4-core runner reads 1.0 of 4;
* with --py-spy HZ, each run sampled by py-spy (non-blocking, so the run is not paused), summarised as the functions with the
  most own and inclusive samples (relsynth frames first), to show where serial time goes.

The numbers are a measurement, not a check: nothing here passes or fails.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

from .numerics import pin as pin_numerics  # first: pins the numerics before NumPy loads, as python -m bench does

pin_numerics()          # done by the import already; explicit, and a no-op once NumPy is loaded

ROOT = Path(__file__).resolve().parents[1]
_LINE = re.compile(r"^\[relsynth \d\d:\d\d:\d\d\] (.*)$")
_NUM = re.compile(r"\s*\(.*?\)|\s*\d[\d,./]*\s*(s|rows|of \d+)?\b|:\s*$")


def stage_key(msg: str) -> str:
    """The stage a progress line names, without its counts: 'fit: Gibbs sweep 3/120 (0.1s per sweep)' and
    'fit: Gibbs sweep 4/120 ...' are one stage 'fit: Gibbs sweep'."""
    return re.sub(r"\s+", " ", _NUM.sub(" ", msg)).strip().rstrip(":").strip() or msg[:60]


def _tree(pid: int):
    import psutil
    try:
        p = psutil.Process(pid)
        return [p, *p.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def _sample(procs: dict) -> tuple[float, float]:
    """(CPU seconds, resident GiB) of the tree; CPU of children that already exited is kept in `procs`."""
    import psutil
    cpu = rss = 0.0
    for p in list(procs.values()):
        try:
            t = p.cpu_times()
            procs[p.pid]._last = t.user + t.system
            rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass                # the process ended (or is not ours): its last CPU time still counts below
        cpu += getattr(procs[p.pid], "_last", 0.0)
    return cpu, rss / (1 << 30)


def track(cmd: list[str], env: dict, period: float = 0.25) -> dict:
    """Run cmd and measure it: wall, CPU, peak memory, cores busy, and the stages of its progress lines."""
    t0 = time.monotonic()
    with tempfile.TemporaryFile() as fo:
        p = subprocess.Popen(cmd, stdout=fo, stderr=subprocess.PIPE, env=env)  # noqa: S603 (bench's own command)
        lines: list[tuple[float, str]] = []
        samples: list[tuple[float, float, float]] = []
        done = threading.Event()

        def read():
            for raw in p.stderr:
                lines.append((time.monotonic() - t0, raw.decode("utf-8", "replace").rstrip()))

        def sample():
            procs: dict = {}
            while not done.is_set():
                for q in _tree(p.pid):
                    procs.setdefault(q.pid, q)
                cpu, rss = _sample(procs)
                samples.append((time.monotonic() - t0, cpu, rss))
                done.wait(period)

        rt = threading.Thread(target=read, daemon=True)
        st = threading.Thread(target=sample, daemon=True)
        rt.start()
        st.start()
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.monotonic() - t0
        done.set()
        rt.join(10)
        st.join(10)
        fo.seek(0)
        stdout = fo.read().decode("utf-8", "replace")
    # wait4 counts the child and the children it waited for; under py-spy the measured run is a grandchild
    # that py-spy may not wait for, so the sampled tree's CPU (the last sample) is the floor
    cpu = max(ru.ru_utime + ru.ru_stime, samples[-1][1] if samples else 0.0)
    rec = {"cmd": " ".join(map(str, cmd[1:6])) + " ...", "exit_code": os.waitstatus_to_exitcode(status),
           "wall_s": round(wall, 2), "cpu_s": round(cpu, 1), "cores_busy": round(cpu / wall, 2) if wall else None,
           "peak_rss_gib": round(ru.ru_maxrss / (1 << 20), 3),
           "peak_tree_rss_gib": round(max((s[2] for s in samples), default=0.0), 3)}
    rec["stages"] = stages(lines, samples, wall)
    rec["stderr_tail"] = [x for _, x in lines[-15:]] if rec["exit_code"] not in (0, 1) else []
    rec["_stdout"] = stdout
    return rec


def stages(lines: list[tuple[float, str]], samples: list[tuple[float, float, float]], wall: float) -> list[dict]:
    """Seconds, CPU seconds, cores busy and peak memory per stage (repeated lines of a stage add up), in
    the order the stages first appear; time before the first progress line is 'start (imports, connect)'."""
    marks = [(0.0, "start (imports, connect, read spec)")]
    for t, line in lines:
        m = _LINE.match(line)
        if m:
            marks.append((t, stage_key(m.group(1))))
    marks.append((wall, None))

    times = [s[0] for s in samples]

    def cpu_at(t):
        i = bisect.bisect_right(times, t)
        return samples[i - 1][1] if i else 0.0

    out: dict[str, dict] = {}
    for (a, key), (b, _) in zip(marks, marks[1:]):
        if key is None:
            continue
        d = out.setdefault(key, {"stage": key, "wall_s": 0.0, "cpu_s": 0.0, "peak_rss_gib": 0.0})
        d["wall_s"] += b - a
        d["cpu_s"] += max(0.0, cpu_at(b) - cpu_at(a))
        i, j = bisect.bisect_left(times, a), bisect.bisect_right(times, b)
        d["peak_rss_gib"] = max([d["peak_rss_gib"], *(s[2] for s in samples[i:j])])
    for d in out.values():
        d["cores_busy"] = round(d["cpu_s"] / d["wall_s"], 2) if d["wall_s"] > 0.05 else None
        d["wall_s"], d["cpu_s"], d["peak_rss_gib"] = round(d["wall_s"], 2), round(d["cpu_s"], 1), \
            round(d["peak_rss_gib"], 3)
    return list(out.values())


def summarise_collapsed(text: str, top: int = 30) -> dict:
    """Own and inclusive sample shares per function from collapsed stacks ('f1;f2;f3 count' per line)."""
    own, incl, total = Counter(), Counter(), 0
    for line in text.splitlines():
        stack, _, n = line.rpartition(" ")
        if not stack or not n.isdigit():
            continue
        n = int(n)
        total += n
        frames = [re.sub(r"\s*\(([^()]*?)(?::\d+)?\)$", r" (\1)", f) for f in stack.split(";")]
        frames = [f for f in frames if not f.startswith("process ")]
        if frames:
            own[frames[-1]] += n
        for f in set(frames):
            incl[f] += n

    def rows(c, pick=lambda f: True):
        return [{"function": f, "share": round(n / total, 4)} for f, n in c.most_common() if pick(f)][:top]
    rel = lambda f: "relsynth" in f  # noqa: E731
    return {"samples": total, "own_top": rows(own), "inclusive_top_relsynth": rows(incl, rel)}


def cli_start(runs: int = 10) -> dict:
    """`relsynth --help` wall seconds over `runs` runs, and the slowest imports of `import relsynth.cli`."""
    found = shutil.which("relsynth")            # relsynth, or relsynth.exe on Windows
    exe, pre = (found, []) if found else (sys.executable, ["-m", "relsynth"])
    times = []
    for _ in range(runs):
        t0 = time.monotonic()
        subprocess.run([exe, *pre, "--help"], capture_output=True, check=True)  # noqa: S603
        times.append(time.monotonic() - t0)
    r = subprocess.run([sys.executable, "-X", "importtime", "-c", "import relsynth.cli"],  # noqa: S603
                       capture_output=True, text=True, check=True)
    mods = []
    for line in r.stderr.splitlines():
        parts = line.split("|")
        if len(parts) == 3 and parts[1].strip().isdigit():
            mods.append((int(parts[1]), parts[2].rstrip()))
    total = max((us for us, _ in mods), default=0)
    top = [{"module": m.strip(), "depth": (len(m) - len(m.lstrip())) // 2, "cumulative_s": round(us / 1e6, 3)}
           for us, m in sorted(mods, reverse=True) if (len(m) - len(m.lstrip())) // 2 <= 2][:25]
    return {"help_wall_s": {"median": round(statistics.median(times), 3), "min": round(min(times), 3),
                            "max": round(max(times), 3), "runs": runs},
            "import_relsynth_cli_s": round(total / 1e6, 3), "slowest_imports": top}


def _cpu_model() -> str:
    """The CPU model name (Linux /proc/cpuinfo), else the platform's processor or machine."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass                    # no /proc (not Linux): the platform's own name below
    return platform.processor() or platform.machine()


def machine() -> dict:
    import psutil
    return {"cores_logical": os.cpu_count(), "cores_physical": psutil.cpu_count(logical=False),
            "memory_gib": round(psutil.virtual_memory().total / (1 << 30), 1), "platform": platform.platform(),
            "python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
            "cpu_model": _cpu_model()}


def _json_in(text: str) -> dict:
    """The JSON object in a run's stdout (py-spy adds its own lines around it)."""
    i = text.find("{")
    return json.JSONDecoder().raw_decode(text[i:])[0] if i >= 0 else {}


def _wrap(cmd: list[str], raw: Path | None, rate: int) -> list[str]:
    """cmd, or cmd under py-spy (non-blocking sampling, so the run is not paused; all subprocesses)."""
    exe = shutil.which("py-spy") if raw else None
    if not exe:
        return cmd
    return [exe, "record", "--nonblocking", "--subprocesses", "--format", "raw", "--rate", str(rate),
            "--output", str(raw), "--", *cmd]


def measure(cmd: list[str], env: dict, raw: Path | None, rate: int) -> dict:
    """One measured run of cmd; with raw, under py-spy, and the sampled stacks summarised as well."""
    r = track(_wrap(cmd, raw, rate), env)
    if raw is not None:
        r["profiler"] = summarise_collapsed(raw.read_text(encoding="utf-8")) if raw.exists() else \
            {"error": "py-spy not installed or wrote nothing"}
    return r


def profile_dataset(name: str, seed: int, suites: list[str], rate: int, work: Path, save) -> dict:
    """Measure synthesis, then the quality and privacy assessments, of one bench dataset; `save` is called
    after each part, so a job stopped by its time limit keeps what it measured."""
    from .datasets import DATASETS
    from .runner import _source_overrides
    ds = DATASETS[name]
    t0 = time.monotonic()
    location = ds.location()
    spec = Path(ds.spec())
    rec: dict = {"dataset": name, "seed": seed, "prepare_s": round(time.monotonic() - t0, 1),
                 "overrides": list(ds.overrides), "profiler_rate_hz": rate or None}
    save(rec)
    env = {k: v for k, v in os.environ.items() if k != "RELSYNTH_QUIET"}
    env["PYTHONPATH"] = str(ROOT)
    out = work / "synthetic"
    sets = [x for o in ds.overrides for x in ("--set", o)]
    cmd = [sys.executable, "-m", "relsynth", "run", str(spec), *_source_overrides(location), "--target",
           f"csv:{out}", "--seed", str(seed), "--bundle", str(work / "bundle.json"), "--json", *sets]
    raw = (lambda part: work / f"{part}.pyspy.txt") if rate else (lambda part: None)
    r = measure(cmd, env, raw("synthesis"), rate)
    try:
        doc = _json_in(r.pop("_stdout"))
        rec["rows"] = doc.get("rows")
        rec["rows_total"] = sum(doc["rows"].values()) if isinstance(doc.get("rows"), dict) else None
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        pass                    # the run printed no row counts (it failed): the record keeps its error
    rec["synthesis"] = r
    save(rec)
    aenv = {**env, "RELSYNTH_QUIET": "1"}
    jobs = []
    if "quality" in suites and ds.quality is not None and out.exists():
        jobs.append(("quality", str(out)))
    if "privacy" in suites and ds.privacy is not None:
        jobs.append(("privacy", str(seed)))
    for suite, arg in jobs:
        q = [sys.executable, "-m", "bench.assess", suite, name, location, arg, str(work / f"{suite}.json"), *sets]
        rec[suite] = measure(q, aenv, raw(suite), rate)
        rec[suite].pop("_stdout", None)
        save(rec)
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.profile", description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--suites", default="quality,privacy")
    ap.add_argument("--py-spy", type=int, default=0, dest="rate", metavar="HZ",
                    help="also sample each run with py-spy at HZ samples per second (0: off)")
    ap.add_argument("--cli", action="store_true", help="measure CLI start instead of a dataset")
    ap.add_argument("--out", default="profile.json")
    a = ap.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    doc: dict = {"machine": machine(), "relsynth": _version()}
    if a.cli:
        doc["cli"] = cli_start()
    elif a.dataset:
        def save(rec):
            doc["run"] = rec
            Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix=f"profile-{a.dataset}-") as tmp:
            profile_dataset(a.dataset, a.seed, a.suites.split(","), a.rate, Path(tmp), save)
            for f in Path(tmp).glob("*.pyspy.txt"):   # keep the raw stacks next to the summary
                shutil.copy(f, Path(a.out).with_name(f"{Path(a.out).stem}-{f.name}"))
    else:
        ap.error("give a dataset or --cli")
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    from .profile_report import main as report   # the readable summary in the job log
    return report([a.out])


def _version() -> str:
    from importlib.metadata import version
    return version("relsynth")


if __name__ == "__main__":
    sys.exit(main())
