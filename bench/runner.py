# SPDX-License-Identifier: Apache-2.0
"""Run the golden databases and the fake suite, and store one history record.

Each real database is synthesised with `relsynth run` in a subprocess (so that
one run's memory never carries into the next), once per seed, and scored by
relsynth's scorecard and by the database's own domain checks.  The fake suite
is the statistical check suite C00-C78 (pytest -m science), whose checks are
seeded internally.  The record holds the version, commit, seed and machine of
every result (bench/README.md describes the format).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import defusedxml.ElementTree as ET  # XML without entity expansion or external entities

from . import regress
from .numerics import NUMERICS_KEYS
from .datasets import DATASETS, INTROSPECT_MAX_GIB, _rss_gib, available, is_private, private_store, say

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1


def machine() -> dict:
    import numpy
    import pandas
    import scipy
    cpu = platform.processor() or ""
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"node": os.environ.get("RELSYNTH_BENCH_MACHINE") or platform.node(), "platform": platform.platform(),
            "cpu": cpu, "cpus": os.cpu_count(), "python": platform.python_version(),
            "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
            "ci": bool(os.environ.get("CI")),
            "numerics": {k: os.environ[k] for k in NUMERICS_KEYS if os.environ.get(k)}}


def git() -> dict:
    def g(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S603, S607
        return r.stdout.strip()
    return {"sha": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


def relsynth_version() -> str:
    from relsynth import __version__
    return __version__


def _source_overrides(location: str) -> list[str]:
    kind, path = location.split(":", 1)
    return ["--set", f"source.kind={kind}", "--set", f"source.path={path}"]


SUITES = ("scorecard", "quality", "privacy", "repro")


def _watch(p, label: str, done: threading.Event) -> None:
    """Print a child's resident memory every 5 minutes; above INTROSPECT_MAX_GIB stop it with SIGABRT, so
    Python's fault handler writes where it was into its stderr (kept in the record) instead of a 16 GB runner
    being killed without a word."""
    import signal
    start = last = time.monotonic()
    peak = 0.0
    while not done.wait(2):
        rss = _rss_gib(p.pid)
        peak = max(peak, rss)
        if rss > INTROSPECT_MAX_GIB:
            say(f"{label}: {rss:.1f} GiB (limit {INTROSPECT_MAX_GIB:g}); stopped, its traceback is in the record")
            p.send_signal(signal.SIGABRT)
            return
        if time.monotonic() - last >= 300:
            last = time.monotonic()
            say(f"{label}: running {(last - start) / 60:.0f} min, memory {rss:.1f} GiB (peak {peak:.1f})")


def _run_child(cmd: list[str], env: dict, echo: bool = False) -> tuple[int, str, str, dict]:
    """(exit code, stdout, stderr, cost) of a child process; cost is its own CPU
    seconds and peak resident memory (os.wait4 reads them for this child only)."""
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=subprocess.PIPE if echo else fe,  # noqa: S603
                             env={**env, "PYTHONFAULTHANDLER": "1"})
        done = threading.Event()
        threading.Thread(target=_watch, args=(p, " ".join(map(str, cmd[2:4])), done), daemon=True).start()
        tee = None
        if echo:                 # progress lines in the job log as they come, and kept for the record
            def copy():
                for line in p.stderr:
                    fe.write(line)
                    sys.stderr.write(line.decode("utf-8", "replace"))
                    sys.stderr.flush()
            tee = threading.Thread(target=copy, daemon=True)
            tee.start()
        _, status, ru = os.wait4(p.pid, 0)
        done.set()
        if tee is not None:
            tee.join(timeout=10)
        p.returncode = os.waitstatus_to_exitcode(status)
        fo.seek(0)
        fe.seek(0)
        out, err = fo.read().decode("utf-8", "replace"), fe.read().decode("utf-8", "replace")
    peak = ru.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    return p.returncode, out, err, {"cpu_seconds": round(ru.ru_utime + ru.ru_stime, 1), "peak_mib": round(peak, 1)}


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(folder: Path) -> str:
    """SHA-256 over the synthetic files, in name order."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(folder.glob("*")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _tail(err: str, n: int) -> str:
    """The last n characters of a child's stderr, or, when the memory watchdog aborted it, its
    faulthandler traceback (the stack sits before the list of extension modules, which alone
    fills the tail)."""
    i = err.rfind("Current thread")
    if i >= 0:
        j = err.find("Extension modules", i)
        return err[i:j if j > i else None].strip()[:n]
    return err[-n:]


def _assess(suite: str, name: str, location: str, arg: str, overrides: list[str], tmp: str) -> tuple[list, dict]:
    out = Path(tmp) / f"{suite}.json"
    cmd = [sys.executable, "-m", "bench.assess", suite, name, location, arg, str(out),
           *[x for o in overrides for x in ("--set", o)]]
    rc, _o, err, cost = _run_child(cmd, {**os.environ, "RELSYNTH_QUIET": "1", "PYTHONPATH": str(ROOT)})
    if rc or not out.exists():
        return [], {"error": f"{suite} assessment failed ({rc}): {_tail(err, 1500)}"}
    doc = json.loads(out.read_text(encoding="utf-8"))
    return doc["checks"], {"seconds": doc["seconds"], **cost,
                           **({"score_parts": doc["score_parts"]} if doc.get("score_parts") else {})}


def run_score(rec: dict, pcheck: dict | None, items: list | None = None) -> dict | None:
    """The universal score of one run (relsynth.quality.score): the quality suite's fidelity, utility and
    integrity check scores, and the privacy area from the privacy suite (internal context) and the quick
    check of `relsynth run`, and the run's own scorecard privacy items (`items`: distance to closest
    record, exact copies, rare-text copies; a failed one sets the privacy gate).  Kept in the record as an
    aggregate, outside the judged checks, so it never
    changes a regression verdict.  None without a quality suite."""
    from relsynth.quality import score as S
    qp = (rec.get("quality") or {}).pop("score_parts", None)
    if not qp:
        return None
    pp = (rec.get("privacy") or {}).pop("score_parts", None) or {}
    from relsynth.generators.selection import PRIVACY_METRICS
    entries = list(pp.get("privacy_checks") or [])
    from relsynth.quality.report import _scorecard_checks          # the 2.0 report's reading (direction)
    passthrough = [c for c in _scorecard_checks({"scorecard": {"items": [
        {"value": None, "limit": None, **i} for i in items or [] if i.get("metric") in PRIVACY_METRICS]}})]
    quick, _notes = S.privacy_entries(passthrough=passthrough, quick=pcheck)
    entries += quick
    areas = {a: qp["areas"].get(a) for a in ("fidelity", "utility", "integrity")}
    areas["privacy"] = S.area_score([(e["family"], e["score"]) for e in entries])[0]
    cfg = S.resolve()
    flags = {"privacy_fail": any(e["status"] == "fail" for e in entries),
             "integrity_fail": bool(qp.get("integrity_fail")), "privacy_missing": areas["privacy"] is None}
    overall, used = S.overall(areas, cfg["weights"])
    grade, band, applied = S.grade(overall, cfg["bands"], cfg["gates"], **flags)
    return {"areas": {a: None if v is None else round(v, 1) for a, v in areas.items()},
            "overall": None if overall is None else round(overall, 1), "grade": grade, "band_grade": band,
            "gates_applied": applied}


DOCUMENT_SETS = ("supplies", "analytics", "geospatial", "weather")   # the PR tier's MongoDB samples


def run_documents(name: str, seed: int) -> dict:
    """The MongoDB sample datasets through relsynth.documents (benchmarks/documents/run_documents.py), one item
    per check: every synthetic document valid and every reference resolved (exact), and each calibrated shape
    metric under its limit."""
    from .datasets import CACHE
    rec = {"dataset": name, "seed": seed}
    with tempfile.TemporaryDirectory(prefix=f"bench-{name}-") as tmp:
        def one(st):
            # the sets are independent (each has its own seed-given model and work folder), so they run as
            # parallel children: one after another they took 16 minutes, past the PR tier's 15
            cmd = [sys.executable, str(ROOT / "benchmarks" / "documents" / "run_documents.py"), "--out", tmp,
                   "--cache", str(CACHE / "documents"), "--sets", st, "--seed", str(seed),
                   "--splits", str((DATASETS[name].quality or {}).get("splits", 10))]
            return _run_child(cmd, {**os.environ, "RELSYNTH_QUIET": "1", "PYTHONPATH": str(ROOT)})
        from concurrent.futures import ThreadPoolExecutor
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=len(DOCUMENT_SETS)) as pool:
            done = dict(zip(DOCUMENT_SETS, pool.map(one, DOCUMENT_SETS)))
        rec["seconds"] = round(time.time() - t0, 1)
        rec["cost"] = {"cpu_seconds": round(sum(d[3]["cpu_seconds"] for d in done.values()), 1),
                       "peak_mib": round(sum(d[3]["peak_mib"] for d in done.values()), 1)}
        checks, rows = [], {}
        for st in DOCUMENT_SETS:
            f = Path(tmp) / f"{st}.json"
            if not f.exists():
                rc, _o, err, _c = done[st]
                rec["error"] = f"documents set {st} wrote no result ({rc}): {_tail(err, 1500)}"
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            rows.update({f"{st}.{c}": n for c, n in r["documents"].items()})
            for c, v in r["collections"].items():
                checks.append({"id": f"documents:{st}.{c}|valid", "pass": v["valid"] == 1.0, "value": v["valid"],
                               "real": 1.0})
                for m, (val, lim) in v["metrics"].items():
                    checks.append({"id": f"documents:{st}.{c}|{m}", "pass": m not in v["fails"], "value": val,
                                   "limit": lim})
            for ref in r["references"]:
                rid = ref.get("reference", "?")
                checks.append({"id": f"documents:{st}|reference {rid}", "pass": ref["share"] == 1.0,
                               "value": ref["share"], "real": 1.0})
        rec["rows"], rec["checks"] = rows, checks
    return rec


def run_real(name: str, seed: int, pushdown: str = "auto", overrides: tuple[str, ...] = (),
             suites: tuple[str, ...] = SUITES, on_generation=None) -> dict:
    """One dataset and seed.  on_generation(outcome): called with None just before `relsynth run` starts
    and with "ok" or "failed" when it ends, so that the record marks a generation interrupted by a
    timeout (bench/failures.py)."""
    ds = DATASETS[name]
    if ds.kind == "documents":
        return run_documents(name, seed)
    overrides = (*ds.overrides, *overrides)
    rec = {"dataset": name, "seed": seed, "pushdown": pushdown}
    if overrides:
        rec["overrides"] = list(overrides)
    try:
        location = ds.location()
    except Exception as e:  # noqa: BLE001 (a build failure is a result of the dataset, not a crash)
        rec["error"] = f"build: {e}"[-2000:]
        return rec
    try:
        spec_path = Path(ds.spec())
    except Exception as e:  # noqa: BLE001 (an introspect failure is a result of the dataset, not a crash)
        rec["error"] = f"spec: {e}"[-2000:]
        return rec
    rec["spec_sha256"] = _sha(spec_path)
    with tempfile.TemporaryDirectory(prefix=f"bench-{name}-") as tmp:
        out = Path(tmp) / "synthetic"

        def synth(target: Path) -> tuple[int, str, str, dict, float]:
            cmd = [sys.executable, "-m", "relsynth", "run", str(spec_path), *_source_overrides(location),
                   "--target", f"csv:{target}", "--seed", str(seed), "--pushdown", pushdown, "--bundle",
                   str(Path(tmp) / "bundle.json"), "--json", *[x for o in overrides for x in ("--set", o)]]
            t0 = time.time()
            # its progress (stage by stage) is echoed, so a job log shows where a large set spends its hours
            rc, so, se, cost = _run_child(cmd, {k: v for k, v in os.environ.items() if k != "RELSYNTH_QUIET"},
                                          echo=True)
            return rc, so, se, cost, round(time.time() - t0, 1)

        mark = on_generation or (lambda outcome: None)
        mark(None)
        rc, stdout, stderr, cost, rec["seconds"] = synth(out)
        rec["cost"] = cost
        # generation outcome (fit + sample + write) for the failure counter (bench/failures.py)
        rec["generation"], rec["returncode"] = "failed", rc
        try:
            doc = json.loads(stdout)
        except json.JSONDecodeError:
            rec["error"] = _tail(stderr or stdout, 2000)
            mark("failed")
            return rec
        rec["exit_code"] = doc.get("exit_code")
        rec["rows"] = doc.get("rows")
        rec["pushed"] = sorted((doc.get("pushdown") or {}).get("pushed") or {})
        if doc.get("errors"):
            rec["error"] = json.dumps(doc["errors"])[-2000:]
        elif rc not in (0, 1):                   # 1 is a quality gate, which the scorecard reports anyway
            rec["error"] = f"relsynth exited with {rc}: " + _tail(stderr or "", 2000)
        else:
            rec["generation"] = "ok"
        mark(rec["generation"])
        sc = doc.get("scorecard") or {}
        rec["scorecard"] = {"passed": sc.get("passed"), "total": sc.get("total")}
        if doc.get("generator_selection"):
            # synthesis.generator_selection: the chosen generators and each candidate's trial result
            rec["generator_selection"] = doc["generator_selection"]
        # every scorecard item is in the diagnostics bundle (aggregates only)
        bundle = Path(tmp) / "bundle.json"
        bdoc = json.loads(bundle.read_text()) if bundle.exists() else {}
        items = ((bdoc.get("evaluation") or {}).get("scorecard") or {}).get("items", [])
        checks = [{"id": f"scorecard:{i['area']}|{i['metric']}", "pass": bool(i["pass"]), "value": i.get("value"),
                   "limit": i.get("limit")} for i in items]
        # the quick privacy check of `relsynth run` (G5): each attack's AUC is tracked for the drift rule R4
        pcheck = bdoc.get("privacy_check") or {}
        for att, v in (pcheck.get("attacks") or {}).items():
            if v.get("auc") is not None:
                checks.append({"id": f"metric:privacy_check_{att}_auc", "pass": None, "value": round(v["auc"], 6),
                               "direction": "lower"})
        if pcheck.get("status"):
            rec["privacy_check"] = {"status": pcheck.get("status"), "seconds": pcheck.get("seconds")}
        if ds.checks is not None and out.exists():
            try:
                for k, (real, syn) in ds.checks(location, out).items():
                    checks.append(domain_item(k, real, syn))
            except Exception as e:  # noqa: BLE001 (a failing domain check is a result, not a crash)
                rec["error"] = f"domain checks failed: {e!r}"
        if ds.generic and out.exists():
            from .checks import generic
            try:
                for k, (real, syn) in generic.checks(spec_path, location, out).items():
                    checks.append(domain_item(k, real, syn))
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"schema checks failed: {e!r}"
        # generation cost (docs/acceptance-metrics.md, generation_cost): recorded, compared as a note only
        n_rows = sum((rec.get("rows") or {}).values()) if isinstance(rec.get("rows"), dict) else None
        if n_rows:
            checks.append({"id": "metric:cpu_seconds_per_million_rows", "pass": None, "kind": "cost",
                           "value": round(cost["cpu_seconds"] / n_rows * 1e6, 1), "direction": "lower"})
            checks.append({"id": "metric:peak_memory_mib", "pass": None, "kind": "cost",
                           "value": cost["peak_mib"], "direction": "lower"})
        if "repro" in suites and ds.repro and out.exists() and not rec.get("error"):
            again = Path(tmp) / "again"
            synth(again)
            same = again.exists() and _digest(again) == _digest(out)
            checks.append({"id": "goal:deterministic", "pass": same, "value": float(same), "real": 1.0})
        if "quality" in suites and ds.quality is not None and out.exists() and not rec.get("error"):
            q, info = _assess("quality", name, location, str(out), list(overrides), tmp)
            checks += q
            rec["quality"] = info
        if "privacy" in suites and ds.privacy is not None:
            q, info = _assess("privacy", name, location, str(seed), list(overrides), tmp)
            checks += q
            rec["privacy"] = info
        for k in ("quality", "privacy"):
            if (rec.get(k) or {}).get("error") and not rec.get("error"):
                rec["error"] = rec[k]["error"]
        sc = run_score(rec, pcheck, items)
        if sc is not None:
            rec["score"] = sc
        rec["checks"] = checks
    return rec


# A domain measure that is a distance from the real data (a total variation, a largest difference): its
# real value is the distance of the real data from itself, 0 by construction, so it is no identity. It is
# tracked instead (lower is better), and the drift rule R4 judges it against the baseline.
_DISTANCE = re.compile(r"total variation|\bTVD\b|distance|\|diff\|", re.IGNORECASE)


def domain_item(name: str, real, syn) -> dict:
    """A domain check passes when the synthetic value equals the real one on an
    identity (a share of 0 or 1: every row obeys the rule, or none breaks it);
    a distance from the real data is tracked for drift (R4); other measures
    (distributions, counts) are recorded without a verdict."""
    def f(v):
        try:
            return None if v is None else round(float(v), 6)
        except (TypeError, ValueError):
            return None
    r, s = f(real), f(syn)
    if _DISTANCE.search(name) or name.startswith("T17"):     # T17: Contoso's source-vs-synthetic comparisons
        return {"id": f"domain:{name}", "pass": None, "value": s, "real": r, "direction": "lower"}
    identity = r is not None and r in (0.0, 1.0)
    return {"id": f"domain:{name}", "pass": (s == r) if identity else None, "value": s, "real": r}


def _failure_text(el, limit: int = 600) -> str:
    """The assertion of a failed junit test case on one line, at most `limit` characters
    (the message attribute, else the last line of its text).  A longer message keeps its
    start (the check and what it compared) and its end (where a traceback names the
    exception), with " ... " between them."""
    lines = (el.text or "").strip().splitlines()
    text = " ".join((el.get("message") or (lines[-1] if lines else "") or "no message").split())
    if len(text) <= limit:
        return text
    head = max(1, (limit - 5) // 3)
    return text[:head] + " ... " + text[len(text) - (limit - 5 - head):]


def run_fake(shard: str | None = None) -> dict:
    """The statistical check suite C00-C78, one result per check."""
    rec = {"dataset": "fake", "seed": None}
    with tempfile.TemporaryDirectory(prefix="bench-fake-") as tmp:
        junit = Path(tmp) / "science.xml"
        env = {**os.environ}
        if shard:
            env["RELSYNTH_SCIENCE_SHARD"] = shard
        t0 = time.time()
        subprocess.run([sys.executable, "-m", "pytest", "-m", "science", "-q", "-p", "no:cacheprovider",  # noqa: S603
                        f"--junitxml={junit}", str(ROOT / "tests" / "science")], cwd=ROOT, env=env, check=False,
                       stdout=subprocess.DEVNULL)
        rec["seconds"] = round(time.time() - t0, 1)
        checks = []
        if junit.exists():
            for tc in ET.parse(junit).getroot().iter("testcase"):
                m = re.search(r"\[(C\d+)\]", tc.get("name", ""))
                if not m:
                    continue
                skipped = tc.find("skipped") is not None
                bad = tc.find("failure") if tc.find("failure") is not None else tc.find("error")
                failed = bad is not None
                if failed:
                    # the reason in the job log: a failed check is otherwise only "pass: false"
                    print(f"[bench] fake suite: {m.group(1)} failed: {_failure_text(bad)}", flush=True)
                checks.append({"id": f"science:{m.group(1)}", "pass": None if skipped else not failed})
        else:
            rec["error"] = "pytest wrote no junit report"
        rec["checks"] = checks
    return rec


def private_path(record_path: Path) -> Path:
    store = private_store()
    if store is None:
        raise RuntimeError("a private dataset ran without RELSYNTH_BENCH_BI_DIR")
    return store / "history" / Path(record_path).name


def load_record(path: Path) -> dict:
    """A record with the runs of its private part, where the private store has it."""
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    store = private_store()
    pp = store / "history" / Path(path).name if store else None
    if pp is not None and pp.exists():
        priv = json.loads(pp.read_text(encoding="utf-8"))["runs"]
        rec["runs"] = [r for r in rec["runs"] if not r.get("private")] + priv
    return rec


def run(datasets: list[str], seeds: list[int] | None, *, fake: bool = True, pushdown: str = "auto",
        out_dir: Path | None = None, label: str = "", overrides: tuple[str, ...] = (),
        suites: tuple[str, ...] = SUITES, jobs: int = 1) -> Path:
    record = {"schema": SCHEMA, "relsynth": relsynth_version(), "git": git(), "machine": machine(),
              "started": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "label": label,
              "seeds": seeds or "per dataset", "suites": list(suites), "runs": []}
    if overrides:
        record["overrides"] = list(overrides)
    out_dir = Path(out_dir or ROOT / "bench" / "history")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = record["started"].replace(":", "").replace("-", "")[:15]
    node = re.sub(r"[^A-Za-z0-9]+", "-", record["machine"]["node"])[:24]
    base = f"{stamp}-{record['git']['sha'][:7] or 'nogit'}-{node}"
    path = out_dir / f"{base}.json"
    k = 1
    while True:                                  # claim a name: runs may start in the same second (in parallel)
        try:
            path.open("x").close()
            break
        except FileExistsError:
            k += 1
            path = out_dir / f"{base}-{k}.json"

    def save():
        # results of a private dataset (even aggregates) stay out of the repository: they go to the same
        # file name in the private store, and the public record keeps only a note that they ran
        pub = {**record, "runs": [r if not is_private(r["dataset"]) or "skipped" in r else
                                  {"dataset": r["dataset"], "seed": r.get("seed"), "private": True}
                                  for r in record["runs"]]}
        path.write_text(json.dumps(pub, indent=1) + "\n", encoding="utf-8")
        priv = [r for r in record["runs"] if is_private(r["dataset"]) and "skipped" not in r]
        if priv:
            pp = private_path(path)
            pp.parent.mkdir(parents=True, exist_ok=True)
            pp.write_text(json.dumps({**record, "runs": priv}, indent=1) + "\n", encoding="utf-8")

    save()                                       # a record is valid JSON from the start

    tasks = []
    for name in datasets:
        ok, why = available(name)
        if not ok:
            say(f"{name}: skipped ({why})")
            record["runs"].append({"dataset": name, "skipped": why})
            continue
        if jobs > 1 and DATASETS[name].kind == "relational":
            try:                                 # build and draft once, before runs share them
                DATASETS[name].location()
                DATASETS[name].spec()
            except Exception as e:  # noqa: BLE001 (reported by each run of the dataset)
                say(f"{name}: build or draft failed: {e}")
        tasks += [(name, seed) for seed in seeds or DATASETS[name].seeds]
    order = {t: i for i, t in enumerate(tasks)}
    lock = threading.Lock()

    def one(task):
        name, seed = task
        say(f"{name} seed {seed} ...")

        def mark(outcome):
            # a generation in progress is in the saved record, so a run cut off by the job's time limit
            # still counts as an interrupted generation (bench/failures.py)
            with lock:
                pend = record.setdefault("pending", {})
                pend[f"{name}|{seed}"] = {"dataset": name, "seed": seed, "generation": outcome}
                save()
        r = run_real(name, seed, pushdown, overrides, suites, on_generation=mark)
        sc = r.get("scorecard") or {}
        failed = lambda *p: sum(1 for c in r.get("checks", []) if c["id"].startswith(p) and c["pass"] is False)  # noqa: E731
        say(f"{name} seed {seed}: scorecard {sc.get('passed')}/{sc.get('total')}, {failed('domain')} domain "
            f"identities broken, {failed('quality', 'area')} quality, {failed('privacy')} privacy and "
            f"{failed('goal')} goal checks failed, {r.get('seconds')} s (+{(r.get('quality') or {}).get('seconds', 0)} s "
            f"quality, +{(r.get('privacy') or {}).get('seconds', 0)} s privacy)"
            + (f", ERROR {regress.error_summary(r['error'])}" if r.get("error") else ""))
        acc: dict = {}
        for c in r.get("checks", []):
            why = c["pass"] is False and regress.accepted_reason({name: DATASETS[name].accepted}, name, c["id"])
            if why:
                acc.setdefault(why, []).append(c["id"])
        for why, ids in acc.items():
            say(f"{name} seed {seed}: {len(ids)} failed check(s) are accepted drift: {why} (e.g. {ids[0]})")
        with lock:
            (record.get("pending") or {}).pop(f"{name}|{seed}", None)
            record["runs"].append(r)
            # the record lists runs in task order, whichever finished first
            record["runs"].sort(key=lambda x: order.get((x["dataset"], x.get("seed")), -1))
            save()

    if jobs > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=jobs) as pool:   # each run is its own processes; threads only wait
            # the longest runs start first, so that the slowest set does not start last and set the wall time
            list(pool.map(one, sorted(tasks, key=lambda t: -DATASETS[t[0]].minutes)))
    else:
        for t in tasks:
            one(t)
    if fake:
        say("fake suite (pytest -m science) ...")
        r = run_fake(os.environ.get("RELSYNTH_SCIENCE_SHARD"))
        say(f"fake suite: {sum(1 for c in r['checks'] if c['pass'])}/{len(r['checks'])} checks pass, {r['seconds']} s")
        record["runs"].append(r)
    record["finished"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    save()
    return path
