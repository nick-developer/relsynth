# SPDX-License-Identifier: Apache-2.0
"""relsynth.parallel: worker count (auto from affinity and container limit), the process map, and the output's
independence from the number of workers under keyed streams (synthesis.streams, synthesis.workers)."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from relsynth import parallel


def _square(shared, x):
    return shared * x * x, parallel.current()


def test_pmap_keeps_order_and_runs_serially_inside_workers():
    with parallel.using(3):
        out = parallel.pmap(_square, range(7), shared=2)
    assert [v for v, _ in out] == [2 * x * x for x in range(7)]
    # inside a worker the count is 1; without fork (macOS, Windows) pmap runs serially in this process
    assert {c for _, c in out} == ({1} if parallel._fork_available() else {3})


def test_pmap_serial_with_one_worker_or_one_item():
    with parallel.using(1):
        assert parallel.pmap(_square, [3], shared=1) == [(9, 1)]
    with parallel.using(4):
        assert parallel.pmap(_square, [3], shared=1) == [(9, 4)]   # one job: in this process


def _blas_threads(shared, x):
    from threadpoolctl import threadpool_info
    np.ones((64, 64)) @ np.ones(64)                      # make sure the BLAS library is loaded
    return sorted({i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"})


def test_workers_limit_the_blas_pool_they_inherit(monkeypatch):
    """Forked workers inherit the parent's BLAS pool at full size; each must run cpus // workers threads, else
    the workers' BLAS threads spin against each other."""
    from threadpoolctl import threadpool_info
    np.ones((64, 64)) @ np.ones(64)
    if not parallel._fork_available():
        pytest.skip("pmap runs serially without fork")
    if not any(i["user_api"] == "blas" for i in threadpool_info()):
        pytest.skip("no BLAS library visible to threadpoolctl")
    monkeypatch.setattr(parallel, "available_cpus", lambda: 4)
    with parallel.using(2):
        out = parallel.pmap(_blas_threads, range(2))
    assert out == [[2], [2]]


def test_resolve_workers():
    assert parallel.resolve_workers(3) == 3
    assert parallel.resolve_workers("auto") == parallel.available_cpus() >= 1
    assert parallel.resolve_workers(None) == parallel.available_cpus()
    for bad in (0, -2, "many", 1.5j):
        with pytest.raises(ValueError):
            parallel.resolve_workers(bad)


def test_container_cpu_limit_caps_the_count(monkeypatch):
    monkeypatch.setattr(parallel, "_cgroup_cpus", lambda: None)
    n = parallel.available_cpus()                       # affinity, or the process's CPU count where none
    assert n >= 1
    monkeypatch.setattr(parallel, "_cgroup_cpus", lambda: 1.5)
    assert parallel.available_cpus() == min(2, n)


def test_cgroup_v2_and_v1_files(tmp_path, monkeypatch):
    real = parallel.Path

    def fake(root):
        return lambda p: real(str(root) + p)
    (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
    (tmp_path / "sys/fs/cgroup/cpu.max").write_text("250000 100000\n")
    monkeypatch.setattr(parallel, "Path", fake(tmp_path))
    assert parallel._cgroup_cpus() == 2.5
    (tmp_path / "sys/fs/cgroup/cpu.max").write_text("max 100000\n")
    assert parallel._cgroup_cpus() is None
    (tmp_path / "sys/fs/cgroup/cpu").mkdir()
    (tmp_path / "sys/fs/cgroup/cpu/cpu.cfs_quota_us").write_text("300000")
    (tmp_path / "sys/fs/cgroup/cpu/cpu.cfs_period_us").write_text("100000")
    assert parallel._cgroup_cpus() == 3.0


def _digest(tables) -> str:
    h = hashlib.sha256()
    for t in sorted(tables):
        h.update(t.encode())
        h.update(tables[t].to_csv(index=False).encode())
    return h.hexdigest()


def _scenario(name):
    from tests.fakedata.scenarios import SCENARIOS
    tables, spec, _ = SCENARIOS[name]()
    return tables, spec


def _sample(spec, tables, **synthesis):
    import copy

    from relsynth.engine import Synthesizer
    from relsynth.spec import load_spec
    s = copy.deepcopy(spec)
    s.setdefault("synthesis", {}).update({"seed": 5, **synthesis})
    return Synthesizer(load_spec(s)).fit(tables).sample()


@pytest.mark.parametrize("scenario", ["S2_star", "S4_tree"])
def test_same_output_for_one_and_three_workers(scenario):
    tables, spec = _scenario(scenario)
    assert _digest(_sample(spec, tables, workers=1)) == _digest(_sample(spec, tables, workers=3))


def test_keyed_and_sequential_streams_differ_but_both_validate():
    tables, spec = _scenario("S2_star")
    a = _sample(spec, tables)
    b = _sample(spec, tables, streams="sequential", runtime={"executor": "none"})
    assert _digest(a) != _digest(b) and set(a) == set(b)


def test_invalid_settings_are_refused():
    import copy

    from relsynth.spec import SpecError, load_spec
    _, spec = _scenario("S2_star")
    for k, v in (("workers", 0), ("workers", "lots"), ("streams", "random"), ("runtime", {"executor": "gpu"})):
        s = copy.deepcopy(spec)
        s.setdefault("synthesis", {})[k] = v
        with pytest.raises(SpecError):
            load_spec(s)


def test_job_streams_do_not_depend_on_order():
    from relsynth.runtime.streams import stream
    a = [stream(1, "fit", "attributes", t).random(3) for t in ("A", "B")]
    b = [stream(1, "fit", "attributes", t).random(3) for t in ("B", "A")][::-1]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_worker_count_is_per_thread():
    """Two threads of one process (an application serving two requests) each keep their own worker count."""
    import threading
    seen = {}
    gate = threading.Barrier(2)

    def run(k, n):
        with parallel.using(n):
            gate.wait()
            seen[k] = parallel.current()

    ts = [threading.Thread(target=run, args=(k, n)) for k, n in (("a", 2), ("b", 5))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert seen == {"a": 2, "b": 5}
    assert parallel.current() == 1


def _executor_in_worker(syn, x):
    return syn._runtime_executor({"executor": x})["executor"]


def test_a_pool_worker_samples_its_partitions_locally():
    """Inside a pool worker (a shadow fit) the runtime never starts a process pool of its own."""
    if not parallel._fork_available():
        pytest.skip("pmap runs serially without fork")

    class Syn:
        from relsynth.engine import Synthesizer
        _runtime_executor = Synthesizer._runtime_executor

        def workers(self):
            return 4

    with parallel.using(2):
        out = parallel.pmap(_executor_in_worker, ["auto", "process"], shared=Syn())
    assert out == ["local", "local"]
    assert _executor_in_worker(Syn(), "auto") == "process"


_DUCKDB_GARBAGE = r'''
import gc, sys
import duckdb
from relsynth import parallel, runtime

class Holder:
    """A DuckDB database that ran a parallel query (its scheduler threads are up), in a reference cycle."""
    def __init__(self):
        self.con = duckdb.connect()
        self.con.execute("select sum(i) from range(5000000) t(i)").fetchall()
        self.me = self

def job(shared, i):
    gc.collect()        # a collection in the worker would finalize the inherited databases
    return i

gc.disable()            # keep the cycles uncollected until the pool forks
for _ in range(8):
    Holder()
with parallel.using(4):
    assert parallel.pmap(job, range(8)) == list(range(8))
from relsynth.runtime.executors import ProcessExecutor
for _ in range(8):
    Holder()
assert ProcessExecutor(4, "fork").map(job, list(range(8))) == list(range(8))
print("ok")
'''


@pytest.mark.skipif(not parallel._fork_available(), reason="fork pools only on Linux")
def test_forked_workers_do_not_finalize_inherited_duckdb_garbage(tmp_path):
    """A DuckDB database left as uncollected garbage when the pool forks used to be finalized in a worker, which
    joined scheduler threads that do not exist there and hung for ever (fork_guard collects and freezes first)."""
    pytest.importorskip("duckdb")
    import subprocess
    import sys
    script = tmp_path / "duckdb_garbage.py"
    script.write_text(_DUCKDB_GARBAGE)
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]


def test_cli_workers_override_is_its_own_option(tmp_path):
    """run/extend/verify --workers sets synthesis.workers; autotune's --workers (parallel seeds) does not."""
    import argparse

    import yaml

    from relsynth.cli import _spec
    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    spec = yaml.safe_load((root / "examples/chinook_model/spec.yaml").read_text())
    spec.setdefault("synthesis", {})["workers"] = 8
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    tune = argparse.Namespace(spec=str(p), workers=1, settings=None, set=["synthesis.seed=7"])
    assert _spec(tune).raw["synthesis"]["workers"] == 8
    run = argparse.Namespace(spec=str(p), synth_workers=2, settings=None, set=[])
    assert _spec(run).raw["synthesis"]["workers"] == 2
