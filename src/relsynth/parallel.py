# SPDX-License-Identifier: Apache-2.0
"""Parallel work inside one run: the worker count, and a map over independent jobs.

    from relsynth import parallel
    with parallel.using(parallel.resolve_workers("auto")):
        fitted = parallel.pmap(fit_one, jobs, shared=state)

`synthesis.workers` (default ``auto``) sets how many processes the fit, the sample and the assessment may use:
``auto`` is the number of CPUs this process may run on (its CPU affinity, and a container's CPU limit from cgroup
v1 or v2), an integer is that many.  Results never depend on it: every job draws from its own random stream,
keyed by labels that name the job (relsynth.runtime.streams, Prop. 950), and results are collected in job order.

`pmap` forks a pool of worker processes on Linux (the shared state is inherited copy-on-write, not pickled), and
runs the jobs one after the other in this process when one worker is set, when there is one job, on platforms
without fork, or inside a worker (no nested pools).  Each worker limits its BLAS/OpenMP threads to its share of
the CPUs, so N processes do not each start a thread per CPU.
"""
from __future__ import annotations

import contextlib
import contextvars
import gc
import math
import os
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

# the count of the running fit / sample / assessment (set by `using`); a context variable, so threads of one
# process (an application serving several requests) each keep their own
_WORKERS: contextvars.ContextVar[int] = contextvars.ContextVar("relsynth_workers", default=1)
_POOL_LOCK = threading.RLock()  # _SHARED is read by the workers when the pool forks: one pool start at a time
_IN_WORKER = False      # True inside a pool worker: pmap runs serially there
_SHARED: Any = None     # the shared state of the running pmap, inherited by forked workers
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _cgroup_cpus() -> float | None:
    """The CPU limit of this process's cgroup (v2 cpu.max, else v1 cfs quota/period), None without one."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass                            # no cgroup v2 limit file (or not Linux): try cgroup v1 below
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0 and p > 0:
            return q / p
    except (OSError, ValueError):
        pass                            # no cgroup v1 quota either: the process has no CPU limit
    return None


def available_cpus() -> int:
    """CPUs this process may use: its affinity (os.sched_getaffinity, or os.process_cpu_count on 3.13+) capped
    by the container's CPU limit (rounded up, at least 1)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = (getattr(os, "process_cpu_count", None) or os.cpu_count)() or 1
    lim = _cgroup_cpus()
    if lim is not None:
        n = min(n, max(1, math.ceil(lim)))
    return max(1, int(n))


def resolve_workers(value: Any = "auto") -> int:
    """The worker count of a `synthesis.workers` value: auto (or None) is available_cpus(); an integer >= 1 is
    used as given."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return available_cpus()
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"synthesis.workers must be auto or an integer >= 1, not {value!r}") from None
    if n < 1:
        raise ValueError(f"synthesis.workers must be auto or an integer >= 1, not {value!r}")
    return n


def current() -> int:
    """The worker count in effect (1 inside a worker)."""
    return 1 if _IN_WORKER else _WORKERS.get()


@contextlib.contextmanager
def using(workers: int) -> Iterator[int]:
    """Set the worker count for the work inside the block (restored after it)."""
    token = _WORKERS.set(max(1, int(workers)))
    try:
        yield _WORKERS.get()
    finally:
        _WORKERS.reset(token)


def _fork_available() -> bool:
    import multiprocessing as mp
    return sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods()


@contextlib.contextmanager
def fork_guard() -> Iterator[None]:
    """Fork worker processes inside this block (one fork at a time in this process).

    Garbage that is still uncollected when a process forks is collected later in the child, and its finalizers
    run there.  Libraries that keep their own threads are not fork-safe: a DuckDB database closed by such a
    finalizer joins its scheduler threads, which do not exist in the child, and the worker hangs for ever
    (seen in CI: test_duckfiles, a source read through DuckDB, then a forked copula fit).  So the garbage is
    collected here, in the parent, where the threads exist, and every object the child inherits is frozen
    (gc.freeze): the child's collector never finalizes them.  The parent's collector is unfrozen after the
    fork; freezing also keeps the inherited heap from being copied page by page when the child collects."""
    with _POOL_LOCK:
        gc.collect()
        gc.freeze()
        try:
            yield
        finally:
            gc.unfreeze()


def _init_worker(threads: int) -> None:
    global _IN_WORKER
    _IN_WORKER = True
    for v in _THREAD_VARS:
        os.environ[v] = str(threads)
    # The BLAS pool started in the parent is inherited with its full thread count, and the variables above
    # are read only when a pool starts: limit it in place.  Without this, n workers each run cpus BLAS
    # threads that spin against each other (a 5600 x 19 logistic fit took 0.5 s instead of 5 ms).
    from threadpoolctl import threadpool_limits
    threadpool_limits(threads)


def _run(arg: tuple[Callable, Any]) -> Any:
    fn, item = arg
    return fn(_SHARED, item)


def pmap(fn: Callable[[Any, Any], Any], items: Sequence[Any], shared: Any = None,
         workers: int | None = None) -> list:
    """[fn(shared, item) for item in items], with up to `workers` (default: current()) forked processes.
    fn must be a module-level function; its results are pickled back; the order of items is kept."""
    global _SHARED
    items = list(items)
    n = min(current() if workers is None else max(1, int(workers)), len(items))
    if n <= 1 or _IN_WORKER or not _fork_available():
        return [fn(shared, x) for x in items]
    import multiprocessing as mp
    threads = max(1, available_cpus() // n)
    with fork_guard():              # the workers are forked here and keep the shared state they see now
        _SHARED = shared
        try:
            pool = mp.get_context("fork").Pool(n, initializer=_init_worker, initargs=(threads,))
        finally:
            _SHARED = None
    try:
        return pool.map(_run, [(fn, x) for x in items], chunksize=1)
    finally:
        pool.close()
        pool.join()
