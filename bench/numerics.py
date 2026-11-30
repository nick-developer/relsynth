# SPDX-License-Identifier: Apache-2.0
"""Numerics of benchmark runs pinned to one instruction set (imported first by python -m bench)."""
from __future__ import annotations

import os
import platform
import sys

# Numerics pinned to one instruction set before NumPy loads (here and in every run process, which
# inherits the environment): NumPy dispatches its loops (sums, exp, log, sorting) on AVX-512 where the
# CPU has it, which changes the last bits of floating-point results. The engine's draws depend on
# those bits, so the same commit and seed gave different synthetic data on GitHub's AVX2-only runners
# (AMD EPYC 7763) than on its AVX-512 ones (EPYC 9V74, Xeon 6975P): Adult's singling-out risk 0.0593
# against 0.0286, reproduced on one machine by switching AVX-512 off. Every x86-64 runner has AVX2, so
# the bench uses NumPy's AVX2 code paths; RELSYNTH_BENCH_NATIVE_SIMD=1 keeps the CPU's own (results
# then match only like CPUs). OpenBLAS keeps its own kernel choice: forcing OPENBLAS_CORETYPE=Haswell
# crashed runs natively (SIGSEGV in gemm and later in unrelated code) on EPYC 9V74 runners, and it
# moved only 4 of Adult's 69 compared values.
NUMERICS_PIN = {"NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}
# NumPy before 2.4 names the AVX-512 targets one by one (X86_V4 is the 2.4 grouping of them)
NUMERICS_PIN_PRE_24 = {"NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL "
                                                   "AVX512_ICL AVX512_SPR"}
# set by the caller: NumPy refuses both at once, so an enable list is the caller's choice and no pin is set
NUMERICS_KEYS = ("NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES")


def _pin_for_installed_numpy() -> dict:
    """The pin's feature names for the installed NumPy, read from its metadata (NumPy is not loaded)."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        major, minor = (int(x) for x in version("numpy").split(".")[:2])
    except (PackageNotFoundError, ValueError):
        return NUMERICS_PIN
    return NUMERICS_PIN if (major, minor) >= (2, 4) else NUMERICS_PIN_PRE_24


def pin() -> dict:
    """Set the pin in this process's environment (inherited by every run process) unless NumPy is
    already loaded here, RELSYNTH_BENCH_NATIVE_SIMD is set or the caller set NPY_ENABLE_CPU_FEATURES;
    returns the NumPy CPU-feature settings in effect."""
    if platform.machine().lower() in ("x86_64", "amd64") and not os.environ.get("RELSYNTH_BENCH_NATIVE_SIMD") \
            and not os.environ.get("NPY_ENABLE_CPU_FEATURES") and "numpy" not in sys.modules:
        for k, v in _pin_for_installed_numpy().items():
            os.environ.setdefault(k, v)
    return {k: os.environ[k] for k in NUMERICS_KEYS if os.environ.get(k)}


pin()
