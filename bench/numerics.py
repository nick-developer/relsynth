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


def pin() -> dict:
    """Set the pin in this process's environment (inherited by every run process) unless NumPy is
    already loaded here or RELSYNTH_BENCH_NATIVE_SIMD is set; returns the pin in effect."""
    if platform.machine().lower() in ("x86_64", "amd64") and not os.environ.get("RELSYNTH_BENCH_NATIVE_SIMD") \
            and "numpy" not in sys.modules:
        for k, v in NUMERICS_PIN.items():
            os.environ.setdefault(k, v)
    return {k: os.environ[k] for k in NUMERICS_PIN if k in os.environ}


pin()
