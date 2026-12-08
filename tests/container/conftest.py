# SPDX-License-Identifier: Apache-2.0
"""Tests of the built Docker images (2.4.0 Alpha, workstream C).

    RELSYNTH_IMAGE=relsynth:test RELSYNTH_SERVICE_IMAGE=relsynth-service:test \
        pytest tests/container --basetemp /tmp/rs-container

They are skipped unless the image variables are set and a Docker daemon answers. Commands run in the
image the way a hardened deployment runs it: read-only root filesystem, a tmpfs at /tmp, every
capability dropped, no-new-privileges. Host test folders are mounted at the same path in the
container, so paths in specs and arguments need no translation.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

HARDENED = ("--read-only", "--tmpfs", "/tmp:rw,size=512m", "--cap-drop", "ALL",  # noqa: S108 - container tmpfs
            "--security-opt", "no-new-privileges")


def _docker_ok() -> bool:
    exe = shutil.which("docker")
    return bool(exe) and subprocess.run([exe, "info"], capture_output=True, check=False).returncode == 0


HOST = "@host"   # RELSYNTH_IMAGE=@host: the commands run in this interpreter (checks the tests, not an image)


def image_or_skip(var: str) -> str:
    tag = os.environ.get(var)
    if not tag:
        pytest.skip(f"{var} is not set: no image to test")
    if tag != HOST and not _docker_ok():
        pytest.skip("no Docker daemon")
    return tag


@pytest.fixture(scope="session")
def cli_image() -> str:
    return image_or_skip("RELSYNTH_IMAGE")


@pytest.fixture(scope="session")
def service_image() -> str:
    return image_or_skip("RELSYNTH_SERVICE_IMAGE")


def docker(*args: str, check: bool = False, timeout: float = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check,  # noqa: S603,S607
                          timeout=timeout)


def run_in_image(image: str, args, mounts=(), user: str | None = None, env: dict | None = None,
                 workdir: str | None = None, entrypoint: str | None = None) -> subprocess.CompletedProcess:
    """`docker run` of the image, hardened, on the host network (test databases listen on localhost)."""
    if image == HOST:
        exe = [sys.executable] if entrypoint == "python" else [sys.executable, "-m", "relsynth"]
        return subprocess.run([*exe, *[str(a) for a in args]], capture_output=True, text=True, check=False,  # noqa: S603
                              cwd=workdir, env={**os.environ, **(env or {})}, timeout=900)
    cmd = ["run", "--rm", "--network", "host", *HARDENED]
    for m in mounts:
        cmd += ["-v", f"{m}:{m}"]
    if user:
        cmd += ["--user", user]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    if workdir:
        cmd += ["-w", workdir]
    if entrypoint:
        cmd += ["--entrypoint", entrypoint]
    return docker(*cmd, image, *[str(a) for a in args])


def echo(r: subprocess.CompletedProcess) -> int:
    """Write a container's output where pytest's capsys reads it, and return its exit code."""
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode
