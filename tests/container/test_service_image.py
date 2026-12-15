# SPDX-License-Identifier: Apache-2.0
"""The service image (deploy/docker/Dockerfile.service), started as a restricted platform runs it:
an arbitrary uid with group 0, read-only root filesystem, every capability dropped, no-new-privileges,
writable only at /var/lib/relsynth and /tmp. The full API flows (SSO, runs, approvals, workers,
Kubernetes) are the service-e2e workflow's; this checks the image itself."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid

import pytest

from relsynth import __version__

from .conftest import HARDENED, HOST, docker

PORT = 18090


@pytest.fixture(scope="module")
def image(service_image):
    if service_image == HOST:
        pytest.skip("the service tests need an image")
    return service_image


def _start(image, *extra_env, user="123456:0", publish=True):
    name = f"rs-svc-{uuid.uuid4().hex[:8]}"
    env = []
    for e in extra_env:
        env += ["-e", e]
    ports = ["-p", f"127.0.0.1:{PORT}:8080"] if publish else []
    r = docker("run", "-d", "--name", name, *ports, *HARDENED, "--user", user,
               "--tmpfs", "/var/lib/relsynth:rw,mode=0770,uid=123456,gid=0",
               "--health-interval", "2s", "--health-start-period", "1s", *env, image)
    assert r.returncode == 0, r.stderr
    return name


def _get(path, headers=None, timeout=60):
    """(status, JSON body) of a GET, waiting up to timeout seconds for the server to listen."""
    t0 = time.monotonic()
    while True:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers=headers or {})  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:  # noqa: S310 - local test server
                return resp.status, json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"null")
        except OSError:
            if time.monotonic() - t0 > timeout:
                raise
            time.sleep(0.5)


@pytest.fixture(scope="module")
def dev_service(image):
    name = _start(image, "RELSYNTH_SVC_AUTH_MODE=dev", "RELSYNTH_SVC_ALLOW_DEV_AUTH=true")
    try:
        yield name
    finally:
        logs = docker("logs", "--tail", "50", name)
        docker("rm", "-f", name)
        print(logs.stdout[-3000:], logs.stderr[-3000:])


def test_starts_hardened_under_an_arbitrary_uid_and_becomes_healthy(dev_service):
    assert _get("/healthz") == (200, {"status": "ok"})
    status, body = _get("/readyz")
    assert status == 200 and body == {"status": "ready", "version": __version__}
    health = None
    for _ in range(30):
        health = docker("inspect", "--format", "{{.State.Health.Status}}", dev_service).stdout.strip()
        if health == "healthy":
            break
        time.sleep(1)
    assert health == "healthy"
    top = docker("exec", dev_service, "python", "-c",
                 "import os; print(os.getuid(), os.getgid()); print(open('/proc/self/status').read())").stdout
    assert top.split()[:2] == ["123456", "0"]
    status_lines = dict(x.split(":", 1) for x in top.splitlines() if ":" in x)
    assert status_lines["NoNewPrivs"].strip() == "1" and int(status_lines["CapEff"].strip(), 16) == 0


def test_api_requires_authentication(dev_service):
    status, _ = _get("/api/v1/me")
    assert status == 401
    status, me = _get("/api/v1/me", headers={"X-Relsynth-Dev-User": "alice; acme:engineer"})
    assert status == 200 and me["subject"] == "alice" and me["tenants"] == {"acme": ["engineer"]}
    status, cfg = _get("/api/v1/ui-config")
    assert status == 200 and cfg["version"] == __version__


def test_root_filesystem_is_read_only_and_data_dir_writable(dev_service):
    r = docker("exec", dev_service, "python", "-c",
               "import pathlib; pathlib.Path('/var/lib/relsynth/probe').write_text('x'); "
               "open('/usr/local/probe', 'w')")
    assert r.returncode != 0 and "Read-only file system" in r.stderr


def test_refuses_to_start_without_an_identity_provider(image):
    """The image's default auth mode is OIDC: without an issuer it exits instead of serving unauthenticated."""
    name = _start(image, publish=False)
    try:
        for _ in range(60):
            state = docker("inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", name).stdout.split()
            if state and state[0] == "exited":
                break
            time.sleep(0.5)
        assert state[0] == "exited" and state[1] != "0"
    finally:
        docker("rm", "-f", name)


def test_labels_user_and_healthcheck(image):
    cfg = json.loads(docker("image", "inspect", image, check=True).stdout)[0]["Config"]
    labels = cfg["Labels"]
    for k in ("title", "source", "licenses", "version", "revision", "description"):
        assert labels.get(f"org.opencontainers.image.{k}"), k
    if os.environ.get("RELSYNTH_IMAGE_VERSION"):
        assert labels["org.opencontainers.image.version"] == os.environ["RELSYNTH_IMAGE_VERSION"]
    # exec form: the image has no bash (deploy/docker/harden.sh), so the probe runs Python directly
    assert cfg["User"] == "10001:0" and cfg["Healthcheck"]["Test"][:2] == ["CMD", "python"]
    assert "8080/tcp" in cfg["ExposedPorts"]
