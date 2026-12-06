# SPDX-License-Identifier: Apache-2.0
"""Operational promises of docs/service: unsafe settings refuse to start, request ids,
what logs and metrics may carry, the release rules, and which modules may open a
network connection."""
from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import relsynth.service as service_pkg
from relsynth.service import release
from relsynth.service.app import create_app
from relsynth.service.telemetry import JsonFormatter, stack_without_messages
from relsynth.service.artifacts import Artifacts
from relsynth.service.crypto import KeyWrapper
from relsynth.service.worker import Worker

from .conftest import SECRET_MARK, dev

ENG = dev("erin", "acme:engineer")
DPO = dev("pat", "acme:privacy_officer")
OWN = dev("olga", "acme:data_owner")
ADM = dev("tom", "acme:tenant_admin")
T = "/api/v1/t/acme"


class _Capture(logging.Handler):
    """The service logger does not propagate; collect what its handler would write."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.setFormatter(JsonFormatter())
        self.records: list[logging.LogRecord] = []
        self.lines: list[str] = []

    def emit(self, record):
        self.records.append(record)
        self.lines.append(self.format(record))


@pytest.fixture
def cap():
    h = _Capture()
    lg = logging.getLogger("relsynth.service")
    yield h
    lg.removeHandler(h)


def _listen(h: _Capture) -> None:
    """After create_app, which resets the logger's handlers."""
    lg = logging.getLogger("relsynth.service")
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)


def _ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


@pytest.mark.parametrize("change, words", [
    ({"auth_mode": "dev", "allow_dev_auth": False}, "ALLOW_DEV_AUTH"),
    ({"auth_mode": "oidc", "oidc_issuer": ""}, "OIDC_ISSUER"),
    ({"kms": "rot13"}, "unknown kms"),
    ({"lease_s": 10, "heartbeat_s": 10}, "lease_s"),
])
def test_unsafe_settings_refuse_to_start(settings, store, change, words):
    for k, v in change.items():
        setattr(settings, k, v)
    with pytest.raises(SystemExit, match=words):
        create_app(settings, store)


def test_request_id_is_kept_when_safe_and_replaced_otherwise(settings, store):
    c = TestClient(create_app(settings, store))
    assert c.get("/healthz", headers={"X-Request-Id": "abc-123.x_y"}).headers["X-Request-Id"] == "abc-123.x_y"
    for bad in ("a b", "x" * 65, "id\r\nforged", "<script>"):
        rid = c.get("/healthz", headers={"X-Request-Id": bad}).headers["X-Request-Id"]
        assert rid != bad and len(rid) == 32 and rid.isalnum()


def test_unhandled_error_returns_only_the_request_id(settings, store, cap):
    app = create_app(settings, store)
    _listen(cap)

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret detail " + SECRET_MARK)

    r = TestClient(app, raise_server_exceptions=False).get("/boom", headers={"X-Request-Id": "req-1"})
    assert r.status_code == 500 and r.json() == {"detail": "internal error", "request_id": "req-1"}
    assert SECRET_MARK not in r.text
    traced = [line for rec, line in zip(cap.records, cap.lines) if rec.exc_info and "req-1" in line]
    assert traced and all("RuntimeError: <message withheld>" in line and "in boom" in line for line in traced)
    assert not any(SECRET_MARK in line for line in cap.lines)        # the stack is logged, the message is not



@pytest.mark.skipif(sys.version_info < (3, 11), reason="exception groups need Python 3.11")
def test_logged_exception_groups_keep_member_frames_and_types_without_messages():
    def leaf():
        raise ValueError("member detail " + SECRET_MARK)

    def group():
        try:
            leaf()
        except ValueError as e:
            raise ExceptionGroup("group detail " + SECRET_MARK, [e, KeyError(SECRET_MARK)]) from None  # noqa: F821

    try:
        group()
    except Exception:
        text = stack_without_messages(sys.exc_info())
    assert SECRET_MARK not in text
    for part in ("ExceptionGroup: <message withheld>", "ValueError: <message withheld>",
                 "KeyError: <message withheld>", "in leaf", "in group"):
        assert part in text


@pytest.fixture
def ran(settings, store, shop, cap):
    """A synthesis run through the API with a service-account token, the logs captured."""
    c = TestClient(create_app(settings, store))
    _listen(cap)
    w = Worker(settings, store, Artifacts(settings.data_dir, store, KeyWrapper("local", settings.master_key_ref)),
               name="test-worker")
    sa = _ok(c.post(f"{T}/service-accounts", json={"name": "ci", "roles": ["engineer"]}, headers=ADM), 201)
    tok = {"Authorization": f"Bearer {sa['token']}"}
    prj = _ok(c.post(f"{T}/projects", json={"name": "shop"}, headers=tok), 201)
    con = _ok(c.post(f"{T}/projects/{prj['id']}/connections", headers=tok,
                     json={"name": "shop db", "source": {"kind": "sqlite", "path": str(shop)}}), 201)
    _ok(c.post(f"{T}/connections/{con['id']}/introspect", json={"name": "shop"}, headers=tok), 202)
    w.serve(once=True)
    spec = _ok(c.get(f"{T}/projects/{prj['id']}/specs", headers=tok))[0]
    body = _ok(c.get(f"{T}/specs/{spec['id']}", headers=tok))["body"]
    run = _ok(c.post(f"{T}/runs", json={"spec_id": spec["id"], "seed": 3}, headers=tok), 202)
    w.serve(once=True)
    _ok(c.post(f"{T}/runs/{run['id']}/approvals", json={"decision": "approve", "reason": "ok"}, headers=DPO), 201)
    assert c.get(f"{T}/runs/{run['id']}/download", headers=ENG).status_code == 200
    return c, sa["token"], body, cap


def test_logs_and_metrics_carry_no_tokens_values_or_ids(ran):
    c, token, body, cap = ran
    _ok(c.get(f"{T}/runs", headers={"Authorization": f"Bearer {token}"}))
    c.get(f"{T}/runs", headers={"Authorization": "Bearer rss_x_" + "0" * 64})          # a refused token
    text = "\n".join(cap.lines)
    assert len(cap.lines) > 10 and "authentication failed" in text
    # rss_sa_<hex>_<secret>; the secret (token_urlsafe) may itself hold "_", so split from the left
    fake = "Xy_z" * 8                                                                   # a secret holding "_"
    assert f"rss_sa_0a1b_{fake}".split("_", 3)[3] == fake
    secret = token.split("_", 3)[3]
    assert len(secret) >= 32
    assert token not in text and secret not in text and "0" * 64 not in text
    tail = secret.rsplit("_", 1)[-1]
    assert len(tail) < 8 or tail not in text                                           # its last segment too
    assert SECRET_MARK not in text
    assert "tables:" not in text and body[:80] not in text                              # no spec body
    metrics = c.get("/metrics").text
    assert "relsynth_http_requests_total" in metrics
    for ident in ("acme", "erin", "pat", "tom", "service:"):
        assert ident not in metrics, ident


def _approval(who, decision, t, reason=""):
    return {"approver": who, "decision": decision, "created_at": t, "reason": reason}


def test_a_rejection_or_revocation_voids_every_earlier_approval(settings):
    settings.approval_internal, settings.approval_quorum = True, 2
    run = {"state": "succeeded", "kind": "run", "context": "internal", "created_by": "user:erin"}
    two = [_approval("user:pat", "approve", 1), _approval("user:olga", "approve", 2)]
    assert release.decide(run, two, settings).allow
    for d in ("reject", "revoke"):
        voided = [*two, _approval("user:pat", d, 3, "wrong spec")]
        assert not release.decide(run, voided, settings).allow
        assert release.release_state(run, voided, settings) == "rejected"
        again = [*voided, _approval("user:pat", "approve", 4), _approval("user:olga", "approve", 5)]
        assert release.decide(run, again, settings).allow                              # approvals after it count
    own = [_approval("user:erin", "approve", 1), _approval("user:pat", "approve", 2)]
    assert not release.decide(run, own, settings).allow                                # the creator's does not


# Modules that may open a connection, and to what: every target is a URL the operator configures.
NETWORK_MODULES = {
    "auth.py",          # the OIDC issuer's discovery document and JWKS (or OIDC_JWKS_FILE: no connection)
    "secrets.py",       # the Vault address of a vault: secret reference
    "telemetry.py",     # the OTLP endpoint, only with otel=true
}
NETWORK_NAMES = {"urlopen", "PyJWKClient", "OTLPSpanExporter", "socket", "create_connection",
                 "requests", "httpx", "aiohttp", "urllib3", "http.client"}


def test_only_operator_configured_endpoints_are_contacted():
    """Nothing in the service calls home: the only modules that name a network client
    are those whose endpoints the operator sets, and tracing is off by default."""
    root = Path(service_pkg.__file__).parent
    users = set()
    for f in root.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                names = [n.module or "", *(a.name for a in n.names)]
            elif isinstance(n, ast.Attribute):
                names = [n.attr]
            if any(x in NETWORK_NAMES or x.split(".")[0] in NETWORK_NAMES for x in names):
                users.add(f.relative_to(root).as_posix())
    users.discard("worker.py") if _only_hostname(root / "worker.py") else None
    assert users <= NETWORK_MODULES, users - NETWORK_MODULES
    from relsynth.service.config import Settings
    assert Settings().otel is False


def _only_hostname(path: Path) -> bool:
    """worker.py imports socket for gethostname() (its worker name) and nothing else."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    uses = {n.attr for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "socket"}
    return uses <= {"gethostname"}


def test_helm_chart_never_enables_dev_sign_in():
    chart = Path(__file__).resolve().parents[3] / "deploy" / "helm"
    files = [f for f in chart.rglob("*") if f.is_file()]
    assert files
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace").upper()
        assert "ALLOW_DEV_AUTH" not in text and "AUTH_MODE: DEV" not in text.replace('"', ""), f
