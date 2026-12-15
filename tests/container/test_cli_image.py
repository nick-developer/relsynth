# SPDX-License-Identifier: Apache-2.0
"""The CLI image (Dockerfile): hardening, labels, and every command run inside it against SQLite,
CSV, Parquet and PostgreSQL sources.

The end-to-end CLI suite (tests/e2e/test_cli.py) is run again here with its `main` replaced by a
`docker run` of the image under the host's uid and group 0 (an arbitrary uid, as on OpenShift), so
each command, its JSON output and its exit code are checked in the image exactly as on the host.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from relsynth import __version__
from relsynth.cli import build_parser

from .conftest import HOST, docker, echo, run_in_image

ROOT = Path(__file__).resolve().parents[2]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E2E = _load(ROOT / "tests" / "e2e" / "test_cli.py", "e2e_test_cli_for_image")
# the e2e module's own fixtures, so its tests find them here
spec_file = E2E.spec_file
ir_spec_file = E2E.ir_spec_file

# tests that cannot run against a separate process: they patch the host interpreter
HOST_ONLY = {
    "test_console_script_runs_as_a_process": "runs the host interpreter",
    "test_doctor_reports_and_applies_patches": "monkeypatches relsynth.doctor in the host process",
    "test_doctor_and_tune_write_ir_when_given_ir": "monkeypatches relsynth.doctor in the host process",
}
E2E_TESTS = sorted(n for n, f in vars(E2E).items() if n.startswith("test_") and callable(f) and n not in HOST_ONLY)


@pytest.fixture
def image_main(cli_image, monkeypatch, tmp_path_factory):
    """E2E.main replaced by the image: the test folders mounted at their own path, RS_* variables passed."""
    base = str(tmp_path_factory.getbasetemp())

    def main(argv):
        env = {k: v for k, v in os.environ.items() if k.startswith("RS_")}
        env["HOME"] = "/tmp"  # noqa: S108 - the container's tmpfs
        r = run_in_image(cli_image, argv, mounts=(base, str(ROOT)), user=f"{os.getuid()}:0", env=env, workdir=base)
        if r.returncode:  # the e2e test reads the output through capsys: keep a copy in the job log
            sys.__stderr__.write(f"\n[image exit {r.returncode}] relsynth {' '.join(map(str, argv))}\n{r.stderr[-1500:]}\n")
        return echo(r)
    monkeypatch.setattr(E2E, "main", main)
    return main


@pytest.mark.parametrize("name", E2E_TESTS)
def test_e2e_cli_suite_in_the_image(name, request, image_main):
    fn = getattr(E2E, name)
    fn(**{a: request.getfixturevalue(a) for a in inspect.signature(fn).parameters})


def _command_paths(parser: argparse.ArgumentParser, prefix=()):
    """Every command and subcommand of the CLI, as argument tuples."""
    for action in parser._actions:  # noqa: SLF001 - argparse has no public API for its subparsers
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            for name, sub in action.choices.items():
                yield (*prefix, name)
                yield from _command_paths(sub, (*prefix, name))


COMMANDS = sorted(set(_command_paths(build_parser())))


def test_every_command_and_subcommand_starts_in_the_image(cli_image):
    """`--help` of every command imports its module: a module or driver missing from the image fails here."""
    failed = {}
    for path in COMMANDS:
        r = run_in_image(cli_image, [*path, "--help"])
        if r.returncode != 0 or "usage:" not in r.stdout:
            failed[" ".join(path)] = (r.returncode, r.stderr[-300:])
    assert not failed, failed
    assert len(COMMANDS) > 25


def _rs(cli_image, tmp_path, *args):
    """A command in the image with tmp_path mounted (and the repository, read-only paths in it)."""
    r = run_in_image(cli_image, [str(a) for a in args], mounts=(str(tmp_path), str(ROOT)),
                     user=f"{os.getuid()}:0", env={"HOME": "/tmp"}, workdir=str(tmp_path))  # noqa: S108
    return r.returncode, r.stdout, r.stderr


def _json(out: str) -> dict:
    return json.loads(out[out.index("{"):])


def test_commands_without_a_database(cli_image, tmp_path):
    code, out, err = _rs(cli_image, tmp_path, "generators", "list", "--json")
    assert code == 0, err
    assert {"copula", "independent"} <= {g["name"] for g in _json(out)["generators"]}
    code, out, err = _rs(cli_image, tmp_path, "compute", "--json")
    assert code == 0, err
    code, out, err = _rs(cli_image, tmp_path, "version", "--json")
    assert code == 0 and _json(out)["version"] == __version__, err
    code, out, err = _rs(cli_image, tmp_path, "settings", "template", "--out", tmp_path / "settings.yaml")
    assert code == 0 and (tmp_path / "settings.yaml").exists(), err
    code, out, err = _rs(cli_image, tmp_path, "settings", "validate", tmp_path / "settings.yaml")
    assert code == 0, err


def test_validate_privacy_and_ir_on_csv_and_parquet(cli_image, tmp_path, star_csv, star_parquet):
    for star in (star_csv, star_parquet):
        spec, _ = star
        s = dict(spec, target={"kind": "csv", "path": str(tmp_path / "out")})
        sp = tmp_path / "spec.yaml"
        sp.write_text(yaml.safe_dump(s, sort_keys=False))
        mounts_ok = Path(spec["source"]["path"]).resolve()
        r = run_in_image(cli_image, ["validate", str(sp), "--json"], mounts=(str(tmp_path), str(mounts_ok)),
                         user=f"{os.getuid()}:0")
        assert r.returncode == 0 and _json(r.stdout)["valid"], r.stderr
        r = run_in_image(cli_image, ["run", str(sp), "--no-privacy", "--bundle", "", "--json", "--workers", "2"],
                         mounts=(str(tmp_path), str(mounts_ok)), user=f"{os.getuid()}:0")
        assert r.returncode == 0, r.stderr[-800:]
        assert (tmp_path / "out" / "sales.csv").exists()
    cfg = tmp_path / "privacy.yaml"
    cfg.write_text(yaml.safe_dump({"unit": "customer", "sensitive": ["income"], "attacks": {
        "record_isolation": {"n_attacks": 50}, "linkage": {"n_attacks": 50}, "inference": {"n_attacks": 50}}}))
    r = run_in_image(cli_image, ["privacy", str(sp), "--config", str(cfg), "--no-shadow", "--out",
                                 str(tmp_path / "rep"), "--json"],
                     mounts=(str(tmp_path), str(Path(star_parquet[0]["source"]["path"]).resolve())),
                     user=f"{os.getuid()}:0")
    assert r.returncode == 0, r.stderr[-800:]
    assert (tmp_path / "rep" / "privacy_report.json").exists()
    r = run_in_image(cli_image, ["ir", "migrate", str(sp), "--out", str(tmp_path / "spec.ir.yaml")],
                     mounts=(str(tmp_path), str(Path(star_parquet[0]["source"]["path"]).resolve())),
                     user=f"{os.getuid()}:0")
    assert r.returncode == 0, r.stderr[-800:]
    r = run_in_image(cli_image, ["ir", "validate", str(tmp_path / "spec.ir.yaml")], mounts=(str(tmp_path),),
                     user=f"{os.getuid()}:0")
    assert r.returncode == 0, r.stderr[-800:]


def test_extend_writes_event_deltas(cli_image, tmp_path):
    ts = _load(ROOT / "tests" / "unit" / "test_timeseries.py", "ts_for_image")
    spec, tabs = ts.shop_spec(tmp_path)
    sp = tmp_path / "shop.yaml"
    sp.write_text(yaml.safe_dump(spec, sort_keys=False))
    end = max(tabs["Orders"]["OrderDate"])
    until = (end.replace(day=1) if hasattr(end, "replace") else end)
    code, out, err = _rs(cli_image, tmp_path, "extend", sp, "--until", str(until.replace(year=until.year + 1)),
                         "--step", "month", "--out", tmp_path / "deltas", "--json")
    assert code == 0, err[-800:]
    assert _json(out)["steps"] > 0 and any((tmp_path / "deltas").glob("delta-*/Orders.csv"))


@pytest.mark.postgres
def test_postgres_source_and_target(cli_image, tmp_path, star_sqlite):
    """introspect, ping, profile, plan with pushdown, run, clone-schema against a live PostgreSQL."""
    url = os.environ.get("RELSYNTH_TEST_PG_URL")
    if not url:
        pytest.skip("RELSYNTH_TEST_PG_URL not set: no live PostgreSQL")
    spec, db = star_sqlite
    schema = "rs_img_" + os.urandom(4).hex()
    mounts = (str(tmp_path), str(Path(db).parent))
    env = {"RS_PG": url, "HOME": "/tmp"}  # noqa: S108
    user = f"{os.getuid()}:0"

    def rs(*args):
        r = run_in_image(cli_image, [str(a) for a in args], mounts=mounts, user=user, env=env, workdir=str(tmp_path))
        return r.returncode, r.stdout, r.stderr
    import pandas as pd
    import sqlalchemy as sa
    eng = sa.create_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    try:                                # the schema is dropped whatever step fails, the clone included
        # the star scenario's tables created in PostgreSQL by the image (sqlite -> postgres)
        code, out, err = rs("clone-schema", "--source", f"sqlite:{db}", "--target-url-env", "RS_PG",
                            "--target-schema", schema, "--json")
        assert code == 0, err[-800:]
        pg_spec = dict(spec, source={"kind": "postgresql", "url": url, "schema": schema},
                       target={"kind": "csv", "path": str(tmp_path / "out")})
        # fill the cloned tables with the real rows (the source data a user would have)
        with sa.create_engine(f"sqlite:///{db}").connect() as src, eng.begin() as dst:
            for t in ("customer", "product", "sales"):
                pd.read_sql_table(t, src).to_sql(t, dst, schema=schema, if_exists="append", index=False)
        sp = tmp_path / "pg.yaml"
        sp.write_text(yaml.safe_dump(pg_spec, sort_keys=False))
        assert rs("ping", "--source-url-env", "RS_PG", "--json")[0] == 0
        code, out, err = rs("introspect", "--source-url-env", "RS_PG", "--source-schema", schema, "--out", tmp_path / "d.yaml",
                            "--json")
        assert code == 0 and _json(out)["tables"] == 3, err[-800:]
        code, out, err = rs("profile", "--source-url-env", "RS_PG", "--source-schema", schema, "--json")
        assert code == 0, err[-800:]
        code, out, err = rs("plan", sp, "--pushdown", "on", "--json")
        assert code == 0 and "sales" in _json(out)["pushdown"]["pushed"], err[-800:]
        code, out, err = rs("run", sp, "--no-privacy", "--bundle", "", "--json")
        assert code == 0 and (tmp_path / "out" / "sales.csv").exists(), err[-800:]
        assert url not in out and url not in err                     # the URL (with its password) is never printed
    finally:
        with eng.begin() as c:
            c.execute(sa.text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))


# ---------------------------------------------------------------- hardening
@pytest.fixture
def real_image(cli_image):
    if cli_image == HOST:
        pytest.skip("hardening is a property of the image")
    return cli_image


def test_runs_as_uid_10001_group_0_with_a_read_only_root(real_image):
    r = run_in_image(real_image, ["-c", "import os; print(os.getuid(), os.getgid()); open('/usr/x', 'w')"],
                     entrypoint="python")
    assert r.stdout.split()[:2] == ["10001", "0"]
    assert r.returncode != 0 and "Read-only file system" in r.stderr
    r = run_in_image(real_image, ["--version"])
    assert r.returncode == 0 and r.stdout.strip() == f"relsynth {__version__}"


def test_sql_server_odbc_driver_loads(real_image):
    """The Microsoft ODBC driver is registered and its shared library loads with every dependency (it
    links the Kerberos/GSSAPI library, which no package dependency keeps in the image)."""
    probe = ("import ctypes, glob, pyodbc; print(pyodbc.drivers()); "
             "[ctypes.CDLL(p) for p in glob.glob('/opt/microsoft/msodbcsql18/lib64/libmsodbcsql-18*.so*')]; "
             "print('loaded', len(glob.glob('/opt/microsoft/msodbcsql18/lib64/libmsodbcsql-18*.so*')))")
    r = run_in_image(real_image, ["-c", probe], entrypoint="python")
    assert r.returncode == 0, r.stderr
    assert "ODBC Driver 18 for SQL Server" in r.stdout and "loaded 1" in r.stdout


def test_no_new_privileges_and_no_capabilities(real_image):
    r = run_in_image(real_image, ["-c", "print(open('/proc/self/status').read())"], entrypoint="python")
    status = dict(line.split(":", 1) for line in r.stdout.splitlines() if ":" in line)
    assert status["NoNewPrivs"].strip() == "1"
    assert int(status["CapEff"].strip(), 16) == 0 and int(status["CapPrm"].strip(), 16) == 0


def test_labels_and_no_build_tools_or_caches(real_image):
    cfg = json.loads(docker("image", "inspect", real_image, check=True).stdout)[0]["Config"]
    labels = cfg["Labels"]
    for k in ("title", "source", "licenses", "version", "revision", "description"):
        assert labels.get(f"org.opencontainers.image.{k}"), k
    assert labels["org.opencontainers.image.licenses"] == "Apache-2.0"
    if os.environ.get("RELSYNTH_IMAGE_VERSION"):
        assert labels["org.opencontainers.image.version"] == os.environ["RELSYNTH_IMAGE_VERSION"]
    assert cfg["User"] == "10001:0" and cfg["Entrypoint"] == ["relsynth"]
    probe = ("import shutil, pathlib, glob; "
             "print([t for t in ('gcc', 'cc', 'g++', 'make', 'curl', 'gpg', 'wget') if shutil.which(t)]); "
             "print([p for p in ('/root/.cache', '/wheels', '/src', '/dist') if pathlib.Path(p).exists()]); "
             "print(glob.glob('/tmp/*.whl') + glob.glob('/usr/local/lib/python3*/site-packages/*.whl'))")
    r = run_in_image(real_image, ["-c", probe], entrypoint="python")
    assert r.stdout.split("\n")[:3] == ["[]", "[]", "[]"], r.stdout
