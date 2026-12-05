# SPDX-License-Identifier: Apache-2.0
"""The release tools: one version everywhere, a changelog section per release,
and a proofs document whose sections are all included and whose fixed
proposition numbers are unique (tools/release.py, tools/check_proofs.py)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_repository_names_one_version():
    release = _load("release")
    assert release.check(require_changelog=False) == []


def test_released_versions_have_a_changelog_section():
    release = _load("release")
    assert release.changelog_section("1.0.1")
    assert release.changelog_section("not-a-version") is None


def test_check_names_a_stale_pin(tmp_path, monkeypatch):
    release = _load("release")
    (tmp_path / "README.md").write_text('pip install "relsynth[postgres]==0.0.1"\n', encoding="utf-8")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "PINS", {"README.md": release.PINS["README.md"]})
    monkeypatch.setattr(release, "OPENAPI", tmp_path / "none.json")
    monkeypatch.setattr(release, "CHANGELOG", tmp_path / "CHANGELOG.md")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n", encoding="utf-8")
    problems = release.check(require_changelog=True)
    assert any("names 0.0.1" in p for p in problems)
    assert any("no section for" in p for p in problems)


def test_bump_rewrites_pins_and_dates_the_changelog(tmp_path, monkeypatch):
    release = _load("release")
    (tmp_path / "README.md").write_text('pip install "relsynth==1.0.0"\ndocker build -t relsynth:1.0.0 .\n', encoding="utf-8")
    (tmp_path / "_version.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## Unreleased\n\n### Added\n\n- x\n", encoding="utf-8")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "VERSION_FILE", tmp_path / "_version.py")
    monkeypatch.setattr(release, "CHANGELOG", tmp_path / "CHANGELOG.md")
    monkeypatch.setattr(release, "PINS", {"README.md": release.PINS["README.md"]})
    monkeypatch.setattr(release, "OPENAPI", tmp_path / "none.json")
    release.bump("1.1.0", "2026-11-01")
    assert release.current_version() == "1.1.0"
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "relsynth==1.1.0" in readme and "relsynth:1.1.0" in readme
    log = (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## Unreleased\n\n## 1.1.0 (2026-11-01)" in log
    assert release.changelog_section("1.1.0").startswith("### Added")
    assert release.check(require_changelog=True) == []


def test_proofs_structure_and_unique_numbers():
    proofs = _load("check_proofs")
    assert proofs.main() == 0


def test_airgap_bundle_holds_wheels_compose_docs_and_checksums(tmp_path, monkeypatch):
    """make_airgap_bundle.py lays out the offline install (pip, docker and helm stubbed:
    no network), and SHA256SUMS lists every other file with its digest."""
    import hashlib
    import shutil

    bundle = _load("make_airgap_bundle")
    v = bundle.version()
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "build" in cmd and "--wheel" in cmd:
            out = Path(cmd[cmd.index("--outdir") + 1])
            (out / f"relsynth-{v}-py3-none-any.whl").write_bytes(b"wheel")
        elif "download" in cmd:
            Path(cmd[cmd.index("--dest") + 1], "dep-1.0-py3-none-any.whl").write_bytes(b"dep")

    monkeypatch.setattr(bundle, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    out = tmp_path / "airgap"
    assert bundle.main(["--out", str(out)]) == 0
    downloads = [c for c in calls if "download" in c]
    assert downloads and all("--only-binary=:all:" in c for c in downloads)           # wheels, never sdists to build
    assert {p.name for p in (out / "wheels").iterdir()} == {f"relsynth-{v}-py3-none-any.whl", "dep-1.0-py3-none-any.whl"}
    assert (out / "deploy" / "compose" / "docker-compose.yml").is_file()
    assert (out / "deploy" / "helm" / "relsynth" / "Chart.yaml").is_file()               # helm stubbed: the chart is copied
    assert (out / "docs" / "deployment.md").is_file() and (out / "INSTALL.md").is_file()
    assert not list(out.rglob(".env")) and not list(out.rglob("secrets"))
    lines = (out / "SHA256SUMS").read_text().splitlines()
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    assert sorted(line.split("  ", 1)[1] for line in lines) == files
    for line in lines:
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_release_build_cannot_sign_and_signing_runs_no_package_code():
    """build-release.yml: the job that runs the build backend and installs dependencies
    has no id-token permission, so build hooks cannot sign or attest; the job that signs
    never builds or installs the package; both install their tools hash-locked."""
    import yaml

    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "build-release.yml").read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "read"}
    build, sign = wf["jobs"]["build"], wf["jobs"]["sign"]
    assert "id-token" not in build["permissions"] and "attestations" not in build["permissions"]
    assert sign["needs"] == "build" and sign["permissions"]["id-token"] == "write"
    for job in (build, sign):                       # a foreign repository's call runs nothing
        assert job["if"] == "github.repository == 'nick-developer/relsynth'"
    runs = {name: " ".join(st.get("run", "") for st in job["steps"]) for name, job in (("build", build), ("sign", sign))}
    assert "python -m build" in runs["build"] and "sigstore sign" not in runs["build"]
    assert "python -m build" not in runs["sign"] and "pip install" in runs["sign"]
    assert not any("attest" in st.get("uses", "") for st in build["steps"])
    for job in (build, sign):
        installs = [st["run"] for st in job["steps"] if st.get("run", "").startswith("pip install")]
        assert installs and all("--require-hashes -r .github/requirements/release-" in r for r in installs)
    sign_runs = [st.get("run", "") for st in sign["steps"]]
    assert not any(".whl" in r and "pip install" in r for r in sign_runs)                # the wheel is never installed there
