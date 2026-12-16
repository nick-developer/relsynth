# SPDX-License-Identifier: Apache-2.0
"""The image workflows keep their security steps: the vulnerability gate on pull requests, weekly and
in the release; multi-arch release images from the PyPI wheel with SBOM and provenance; cosign signing
and verification; and no PyPI upload before the images pass."""
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WF = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _load(name):
    doc = yaml.safe_load((WF / name).read_text())
    return doc, doc.get("on", doc.get(True))     # PyYAML reads the key `on` as True


def _steps(doc, job):
    return doc["jobs"][job]["steps"]


def _gate(run: str) -> bool:
    return all(f in run for f in ("--severity HIGH,CRITICAL", "--ignore-unfixed", "--exit-code 1"))


def test_docker_workflow_gates_on_fixable_high_and_critical():
    doc, on = _load("docker.yml")
    assert {"pull_request", "schedule"} <= set(on)
    runs = [s.get("run", "") for s in _steps(doc, "images")]
    assert sum(_gate(r) for r in runs) == 1
    assert any("pytest tests/container" in r for r in runs)


def test_release_images_are_scanned_multi_arch_attested_signed_and_verified():
    doc, on = _load("build-images.yml")
    assert "workflow_call" in on
    steps = _steps(doc, "image")
    gate = next(i for i, s in enumerate(steps) if _gate(s.get("run", "")))
    push = next(i for i, s in enumerate(steps) if "push=true" in str(s.get("with", {}).get("outputs", "")))
    assert gate < push                                            # nothing is pushed before the scan
    w = steps[push]["with"]
    assert w["platforms"] == "linux/amd64,linux/arm64" and w["sbom"] is True and w["provenance"] == "mode=max"
    assert "release-wheel=dist" in w["build-contexts"] and "WHEEL=release-wheel" in w["build-args"]
    # every published platform is built from the same inputs and scanned before the push
    scanned = {steps[i]["with"]["platforms"] for i in range(gate) if steps[i].get("with", {}).get("load") is True}
    assert scanned == set(w["platforms"].split(","))
    for i in range(gate):
        if steps[i].get("with", {}).get("load") is True:
            assert steps[i]["with"]["build-args"] == w["build-args"] and steps[i]["with"]["file"] == w["file"]
    loop = steps[gate]["run"]
    assert all(f"scan:$NAME-{a}" in loop or "scan:$NAME-$arch" in loop for a in ("amd64", "arm64"))
    assert "for arch in amd64 arm64" in loop
    # pushed by digest, without tags; the tags move to the digest only after it is signed and verified
    assert "push-by-digest=true" in w["outputs"] and "tags" not in w
    sign_i = next(i for i, s in enumerate(steps) if "cosign sign" in s.get("run", ""))
    tag_i = next(i for i, s in enumerate(steps) if "imagetools create" in s.get("run", ""))
    assert push < sign_i < tag_i and "$IMAGE@$DIGEST" in steps[tag_i]["run"]
    sign = next(s for s in steps if "cosign sign" in s.get("run", ""))
    # cosign's tag scheme and a retried verify: GHCR listed a just-pushed referrer bundle late in the 2.4.1
    # release ("no valid bundles exist in registry")
    assert "--new-bundle-format=false" in sign["run"] and "--use-signing-config=false" in sign["run"]
    assert "source .github/scripts/cosign_verify.sh" in sign["run"] and 'verify_signed "$REF"' in sign["run"]
    assert sign["run"].index("cosign sign") < sign["run"].index('verify_signed "$REF"')
    assert "build-images.yml" in sign["env"]["SIGNER"]
    assert doc["jobs"]["image"]["permissions"]["id-token"] == "write"


def test_pypi_upload_waits_for_the_images():
    doc, _ = _load("pypi_upload.yml")
    assert doc["jobs"]["images"]["uses"].endswith("/.github/workflows/build-images.yml")
    assert "images" in doc["jobs"]["publish"]["needs"]
    assert doc["jobs"]["images"]["with"]["registry"] == "${{ github.event_name == 'release' && 'ghcr' || 'local' }}"


def test_dockerhub_copies_the_verified_ghcr_digest_after_pypi():
    """Docker Hub gets the GHCR release digest only after PyPI: source signature verified, copied by digest
    (no build), signed and verified again, smoke-tested locked down, and the moving tag set last."""
    doc, _ = _load("pypi_upload.yml")
    job = doc["jobs"]["dockerhub"]
    assert set(job["needs"]) == {"images", "publish"}
    assert job["uses"].endswith(".github/workflows/dockerhub.yml")
    assert "inherit" not in str(job.get("secrets"))                 # only the two Docker Hub secrets
    hub, on = _load("dockerhub.yml")
    assert {"workflow_call", "workflow_dispatch"} <= set(on)
    assert hub["jobs"]["image"]["environment"] == "dockerhub"
    steps = _steps(hub, "image")
    text = [str(s.get("run", "")) for s in steps]
    assert not any(s.get("uses", "").startswith("docker/build-push-action") for s in steps)
    order = {
        "verify_source": next(i for i, r in enumerate(text) if "build-images.yml" in str(steps[i].get("env", {}))
                              and "cosign verify" in r),
        "copy": next(i for i, r in enumerate(text) if 'imagetools create -t "$TARGET:$TAG"' in r),
        "sign": next(i for i, r in enumerate(text) if "cosign sign" in r),
        "smoke": next(i for i, r in enumerate(text) if "--network none" in r and "--cap-drop ALL" in r),
    }
    assert order["verify_source"] < order["copy"] < order["sign"] < order["smoke"]
    assert not any("latest" in r or ":service" in r for r in text)  # no moving tag inside a matrix leg
    tags = hub["jobs"]["tags"]
    assert tags["needs"] == "image"                                 # after both legs passed
    move = "\n".join(str(s.get("run", "")) for s in tags["steps"])
    assert move.index("sort -V") < move.index("verify_signed \"$image")   # never back to an older release
    assert move.index("verify_signed \"$image") < move.index('imagetools create -t "$image:$alias"')   # both, first
    assert "trap 'restore' ERR" in move                             # a half-done promotion is undone
    assert tags["concurrency"]["group"] == hub["jobs"]["description"]["concurrency"]["group"]
    assert hub["jobs"]["description"]["needs"] == "tags"
    assert "promoted == 'true'" in hub["jobs"]["description"]["if"]
    assert '[ "$got" = "$DIGEST" ]' in text[order["copy"]]          # the Docker Hub digest is the GHCR digest
    assert "dockerhub.yml" in str(steps[order["sign"]]["env"]["SIGNER"])
    desc = "\n".join(str(s.get("run", "")) for s in _steps(hub, "description"))
    assert "DOCKERHUB_TOKEN" not in desc.split("jq -n", 1)[0]       # the token is read from the environment
    assert "--proto '=https'" in desc


def test_dockerhub_texts_fit_the_limits():
    import subprocess
    import sys
    script = WF.parent / "scripts" / "dockerhub_texts.py"
    done = subprocess.run([sys.executable, str(script), "check"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_dockerhub_signature_is_a_tag_and_verify_retries():
    """Docker Hub did not list a just-pushed cosign bundle as a referrer (2.4.0 release: "no signatures
    found"), so the copies are signed with cosign's tag scheme, and every verify on Docker Hub retries."""
    hub, _ = _load("dockerhub.yml")
    sign = next(s["run"] for s in _steps(hub, "image") if "cosign sign" in s.get("run", ""))
    assert "--new-bundle-format=false" in sign and "--use-signing-config=false" in sign
    assert "source .github/scripts/cosign_verify.sh" in sign and "verify_signed \"$REF\"" in sign
    helper = (WF.parent / "scripts" / "cosign_verify.sh").read_text()
    assert "for i in 1 2 3 4 5 6" in helper and '--certificate-identity "$SIGNER"' in helper
    assert "${COSIGN_FLAGS:-}" in helper
    # the provenance attestation is a referrer bundle: every verify reads the signature tag explicitly
    assert "cosign verify --new-bundle-format=false" in helper
    source = next(r for r in (str(s.get("run", "")) for s in _steps(hub, "image")) if "cosign verify" in r)
    assert "--new-bundle-format=false" in source
    for doc in ("docs/docker.md", "docs/security.md", "docs/dockerhub/overview.md"):
        text = (WF.parents[1] / doc).read_text()
        assert text.count("cosign verify --new-bundle-format=false") == text.count("cosign verify "), doc
    assert "--certificate-oidc-issuer https://token.actions.githubusercontent.com" in helper
    move = "\n".join(str(s.get("run", "")) for s in hub["jobs"]["tags"]["steps"])
    assert 'verify_signed "$image@$d"' in move and "source .github/scripts/cosign_verify.sh" in move


def test_both_images_end_hardened():
    """The last RUN of both images is deploy/docker/harden.sh (OS tools removed, native libraries
    checked), after which the health check needs no shell."""
    root = WF.parents[1]
    for path in (root / "Dockerfile", root / "deploy" / "docker" / "Dockerfile.service"):
        lines = [x for x in path.read_text().splitlines() if x.startswith("RUN ")]
        assert "harden.sh" in lines[-1], path
        assert "trixie" in path.read_text() and "bookworm" not in path.read_text()
    service = (root / "deploy" / "docker" / "Dockerfile.service").read_text()
    assert 'HEALTHCHECK --interval=30s --timeout=3s CMD ["python"' in service
    harden = (root / "deploy" / "docker" / "harden.sh").read_text()
    assert "native_check.py" in harden and "--force-remove-essential" in harden
    ignore = (root / ".dockerignore").read_text()
    assert "!deploy/docker/harden.sh" in ignore and "!deploy/docker/native_check.py" in ignore


def _native_check():
    path = WF.parents[1] / "deploy" / "docker" / "native_check.py"
    spec = importlib.util.spec_from_file_location("native_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("cc") is None,
                    reason="needs Linux, its dynamic loader and a C compiler")
def test_native_check_fails_on_a_missing_dependency_and_skips_unloadable_elf(tmp_path):
    """harden.sh's library check: a shared object whose dependency is gone fails it with the loader's
    message (the loader exits 127 with empty stdout); a relocatable object and a static program are
    skipped, not failed."""
    nc = _native_check()
    lib = tmp_path / "lib"
    lib.mkdir()
    (tmp_path / "dep.c").write_text("int dep(void) { return 1; }\n")
    (tmp_path / "user.c").write_text("int dep(void);\nint user(void) { return dep(); }\n")
    (tmp_path / "main.c").write_text("int main(void) { return 0; }\n")
    cc = shutil.which("cc")

    def build(*args):
        subprocess.run([cc, *args], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603

    build("-shared", "-fPIC", "-o", "lib/libdep.so", "dep.c")
    build("-shared", "-fPIC", "-o", "lib/libuser.so", "user.c", "-Llib", "-ldep", "-Wl,-rpath,$ORIGIN")
    build("-c", "-o", "lib/main.o", "main.c")
    loader = nc.find_loader()

    checked, skipped, failures = nc.scan([str(lib)], loader)
    assert (checked, failures) == (2, []) and skipped == 1    # libdep, libuser; main.o skipped

    (lib / "libdep.so").unlink()
    checked, skipped, failures = nc.scan([str(lib)], loader)
    assert checked == 1 and len(failures) == 1
    assert "libuser.so: exit 127" in failures[0] and "libdep.so" in failures[0]
    assert nc.main([str(lib)]) == 1

    # an optional module (numba's TBB threading layer) that cannot load is a note, not a failure
    ufunc = tmp_path / "numba" / "np" / "ufunc"
    ufunc.mkdir(parents=True)
    (lib / "libuser.so").rename(ufunc / "tbbpool.cpython-x86_64-linux-gnu.so")
    notes = []
    assert nc.scan([str(tmp_path / "numba")], loader, notes=notes) == (1, 0, [])
    assert len(notes) == 1 and "tbbpool" in notes[0]
    (ufunc / "tbbpool.cpython-x86_64-linux-gnu.so").rename(lib / "libuser.so")

    try:
        build("-static", "-o", "lib/static", "main.c")
    except subprocess.CalledProcessError:
        return                                                   # no static libc on this machine
    (lib / "libuser.so").unlink()
    assert nc.scan([str(lib)], loader) == (0, 2, [])
