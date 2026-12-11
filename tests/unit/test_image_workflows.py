# SPDX-License-Identifier: Apache-2.0
"""The image workflows keep their security steps: the vulnerability gate on pull requests, weekly and
in the release; multi-arch release images from the PyPI wheel with SBOM and provenance; cosign signing
and verification; and no PyPI upload before the images pass."""
from pathlib import Path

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
    assert "cosign verify" in sign["run"] and "--certificate-identity" in sign["run"]
    assert "build-images.yml" in sign["env"]["SIGNER"]
    assert doc["jobs"]["image"]["permissions"]["id-token"] == "write"


def test_pypi_upload_waits_for_the_images():
    doc, _ = _load("pypi_upload.yml")
    assert doc["jobs"]["images"]["uses"].endswith("/.github/workflows/build-images.yml")
    assert "images" in doc["jobs"]["publish"]["needs"]
    assert doc["jobs"]["images"]["with"]["registry"] == "${{ github.event_name == 'release' && 'ghcr' || 'local' }}"
