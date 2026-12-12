# SPDX-License-Identifier: Apache-2.0
"""Measure the two Docker images (2.4.0 Alpha, workstream C, step 1: measure first).

    python -m bench.profile_images [--out images.json] [--scan]

Builds the CLI image (Dockerfile) and the service image (deploy/docker/Dockerfile.service) with the local
Docker daemon and records, for each: build seconds, image size, its largest layers and its largest Python
packages; start time of `--version` (median of 5 runs); whether it starts with a read-only root
filesystem and no-new-privileges; for the service image, seconds from `docker run` to a 200 on /healthz
and its memory once idle. With --scan, Trivy's count of HIGH and CRITICAL vulnerabilities, all and those
with a fixed version. A measurement only: nothing here passes or fails.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from relsynth._http import urlopen  # http(s) only, unlike urllib.request.urlopen (file://)

ROOT = Path(__file__).resolve().parents[1]
HEALTHZ = "http://127.0.0.1:18080/healthz"     # the started service image, on the loopback only
TRIVY = "aquasec/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36"
IMAGES = {"cli": ("Dockerfile", "relsynth-profile:cli"),
          "service": ("deploy/docker/Dockerfile.service", "relsynth-profile:service")}


def sh(*cmd: str, check: bool = True, timeout: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=check, timeout=timeout)  # noqa: S603


def build(dockerfile: str, tag: str) -> dict:
    t0 = time.monotonic()
    r = sh("docker", "build", "-f", str(ROOT / dockerfile), "-t", tag, str(ROOT), check=False)
    rec = {"dockerfile": dockerfile, "build_s": round(time.monotonic() - t0, 1), "ok": r.returncode == 0}
    if r.returncode:
        rec["error"] = r.stderr[-1500:]
        return rec
    rec["size_mib"] = round(int(sh("docker", "image", "inspect", "-f", "{{.Size}}", tag).stdout) / (1 << 20), 1)
    # unpacked size on disk, and what a pull downloads (compressed layers), as `docker save | gzip` measures it
    r = sh("sh", "-c", f"docker run --rm --entrypoint du {tag} -sxm / 2>/dev/null | cut -f1", check=False)
    rec["unpacked_mib"] = int(r.stdout.strip()) if r.stdout.strip().isdigit() else None
    r = sh("sh", "-c", f"docker save {tag} | gzip -1 | wc -c", check=False)
    rec["compressed_mib"] = round(int(r.stdout.strip()) / (1 << 20), 1) if r.stdout.strip().isdigit() else None
    layers = []
    for line in sh("docker", "history", "--no-trunc", "--format", "{{json .}}", tag).stdout.splitlines():
        d = json.loads(line)
        layers.append({"size": d.get("Size"), "created_by": (d.get("CreatedBy") or "")[:160]})
    rec["layers"] = [x for x in layers if x["size"] not in ("0B", "0")][:12]
    py = ("python -c \"import site,os,json;p=site.getsitepackages()[0];"
          "s=lambda d:sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(d) for f in fs);"
          "print(json.dumps(sorted(((s(os.path.join(p,x)),x) for x in os.listdir(p)),reverse=True)[:20]))\"")
    r = sh("docker", "run", "--rm", "--entrypoint", "sh", tag, "-c", py, check=False)
    if r.returncode == 0:
        rec["largest_packages_mib"] = {n: round(b / (1 << 20), 1) for b, n in json.loads(r.stdout)}
    else:
        rec["largest_packages_error"] = r.stderr[-500:]
    return rec


def start_times(tag: str, runs: int = 5) -> dict:
    times = []
    for _ in range(runs):
        t0 = time.monotonic()
        sh("docker", "run", "--rm", tag, "--version")
        times.append(time.monotonic() - t0)
    return {"version_wall_s": {"median": round(statistics.median(times), 2), "min": round(min(times), 2),
                               "max": round(max(times), 2), "runs": runs}}


def hardened_start(tag: str, args: list[str]) -> dict:
    r = sh("docker", "run", "--rm", "--read-only", "--tmpfs", "/tmp",  # noqa: S108 (a tmpfs inside the container)
           "--security-opt", "no-new-privileges",
           "--cap-drop", "ALL", tag, *args, check=False)
    user = sh("docker", "image", "inspect", "-f", "{{.Config.User}}", tag).stdout.strip()
    return {"read_only_no_new_privileges_starts": r.returncode == 0, "user": user,
            **({"error": r.stderr[-500:]} if r.returncode else {})}


def service_start(tag: str) -> dict:
    name = "relsynth-profile-svc"
    sh("docker", "rm", "-f", name, check=False)
    t0 = time.monotonic()
    # dev auth only to measure start (the image's default, OIDC, refuses to start without an issuer)
    sh("docker", "run", "-d", "--name", name, "-p", "127.0.0.1:18080:8080", "-e", "RELSYNTH_SVC_AUTH_MODE=dev",
       "-e", "RELSYNTH_SVC_ALLOW_DEV_AUTH=true", tag)
    ready = None
    while time.monotonic() - t0 < 120:
        try:
            with urlopen(HEALTHZ, timeout=2) as resp:
                if resp.status == 200:
                    ready = time.monotonic() - t0
                    break
        except OSError:
            time.sleep(0.25)
    time.sleep(5)
    mem = sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name, check=False).stdout.strip()
    logs = sh("docker", "logs", "--tail", "20", name, check=False)
    sh("docker", "rm", "-f", name, check=False)
    rec = {"healthz_ready_s": round(ready, 2) if ready else None, "idle_memory": mem}
    if ready is None:
        rec["logs"] = (logs.stdout + logs.stderr)[-1500:]
    return rec


def scan(tag: str) -> dict:
    r = sh("docker", "run", "--rm", "-v", "/var/run/docker.sock:/var/run/docker.sock", TRIVY, "image",
           "--quiet", "--format", "json", "--severity", "HIGH,CRITICAL", tag, check=False, timeout=1800)
    if r.returncode:
        return {"error": r.stderr[-800:]}
    vulns = [v for res in json.loads(r.stdout).get("Results") or [] for v in res.get("Vulnerabilities") or []]
    fixable = [v for v in vulns if v.get("FixedVersion")]
    return {"high_critical": len(vulns), "high_critical_fixable": len(fixable),
            "fixable": sorted({f"{v['PkgName']} {v['InstalledVersion']} -> {v['FixedVersion']} ({v['VulnerabilityID']},"
                               f" {v['Severity']}{', ' + v['PkgPath'] if v.get('PkgPath') else ''})"
                               for v in fixable})[:50]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.profile_images", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="images.json")
    ap.add_argument("--scan", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    doc: dict = {}
    for kind, (dockerfile, tag) in IMAGES.items():
        rec = build(dockerfile, tag)
        if rec["ok"]:
            if kind == "cli":
                rec.update(start_times(tag))
                rec.update(hardened_start(tag, ["--version"]))
            else:
                rec.update(service_start(tag))
                rec.update(hardened_start(tag, ["--help"]))
            if a.scan:
                rec["trivy"] = scan(tag)
        doc[kind] = rec
        Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
