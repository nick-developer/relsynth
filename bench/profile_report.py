# SPDX-License-Identifier: Apache-2.0
"""Markdown summary of bench.profile and bench.profile_images records (the profile workflow's job summary).

    python -m bench.profile_report FILE.json ... > summary.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _part(name: str, r: dict, cores: int | None) -> list[str]:
    out = [f"| {name} | {r.get('wall_s')} | {r.get('cpu_s')} | {r.get('cores_busy')} of {cores} | "
           f"{r.get('peak_tree_rss_gib') or r.get('peak_rss_gib')} | {r.get('exit_code')} |"]
    return out


def dataset(doc: dict) -> list[str]:
    run, cores = doc["run"], doc["machine"]["cores_logical"]
    lines = [f"### {run['dataset']} (seed {run['seed']}, {run.get('rows_total') or '?'} synthetic rows, "
             f"prepare {run.get('prepare_s')} s)", "",
             "| part | wall s | CPU s | cores busy | peak GiB | exit |", "|---|---|---|---|---|---|"]
    for k in ("synthesis", "quality", "privacy"):
        if k in run:
            lines += _part(k, run[k], cores)
    for k in ("synthesis", "quality", "privacy"):
        r = run.get(k)
        if not r:
            continue
        st = sorted(r.get("stages") or [], key=lambda s: -s["wall_s"])[:12]
        if len(st) > 1:
            lines += ["", f"{k}: slowest stages", "", "| stage | wall s | CPU s | cores busy | peak GiB |",
                      "|---|---|---|---|---|"]
            lines += [f"| {s['stage']} | {s['wall_s']} | {s['cpu_s']} | {s['cores_busy']} | {s['peak_rss_gib']} |"
                      for s in st]
        prof = r.get("profiler") or {}
        if prof.get("own_top"):
            lines += ["", f"{k}: functions with the most own samples ({prof['samples']} samples)", ""]
            lines += [f"- {x['share']:.1%} {x['function']}" for x in prof["own_top"][:12]]
        if r.get("stderr_tail"):
            lines += ["", "```", *r["stderr_tail"], "```"]
    return lines + [""]


def cli(doc: dict) -> list[str]:
    c = doc["cli"]
    lines = ["### CLI start", "", f"`relsynth --help`: median {c['help_wall_s']['median']} s "
             f"(min {c['help_wall_s']['min']}, max {c['help_wall_s']['max']}, {c['help_wall_s']['runs']} runs); "
             f"`import relsynth.cli` {c['import_relsynth_cli_s']} s", "", "| module | depth | cumulative s |",
             "|---|---|---|"]
    lines += [f"| {m['module']} | {m['depth']} | {m['cumulative_s']} |" for m in c["slowest_imports"][:15]]
    return lines + [""]


def images(doc: dict) -> list[str]:
    lines = ["### Images", ""]
    for kind, r in doc.items():
        lines.append(f"- **{kind}** ({r.get('dockerfile')}): build {r.get('build_s')} s, size {r.get('size_mib')} MiB, "
                     f"user {r.get('user')!r}, read-only + no-new-privileges start: "
                     f"{r.get('read_only_no_new_privileges_starts')}")
        if "version_wall_s" in r:
            lines.append(f"  - `--version` start: median {r['version_wall_s']['median']} s")
        if "healthz_ready_s" in r:
            lines.append(f"  - /healthz ready after {r['healthz_ready_s']} s, idle memory {r.get('idle_memory')}")
        if r.get("trivy"):
            t = r["trivy"]
            lines.append(f"  - Trivy HIGH/CRITICAL: {t.get('high_critical')} ({t.get('high_critical_fixable')} fixable)"
                         + (f" error: {t['error'][:200]}" if t.get("error") else ""))
        if r.get("largest_packages_mib"):
            top = list(r["largest_packages_mib"].items())[:10]
            lines.append("  - largest packages (MiB): " + ", ".join(f"{n} {s}" for n, s in top))
        if r.get("error"):
            lines.append(f"  - build error: {r['error'][-300:]}")
    return lines + [""]


def main(argv: list[str] | None = None) -> int:
    out: list[str] = ["## Speed profile", ""]
    for f in argv if argv is not None else sys.argv[1:]:
        doc = json.loads(Path(f).read_text(encoding="utf-8"))
        if "run" in doc:
            out += dataset(doc)
        elif "service" in doc:
            out += images(doc)
        elif "cli" in doc:
            out += cli(doc)
    m = None
    for f in argv if argv is not None else sys.argv[1:]:
        m = json.loads(Path(f).read_text(encoding="utf-8")).get("machine") or m
    if m:
        out.append(f"Machine: {m['cores_logical']} logical cores ({m['cores_physical']} physical), "
                   f"{m['memory_gib']} GiB, {m['platform']}, Python {m['python']}")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
