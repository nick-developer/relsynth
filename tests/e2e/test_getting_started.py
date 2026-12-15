# SPDX-License-Identifier: Apache-2.0
"""docs/getting-started.md, executed: every ```bash block of the page runs in order, as a reader would
type it, in a copy of examples/quickstart.  Blocks fenced ```shell (installation, Docker) are shown
only; ```text blocks are output.  Exit code 1 (some quality checks failed) is accepted, as the page
explains; anything higher fails the test, and the files the page names must exist."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "getting-started.md"
BLOCK = re.compile(r"^```bash\n(.*?)^```", re.M | re.S)


def _commands() -> list[str]:
    lines = []
    for block in BLOCK.findall(PAGE.read_text(encoding="utf-8")):
        lines += [ln for ln in block.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return lines


def test_page_has_runnable_blocks():
    cmds = _commands()
    assert cmds[0].startswith("cp -r examples/quickstart") and any(c.startswith("relsynth run") for c in cmds)


@pytest.mark.skipif(sys.platform == "win32", reason="the page's commands are POSIX shell")
def test_every_command_of_the_page_runs(tmp_path):
    shutil.copytree(ROOT / "examples" / "quickstart", tmp_path / "examples" / "quickstart")
    script = ["set -u"]
    for c in _commands():
        script += [c, 'rc=$?; if [ "$rc" -gt 1 ]; then echo "failed ($rc): ' + c.replace('"', "'") + '" >&2; exit "$rc"; fi']
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    if shutil.which("relsynth", path=env["PATH"]) is None:
        pytest.skip("the relsynth command is not installed")
    p = subprocess.run(["bash", "-c", "\n".join(script)], cwd=tmp_path, env=env, capture_output=True,
                       text=True, timeout=1800)
    assert p.returncode == 0, p.stderr[-4000:]
    run = tmp_path / "my-first-run"
    for f in ("synthetic.db", "scorecard.md", "diagnostics_bundle.json", "quality.json", "evaluation.md",
              "privacy/privacy_report.json", "privacy/privacy_report.html"):
        assert (run / f).exists(), f
    assert "grade" in p.stdout and "quick score" in p.stdout
    assert "internal: " in p.stdout
