# SPDX-License-Identifier: Apache-2.0
"""Docker Hub texts of the relsynth repository: check them, or render the description update body.

``check`` verifies Docker Hub's limits (short description at most 100 characters on one line, overview at
most 25,000 characters once rendered) and that the overview uses no placeholder other than ``@IMAGE@`` and
``@VERSION@``. ``render --image IMAGE --out FILE`` writes the JSON body of the description update, with the
image name and the package version filled in. Used by .github/workflows/dockerhub.yml.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXTS = ROOT / "docs" / "dockerhub"
SHORT_MAX = 100
OVERVIEW_MAX = 25_000
IMAGE_RE = re.compile(r"^docker\.io/[a-z0-9]+(?:[._-][a-z0-9]+)*/relsynth$")


def version() -> str:
    """Return the package version from src/relsynth/_version.py."""
    text = (ROOT / "src" / "relsynth" / "_version.py").read_text(encoding="utf-8")
    found = re.search(r"__version__\s*=\s*[\"']([^\"']+)", text)
    if not found:
        raise SystemExit("no __version__ in src/relsynth/_version.py")
    return found.group(1)


def texts(image: str) -> tuple[str, str]:
    """Return the short description and the overview rendered for ``image``."""
    short = (TEXTS / "description.txt").read_text(encoding="utf-8").strip()
    overview = (TEXTS / "overview.md").read_text(encoding="utf-8")
    overview = overview.replace("@IMAGE@", image).replace("@VERSION@", version())
    return short, overview


def problems(short: str, overview: str) -> list[str]:
    """List every way the texts break Docker Hub's limits or keep a placeholder."""
    found = []
    if not short or "\n" in short or len(short) > SHORT_MAX:
        found.append(f"short description must be one line of 1-{SHORT_MAX} characters (has {len(short)})")
    if len(overview) > OVERVIEW_MAX:
        found.append(f"overview has {len(overview)} characters, Docker Hub keeps {OVERVIEW_MAX}")
    left = sorted(set(re.findall(r"@[A-Z_]+@", overview)))
    if left:
        found.append(f"overview keeps unknown placeholders {left}")
    return found


def main(argv: list[str] | None = None) -> int:
    """Run ``check`` or ``render``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    render = sub.add_parser("render")
    render.add_argument("--image", required=True, help="docker.io/<namespace>/relsynth")
    render.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    image = args.image if args.command == "render" else "docker.io/example/relsynth"
    if not IMAGE_RE.match(image):
        print(f"not a Docker Hub relsynth image name: {image}", file=sys.stderr)
        return 2
    short, overview = texts(image)
    found = problems(short, overview)
    for problem in found:
        print(f"::error::{problem}", file=sys.stderr)
    if found:
        return 1
    if args.command == "render":
        args.out.write_text(json.dumps({"description": short, "full_description": overview}), encoding="utf-8")
    print(f"short description: {len(short)} characters; overview: {len(overview)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
