# SPDX-License-Identifier: Apache-2.0
"""CLI start and `import relsynth` load no heavy dependency (relsynth._lazy), and the public names keep their
meaning: relsynth.doctor stays the API function after the module of the same name is imported."""
from __future__ import annotations

import json
import subprocess
import sys

HEAVY = ("pandas", "scipy", "numpy", "sklearn", "pyarrow", "relsynth.engine")


def _loaded(code: str) -> list[str]:
    r = subprocess.run([sys.executable, "-c", code + f"\nimport sys,json;print(json.dumps([m for m in {HEAVY!r}"
                        " if m in sys.modules]))"], capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_import_relsynth_loads_no_heavy_module():
    assert _loaded("import relsynth") == []


def test_cli_help_and_version_load_no_heavy_module():
    for argv in (["--help"], ["--version"], ["run", "--help"], ["privacy", "--help"]):
        assert _loaded(f"from relsynth.cli import main\nmain({argv!r})") == [], argv


def test_public_names_resolve_and_keep_the_api_functions():
    import importlib
    import types

    import relsynth as rs
    for mod in ("doctor", "evaluate", "introspect", "verify"):
        importlib.import_module(f"relsynth.{mod}")
        assert isinstance(getattr(rs, mod), types.FunctionType), mod
    from relsynth.api import fit
    assert rs.fit is fit and "fit" in dir(rs) and rs.privacy.__name__ == "relsynth.privacy"
    assert not set(rs.__all__) - set(dir(rs))


def test_subpackages_keep_their_public_names():
    import importlib
    import types

    import relsynth.agents as ag
    import relsynth.autotune as at
    import relsynth.documents as docs
    importlib.import_module("relsynth.agents.review")
    assert isinstance(ag.review, types.FunctionType)          # the function, not the submodule of that name
    assert at.load_objectives.__module__ == "relsynth.autotune.objectives"
    assert ag.explain_report.__name__ == "explain" and docs.DocumentSynthesizer.__name__ == "DocumentSynthesizer"
    for pkg in (ag, at, docs):
        assert not set(pkg.__all__) - set(dir(pkg)), pkg.__name__


def test_unknown_name_raises_attribute_error():
    import pytest

    import relsynth as rs
    with pytest.raises(AttributeError):
        rs.no_such_name  # noqa: B018
