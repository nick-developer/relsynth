# SPDX-License-Identifier: Apache-2.0
"""Lazy public names for a package (PEP 562): `import relsynth` and the CLI's start do not load pandas, SciPy or
the engine until a name that needs them is used.

    lazy_package(__name__, {"fit": ".api", ...}, modules=("privacy",))

Each public name maps to the module that defines it (".module", or ".module:attr" for a name that differs) and
is imported on first access, then stored on the package.
A submodule may share its name with a public function (relsynth.doctor the module, relsynth.doctor the API
function): importing that submodule makes Python set the package attribute to the module, which the package
refuses for mapped names, so the public name keeps meaning the function, as the eager imports did.
"""
from __future__ import annotations

import importlib
import sys
import types


class _LazyPackage(types.ModuleType):
    _lazy_names: dict[str, str]

    def __setattr__(self, name: str, value) -> None:
        if isinstance(value, types.ModuleType) and name in self.__dict__.get("_lazy_names", {}):
            return
        super().__setattr__(name, value)


def lazy_package(package: str, names: dict[str, str], modules: tuple[str, ...] = ()) -> None:
    """Make `names` (public name -> defining module, relative to `package`) and the submodules `modules`
    load on first access."""
    mod = sys.modules[package]

    def __getattr__(name: str):
        if name in names:
            where, _, attr = names[name].partition(":")
            value = getattr(importlib.import_module(where, package), attr or name)
            object.__setattr__(mod, name, value)
            return value
        if name in modules:
            return importlib.import_module(f".{name}", package)
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted({*mod.__dict__, *names, *modules})

    mod.__class__ = _LazyPackage
    object.__setattr__(mod, "_lazy_names", dict(names))
    object.__setattr__(mod, "__getattr__", __getattr__)
    object.__setattr__(mod, "__dir__", __dir__)
