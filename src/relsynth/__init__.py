# SPDX-License-Identifier: Apache-2.0
"""relsynth: Bayesian synthetic data for relational databases.

    import relsynth as rs
    spec = rs.introspect("sqlite:shop.db")      # draft a specification
    model = rs.fit(spec)                         # fit the Bayesian model
    data = model.sample(scale=2.0)               # a synthetic database
    model.evaluate(data).require(0.98)           # quality gate
    data.write("csv:synthetic/")

See README.md and docs/ for the user guide, the CLI, the connectors and the
theory (propositions and proofs).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ._lazy import lazy_package
from ._version import __version__

if TYPE_CHECKING:  # the names type checkers see; at run time they load on first use
    from . import privacy
    from .api import (Diagnosis, EvaluationReport, FittedModel, QualityReport, RunResult, Spec, SyntheticData,
                      assess_quality, clone_schema, connect, doctor, evaluate, export_model, extend, fit, introspect,
                      ping, profile, run, sample, tune, validate_spec, verify)
    from .engine import Synthesizer
    from .errors import EngineError, QualityGateError, RelsynthError, SourceError
    from .settings import Settings, SettingsError
    from .spec import SpecError, dump_spec, load_spec
    from .verify import VerifyReport

# public names load on first use (relsynth._lazy), so `import relsynth` and `relsynth --help` stay fast
lazy_package(__name__, {
    **dict.fromkeys(("Diagnosis", "EvaluationReport", "FittedModel", "QualityReport", "RunResult", "Spec",
                     "SyntheticData", "clone_schema", "connect", "doctor", "evaluate", "export_model", "extend", "fit",
                     "introspect", "ping", "profile", "assess_quality", "run", "sample", "tune", "validate_spec",
                     "verify"), ".api"),
    "Synthesizer": ".engine",
    **dict.fromkeys(("EngineError", "QualityGateError", "RelsynthError", "SourceError"), ".errors"),
    **dict.fromkeys(("SpecError", "dump_spec", "load_spec"), ".spec"),
    "VerifyReport": ".verify",
    **dict.fromkeys(("Settings", "SettingsError"), ".settings"),
}, modules=("privacy",))   # rs.privacy.assess, rs.privacy.write_report

__all__ = ["__version__", "Spec", "FittedModel", "SyntheticData", "EvaluationReport", "QualityReport", "RunResult",
           "Diagnosis", "introspect", "validate_spec", "fit", "sample", "evaluate", "assess_quality", "run", "doctor", "tune",
           "extend", "export_model", "verify", "clone_schema", "profile", "ping", "connect", "Synthesizer", "VerifyReport",
           "load_spec", "dump_spec", "RelsynthError", "SpecError", "SourceError", "EngineError", "QualityGateError", "privacy",
           "Settings", "SettingsError"]
