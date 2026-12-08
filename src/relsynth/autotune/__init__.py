# SPDX-License-Identifier: Apache-2.0
"""Self-tuning of the engine settings toward the user's objectives
(docs/autotune.md; research and design: docs/research/self-tuning.md).

    import relsynth.autotune as at
    res = at.autotune("spec.yaml", "objectives.yaml")
    res.met, res.confirmed, res.delta, res.report_markdown
"""
from __future__ import annotations

from .._lazy import lazy_package

lazy_package(__name__, {"autotune": ".loop", "AutotuneResult": ".loop", "Objectives": ".objectives",
                        "ObjectivesError": ".objectives", "load_objectives": ".objectives:load",
                        "parse_objectives": ".objectives:parse"})

__all__ = ["autotune", "AutotuneResult", "Objectives", "ObjectivesError", "load_objectives", "parse_objectives"]
