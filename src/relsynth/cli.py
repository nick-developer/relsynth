# SPDX-License-Identifier: Apache-2.0
"""The relsynth command line, for people and for CI/CD pipelines.

    relsynth introspect --source postgresql://analyst@db/sales --schema dw --out spec.yaml
    relsynth check spec.yaml                       # validate (exit 2 when invalid)
    relsynth plan spec.yaml                        # what is fitted in-database (no fitting)
    relsynth run spec.yaml --scale 2 --fail-under 0.98 --json
    relsynth evaluate spec.yaml --synthetic csv:out/
    relsynth doctor diagnostics_bundle.json --spec spec.yaml --apply
    relsynth tune spec.yaml --rounds 3
    relsynth export-model spec.yaml --out model/
    relsynth model spec.yaml                       # data model as Markdown + Mermaid
    relsynth clone-schema --source ... --target ... [--tables a b]
    relsynth profile --source ...                  # in-database counts (no rows leave)
    relsynth ping --source ...                     # connection test
    relsynth version
    relsynth ir migrate spec.yaml --out spec.ir.yaml   # 1.0 spec -> IR 2.0 (and ir validate, convert,
                                                   # privacy, odcs, from-odcs, openlineage, schema)
    relsynth agent review draft.yaml --md answers.md    # agents draft and explain; people decide (docs/agents.md)
    relsynth gov init registry/ --owner-key dpo.key    # governance: keys, policy, budget, approve, release,
                                                   # revoke, verify (docs/governance/design.md)

Exit codes: 0 success, 1 quality gate failed, 2 invalid spec or arguments,
3 connection / read / write failure, 4 fitting, sampling or internal error.
Every command accepts --json (one JSON document on stdout), --log-level and,
where it reads a spec, --set KEY=VALUE overrides (repeatable).  Credentials
come from the URL environment variables named in the spec (url_env,
password_env); they are never printed.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from ._version import __version__
from .errors import EXIT_GATE, EXIT_OK, EXIT_SPEC, RelsynthError, exit_code_for
from .spec import SpecError


# The commands' heavy modules (pandas, SciPy, the engine) load when a command runs, not at start: `relsynth
# --help` and argument errors answer without them.  The wrappers keep the names that callers and tests patch.
def read_bundle(*args, **kwargs):
    from .diagnostics import read_bundle as f
    return f(*args, **kwargs)


def write_bundle(*args, **kwargs):
    from .diagnostics import write_bundle as f
    return f(*args, **kwargs)


def introspect(*args, **kwargs):
    from .introspect import introspect as f
    return f(*args, **kwargs)


def parse_source(*args, **kwargs):
    from .pipeline import parse_source as f
    return f(*args, **kwargs)


def tune(*args, **kwargs):
    from .pipeline import tune as f
    return f(*args, **kwargs)


def write_model(*args, **kwargs):
    from .pipeline import write_model as f
    return f(*args, **kwargs)


def _doctor_module():
    """relsynth.doctor, the module (the package attribute of that name is the API function)."""
    return importlib.import_module("relsynth.doctor")

log = logging.getLogger("relsynth")

# names that older callers imported from relsynth.cli and now live in relsynth.pipeline: model scripts
# exported by v0.8 to 2.3 (`from relsynth.cli import _dataset_target`) and scripts that took run_pipeline
_MOVED = {"_dataset_target": "dataset_target", "run_pipeline": "run_pipeline"}


def __getattr__(name):
    """Resolve a name that moved to relsynth.pipeline, with a DeprecationWarning (PEP 562)."""
    if name in _MOVED:
        import warnings

        from . import pipeline
        new = _MOVED[name]
        warnings.warn(f"relsynth.cli.{name} is deprecated; use relsynth.pipeline.{new}",
                      DeprecationWarning, stacklevel=2)
        return getattr(pipeline, new)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------- helpers
class _Out:
    """Human lines on stdout, or one JSON document with --json."""

    def __init__(self, as_json: bool):
        self.as_json = as_json
        self.data: dict = {}

    def line(self, text: str = "") -> None:
        if not self.as_json:
            print(text)

    def put(self, **kw) -> None:
        self.data.update(kw)

    def flush(self, code: int) -> None:
        if self.as_json:
            from .diagnostics import _jsonable
            self.data.setdefault("exit_code", code)
            print(json.dumps(_jsonable(self.data), indent=1, default=str))


def _workers_arg(v: str):
    """--workers: auto or an integer >= 1."""
    if v.strip().lower() == "auto":
        return "auto"
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected auto or an integer >= 1, got {v!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected auto or an integer >= 1, got {v!r}")
    return n


def _spec(a):
    """The Spec of a command, with --set and --workers overrides applied."""
    from .api import Spec
    s = Spec.load(a.spec)
    # synth_workers: the --workers of run/extend/verify (autotune's own --workers counts parallel seeds)
    if getattr(a, "synth_workers", None) is not None:
        s = s.set("synthesis.workers", a.synth_workers)
    if getattr(a, "settings", None):
        ref = a.settings if a.settings.startswith("preset:") else str(Path(a.settings).resolve())
        s = s.set("synthesis.settings_file", ref)
    for kv in a.set or []:
        if "=" not in kv:
            raise SpecError(f"--set expects KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        s = s.set(k.strip(), v)
    return s


def _location(a, name):
    """The location section of --NAME and its --NAME-schema / -password-env /
    -url-env options; --NAME-url-env alone is enough (the URL stays in the
    environment, only its kind is read from it)."""
    v = getattr(a, name)
    env = getattr(a, f"{name}_url_env", None)
    if not v:
        if not env:
            raise SpecError(f"give --{name} or --{name}-url-env")
        if not os.environ.get(env):
            raise SpecError(f"--{name}-url-env: the environment variable {env} is not set")
        sec = {"kind": parse_source(os.environ[env])["kind"]}
    else:
        sec = parse_source(v)
    for opt in ("schema", "password_env", "url_env"):
        val = getattr(a, f"{name}_{opt}", None)
        if val:
            sec[opt] = val
    return sec


def _scorecard_lines(out, rep, limit=25):
    out.line(f"scorecard: {rep.passed}/{rep.total} checks passed ({rep.score:.1%})")
    for f in rep.failed[:limit]:
        out.line(f"  FAIL {f['area']}: {f['metric']} = {f['value']} (limit {f['limit']})")
    if len(rep.failed) > limit:
        out.line(f"  ... and {len(rep.failed) - limit} more (see the bundle)")


def _score_overrides(a) -> dict:
    """The score settings given on the command line (--score-weights, --score-context)."""
    cfg: dict = {}
    w = getattr(a, "score_weights", None)
    if w:
        ws = {}
        for part in w.split(","):
            if "=" not in part:
                raise SpecError(f"--score-weights expects AREA=WEIGHT,..., got {part!r}")
            k, v = part.split("=", 1)
            try:
                ws[k.strip()] = float(v)
            except ValueError:
                raise SpecError(f"--score-weights: {v!r} is not a number") from None
        cfg["weights"] = ws
    if getattr(a, "score_context", None):
        cfg["privacy_context"] = a.score_context
    return cfg


def _score_config(a, resolved: dict) -> dict:
    """The spec's synthesis.evaluation.score with the command-line overrides, validated."""
    from .quality.score import ScoreConfigError, resolve
    base = {k: v for k, v in ((resolved.get("synthesis") or {}).get("evaluation", {}).get("score") or {}).items()
            if v is not None}
    cfg = {**base, **_score_overrides(a)}
    try:
        resolve(cfg)
    except ScoreConfigError as e:
        raise SpecError(f"score: {e}") from e
    return cfg


def _score_out(out, sc) -> None:
    from .quality.score import lines
    out.put(score=sc)
    for ln in lines(sc):
        out.line(ln)


def _score_args(p):
    p.add_argument("--score-weights", metavar="AREA=W,...",
                   help="weights of the overall score, e.g. fidelity=0.4,utility=0.2,privacy=0.2,integrity=0.2 "
                        "(non-negative, sum 1; default 0.25 each; see docs/metrics.md)")
    p.add_argument("--score-context", metavar="NAME",
                   help="release context of the privacy report the score judges (default: internal)")


# ---------------------------------------------------------------------- commands
def cmd_version(a, out):
    import numpy
    import pandas
    import sqlalchemy
    out.put(version=__version__, python=sys.version.split()[0], numpy=numpy.__version__,
            pandas=pandas.__version__, sqlalchemy=sqlalchemy.__version__)
    out.line(f"relsynth {__version__} (python {sys.version.split()[0]}, numpy {numpy.__version__}, "
             f"pandas {pandas.__version__}, sqlalchemy {sqlalchemy.__version__})")
    return EXIT_OK


def cmd_introspect(a, out):
    from .data import mask_spec_urls
    from .spec import normalise, validate
    src = _location(a, "source")
    spec = introspect(src, name=a.name, sample_rows=a.sample_rows, include=a.include, exclude=a.exclude,
                      evidence=a.evidence, declared=not a.ignore_declared)
    # the draft is a file to share and review: its URL shows *** for the password, and
    # source.url_env names the environment variable that supplies the real URL
    import yaml
    shown = mask_spec_urls(spec)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fmt = getattr(a, "format", "auto")
    if fmt == "auto":
        from .ir import default_format
        fmt = default_format()
    if fmt == "ir":
        from . import ir
        Path(a.out).write_text(ir.dumps(ir.lift(json.loads(json.dumps(shown, default=str)))), encoding="utf-8")
    else:
        Path(a.out).write_text(yaml.safe_dump(json.loads(json.dumps(shown, default=str)), sort_keys=False, width=110),
                               encoding="utf-8")
    if shown.get("source") != spec.get("source"):
        out.line(f"the source URL's password is masked in {a.out}: set the environment variable "
                 f"{shown['source']['url_env']} to the full URL to run the spec")
    errs = validate(normalise(json.loads(json.dumps(spec, default=str))))
    out.line(f"wrote {a.out}: {len(spec['tables'])} tables, {len(spec['relationships'])} relationships")
    try:
        md = write_model(spec, str(Path(a.out).with_suffix("")) + ".model")
        out.line(f"wrote {md} (the data model)")
    except Exception as e:  # noqa: BLE001 - the draft is still useful without its report
        out.line(f"model report not written: {e}")
    if spec.get("review"):
        out.line("review these inferences:\n  - " + "\n  - ".join(spec["review"]))
    if errs:
        out.line("spec needs edits before it validates:\n  - " + "\n  - ".join(errs))
    out.put(spec=a.out, tables=len(spec["tables"]), relationships=len(spec["relationships"]),
            review=spec.get("review", []), errors=errs)
    return EXIT_OK


def cmd_check(a, out):
    s = _spec(a)
    errs = s.errors()
    out.put(spec=str(a.spec), valid=not errs, errors=errs)
    if errs:
        out.line("spec is invalid:\n  - " + "\n  - ".join(errs))
        return EXIT_SPEC
    r = s.resolved
    out.put(tables=len(r["tables"]), relationships=len(r["relationships"]), rules=len(r["rules"]))
    out.line(f"spec OK: {len(r['tables'])} tables, {len(r['relationships'])} relationships, {len(r['rules'])} rules")
    if a.connect:
        from .api import ping
        p = ping(_abs(r, "source"))
        out.put(source=p)
        out.line(f"source: {'reachable' if p.get('ok') else 'NOT reachable'} ({p.get('location', '')})"
                 + (f": {p.get('error')}" if not p.get("ok") else f", {p.get('tables')} tables"))
        if not p.get("ok"):
            return 3
        missing = _missing_tables(r)
        out.put(missing_tables=missing)
        if missing:
            out.line("tables of the spec missing from the source: " + ", ".join(missing))
            return 3
    return EXIT_OK


def _abs(spec, key):
    """A spec section with a relative path resolved against the spec's folder."""
    sec = dict(spec.get(key) or {})
    if sec.get("path") and not Path(sec["path"]).is_absolute():
        sec["path"] = str(Path(spec.get("_base_dir", ".")) / sec["path"])
    return sec


def _missing_tables(spec):
    from .data import source_connector
    with source_connector(spec) as c:
        return [t for t in spec["tables"] if not c.has_table(t)]


def cmd_plan(a, out):
    from .data import source_connector
    from .pushdown import planner
    s = _spec(a).resolved
    if a.pushdown:
        s["synthesis"]["pushdown"]["mode"] = a.pushdown
    with source_connector(s) as conn:
        p = planner.plan(s, conn)
        rows = {t: conn.count(t) for t in s["tables"] if conn.has_table(t)}
        cost = conn.cost_report(list(rows), p.pushed) if hasattr(conn, "cost_report") else None
    out.put(pushdown=p.to_dict(), rows=rows, **({"cost": cost} if cost else {}))
    out.line(f"pushdown mode {p.mode}; samples of {p.sample_rows:,} rows")
    w = max([len(t) for t in s["tables"]] + [10])
    for t in s["tables"]:
        n = rows.get(t)
        how = "statistics in the source + sample" if t in p.pushed else "loaded"
        why = f" ({p.reasons[t]})" if t in p.reasons else ""
        out.line(f"  {t:<{w}} {('-' if n is None else f'{n:,}'):>14} rows  {how}{why}")
    if cost:
        from .connectors.warehouse import human_bytes
        out.line(f"cost: about {human_bytes(cost['scanned'])} scanned in all (query tag {cost['query_tag']})")
        for t, c in cost["tables"].items():
            out.line(f"  {t:<{w}} {human_bytes(c['bytes']):>14} stored  x{c['scans']} scans")
        if cost.get("billing"):
            out.line(f"billing: {cost['billing']}")
    return EXIT_OK


def _governed(a, s=None):
    """The registry, policy and operator key of a governed run (--registry), checked
    before any data is read."""
    if not getattr(a, "registry", None):
        if any(getattr(a, k, None) for k in ("context", "release_target", "source_id")):
            raise SpecError("--context, --release-target and --source-id need --registry")
        return None
    from . import governance as G
    from .errors import PrivacyError
    missing = [f"--{k.replace('_', '-')}" for k in ("context", "release_target", "source_id", "key") if not getattr(a, k, None)]
    if missing:
        raise SpecError(f"a governed run (--registry) also needs {', '.join(missing)}")
    reg = G.open_registry(a.registry)
    pol = G.current_policy(reg)
    ctx = pol.context(a.context)
    if ctx["external"] and not _dp_mode(a, s):
        raise PrivacyError(f"context {a.context!r} is outside the organisation: differential privacy is required "
                           "(run with --dp); nothing was read")
    if a.release_target not in (ctx.get("allowed_targets") or []):
        raise SpecError(f"target {a.release_target!r} is not allowed for context {a.context!r} "
                        f"(allowed: {ctx.get('allowed_targets') or 'none'})")
    return {"G": G, "reg": reg, "policy": pol, "key": G.Signer.load(a.key), "started": G.now()}


def _dp_mode(a, s) -> bool:
    """Differential privacy mode: --dp, --epsilon, or a dp section in the spec."""
    if getattr(a, "dp", False) or getattr(a, "epsilon", None) is not None:
        return True
    from .dp.config import section
    return s is not None and section(s.resolved) is not None


def _record_governed(a, out, gv, res, s, privacy=None, dp_statement=None, public_facts_only=None, generator=None,
                     report=None, applied=None):
    G = gv["G"]
    rep = None
    if a.privacy_report:
        rep = json.loads(Path(a.privacy_report).read_text(encoding="utf-8"))
    elif a.assess:
        from . import privacy as P
        cfg = P.load_config(a.privacy_config) if a.privacy_config else P.load_config()
        cfg["contexts"] = G.contexts_from_policy(gv["policy"])
        if privacy is not None:
            # several units: the guarantee of the unit the attack suite assesses (or of each, largest first)
            pu = (privacy.get("units") or {}).get(cfg.get("unit"))
            stated = (pu or privacy)["stated"]
            cfg["release"] = {"dp": {"epsilon": float(stated["epsilon"]), "delta": float(stated["delta"]),
                                     "unit": cfg.get("unit") if pu else privacy["unit"]}}
        # outside DP mode the attacks fit the spec the release applied (the generators the selection chose)
        target = s if privacy is not None or generator is not None else res.data.spec
        rep = P.assess(target, cfg, generator=generator, progress=lambda m: out.line(m))
    report = report if privacy is not None else res.report
    sc = None
    if report is not None:
        sc = {"schema": "relsynth.scorecard/1", "passed": report.passed, "total": report.total, "score": report.score}
    # a DP run records the spec it applied (with --scenario), not a fresh copy of the source spec
    spec = (applied if applied is not None else s.resolved) if privacy is not None else res.data.spec
    seeds = {} if privacy is not None else {"generator": int(spec["synthesis"].get("seed", 0))}
    rr = G.record_run(gv["reg"], spec, dict(res.data), context=a.context, target=a.release_target,
                      operator=gv["key"], source_id=a.source_id, locator=_source_locator(spec),
                      command="relsynth " + " ".join(sys.argv[1:]), started=gv["started"], privacy_report=rep,
                      scorecard=sc, seeds=seeds, pol=gv["policy"], privacy=privacy, dp_statement=dp_statement,
                      public_facts_only=public_facts_only)
    d = rr.decisions[a.context]
    out.put(governance={"run": rr.run_id, "manifest": rr.manifest, "decision": d})
    out.line(f"manifest {rr.manifest[:12]}… recorded as run {rr.run_id} (log entry {rr.seq})")
    if not d["allow"]:
        out.line(f"before release to {a.context}/{a.release_target}:" + "".join(f"\n  - {r}" for r in d["reasons"]))


def _source_locator(spec):
    src = spec.get("source") or {}
    return src.get("url") or src.get("url_env") or src.get("path") or ""


def _dp_override(a) -> dict:
    o: dict = {}
    if getattr(a, "epsilon", None) is not None:
        o["epsilon"] = float(a.epsilon)
    if getattr(a, "dp_unit", None) is not None:
        units = [u.strip() for u in a.dp_unit.split(",") if u.strip()]
        if not units:
            raise SpecError("--dp-unit expects one table or a comma-separated list of tables")
        o["unit"] = units if len(units) > 1 else units[0]
    if getattr(a, "dp_measure", None):
        o["measure"] = a.dp_measure
    return o


def cmd_run_dp(a, out, s, gv):
    """`run` in differential privacy mode (docs/dp.md)."""
    from . import dp
    spec = s.resolved
    score_cfg = _score_config(a, spec)          # validated before any budget is spent
    if getattr(a, "scenario", None):
        # stage 2 is the ordinary engine on the DP seed: a scenario is post-processing
        from .scenarios import active
        active({**spec["synthesis"], "scenario": a.scenario})
        spec["synthesis"]["scenario"] = a.scenario
    override = {"enabled": True, **_dp_override(a)}
    led = dom = run_id = None
    if gv is not None:
        G = gv["G"]
        dom = gv["policy"].domain_of_source(a.source_id)
        override = dp.domain_override(spec, gv["policy"], dom or "", override)
        led, run_id = G.Ledger(gv["reg"], gv["policy"]), G.new_run_id()
    pl, cfg, _ = dp.plan(spec, override)            # refuses before anything is reserved or read
    if cfg.multi:
        each = f"rho {cfg.rho:.6g} each" if not cfg.unit_rho else \
            "rho " + ", ".join(f"{u} {cfg.rho_of(u):.6g}" for u in cfg.units)
        out.line(f"DP plan: units {', '.join(cfg.units)}, {each}, delta {cfg.delta:g}; "
                 + "; ".join(f"tables of {u}: {', '.join(pl.owned_by(u))}" for u in cfg.units)
                 + f"; public: {', '.join(pl.public) or 'none'}")
    else:
        out.line(f"DP plan: unit {cfg.unit}, rho {cfg.rho:.6g}, delta {cfg.delta:g}; tables of the unit: "
                 f"{', '.join(pl.order)}; public: {', '.join(pl.public) or 'none'}")
    # a domain with several units keeps one account per unit (RFC-G1-01, Prop. 1704)
    accounts = (cfg.units if cfg.multi else [cfg.unit]) if led is not None and gv["policy"].multi_unit(dom) else None
    if led is not None and accounts:
        led.reserve_units(dom, run_id, {u: (cfg.rho_of(u), cfg.delta * cfg.levels_delta_share) for u in accounts})
        for u in accounts:
            out.line(f"reserved rho {cfg.rho_of(u):.6g} in domain {dom!r}, account of {u}, for run {run_id}")
    elif led is not None:
        led.reserve(dom, run_id, cfg.rho, cfg.delta * cfg.levels_delta_share)
        out.line(f"reserved rho {cfg.rho:.6g} in domain {dom!r} for run {run_id}")
    target = _location(a, "target") if (a.target or a.target_url_env) else (a.out or None)
    t0 = time.time()
    settled: list = []
    settled_u: dict = {}

    def _touch():
        for u in accounts or [None]:
            led.touch(dom, run_id, unit=u)

    def _settle_units(per_unit):
        for u in accounts or []:
            settled_u[u] = led.settle(dom, run_id, per_unit[u]["rho"], per_unit[u]["delta"], unit=u)

    def _settle(r, d):
        if accounts:      # one unit of a domain with several: its own account
            settled_u[accounts[0]] = led.settle(dom, run_id, r, d, unit=accounts[0])
        else:
            settled.append(led.settle(dom, run_id, r, d))
    res = dp.synthesize(spec, override=override, out=target, write=not a.no_write, scale=a.scale,
                        datasets=a.datasets, seed=a.seed, privacy=not a.no_privacy,
                        before_read=_touch if led else None, after_fit=_settle if led else None,
                        after_fit_units=_settle_units if led else None)
    from .api import EvaluationReport
    rep = EvaluationReport(res.report["scorecard"]) if res.report.get("scorecard") is not None else None
    out.put(seconds=round(time.time() - t0, 1), rows={t: len(d) for t, d in res.data.items()},
            dp={"epsilon": res.epsilon, "delta": res.config.delta, "rho": res.rho, "delta_approx": res.delta,
                "unit": res.config.units if res.config.multi else res.config.unit,
                "charges": [c.to_manifest() for c in res.charges],
                **({"units": res.per_unit} if res.per_unit else {})},
            written=[_mask(w) for w in (res.run.written if res.run else [])])
    if res.per_unit:
        for u, v in res.per_unit.items():
            out.line(f"DP guarantee: ({v['epsilon']:.4g}, {res.config.delta:g})-DP for one {u} and all their rows "
                     f"(rho {v['rho']:.6g})")
    else:
        out.line(f"DP guarantee: ({res.epsilon:.4g}, {res.config.delta:g})-DP for one {res.config.unit} and all their "
                 f"rows (rho {res.rho:.6g})")
    if rep is not None:
        out.put(scorecard={"passed": rep.passed, "total": rep.total, "score": rep.score, "failed": rep.failed})
        _scorecard_lines(out, rep)
        # the quick score reads the scorecard already computed for this release: no further assessment
        from .quality.score import from_scorecard, to_markdown as score_md
        sc = from_scorecard(rep.raw, config=score_cfg)
        _score_out(out, sc)
        if a.report:
            Path(a.report).write_text(rep.to_markdown() + "\n" + score_md(sc), encoding="utf-8")
    if gv is not None:
        from .governance.accounting import dec
        if accounts:
            notes = {}
            for u in accounts:
                summ = led.summary(dom, unit=u)
                notes[u] = {"seq": settled_u[u], "domain_rho": dec(summ["rho"]),
                            "domain_delta": dec(summ["delta_spent"], 30), "domain_epsilon": dec(summ["epsilon"], 6)}
            res.statement["domain"] = {"domain": dom, "delta": dec(summ["delta"], 30),
                                       "units": {u: {"epsilon_after_this_release": n["domain_epsilon"]}
                                                 for u, n in notes.items()}}
            note = notes if cfg.multi else notes[accounts[0]]
        else:
            summ = led.summary(dom)
            note = {"seq": settled[0], "domain_rho": dec(summ["rho"]), "domain_delta": dec(summ["delta_spent"], 30),
                    "domain_epsilon": dec(summ["epsilon"], 6)}
            res.statement["domain"] = {"domain": dom, "epsilon_after_this_release": note["domain_epsilon"],
                                       "delta": dec(summ["delta"], 30)}
        _record_governed(a, out, gv, res, s, privacy=dp.manifest_privacy(res, run_id, note),
                         dp_statement=res.statement, public_facts_only=cfg.spec_is_public,
                         generator=dp.generator(spec, override), report=rep, applied=spec)
    if a.dp_statement:
        Path(a.dp_statement).write_text(json.dumps(res.statement, indent=2), encoding="utf-8")
        out.line(f"DP statement -> {a.dp_statement}")
    if a.fail_under is not None and rep is not None and rep.score + 1e-12 < a.fail_under:
        out.line(f"quality gate failed: {rep.score:.3f} < {a.fail_under:.3f}")
        out.put(gate={"fail_under": a.fail_under, "passed": False})
        return EXIT_GATE
    return EXIT_OK


def cmd_run(a, out):
    from .api import run
    s = _spec(a)
    gv = _governed(a, s)
    if _dp_mode(a, s):
        return cmd_run_dp(a, out, s, gv)
    target = _location(a, "target") if (a.target or a.target_url_env) else (a.out or None)
    score_cfg = _score_config(a, s.resolved)
    t0 = time.time()
    res = run(s, scale=a.scale, out=target, datasets=a.datasets, mode=a.mode, pushdown=a.pushdown, seed=a.seed,
              privacy=not a.no_privacy, write=not a.no_write, bundle=a.bundle, raise_errors=False,
              privacy_check=not a.no_privacy_check, scenario=a.scenario)
    out.put(bundle=a.bundle, seconds=round(time.time() - t0, 1),
            rows={t: len(d) for t, d in (res.data or {}).items()},
            pushdown=res.bundle.get("pushdown"), errors=[{"step": e["step"], "error": e["error"]} for e in res.errors],
            written=[_mask(w) for w in res.written])
    sel = res.bundle.get("generator_selection")
    if sel:
        out.put(generator_selection=sel)
        picked = sorted(set(sel["chosen"].values()))
        out.line(f"generator selection ({sel['mode']}): {', '.join(picked) or 'no table to choose for'}")
    if res.report is not None:
        out.put(scorecard={"passed": res.report.passed, "total": res.report.total, "score": res.report.score,
                           "failed": res.report.failed})
        _scorecard_lines(out, res.report)
    if res.privacy_check is not None:
        from .privacy.quick import line as privacy_line
        out.put(privacy_check=res.privacy_check)
        out.line(privacy_line(res.privacy_check))
    if res.report is not None:
        from .quality.score import to_markdown as score_md
        sc = res.quick_score(score_cfg)
        _score_out(out, sc)
        if a.report:
            Path(a.report).write_text(res.report.to_markdown() + "\n" + score_md(sc), encoding="utf-8")
    if a.bundle:
        out.line(f"diagnostics bundle -> {a.bundle}")
    if res.errors:
        out.line(f"{len(res.errors)} step(s) failed: " + "; ".join(f"{e['step']}: {e['error']}" for e in res.errors))
        out.line("run `relsynth doctor` on the bundle for causes and fixes")
        return _run_exit_code(res)
    if gv is not None:
        _record_governed(a, out, gv, res, s)
    if a.fail_under is not None and res.report is not None and res.report.score + 1e-12 < a.fail_under:
        out.line(f"quality gate failed: {res.report.score:.3f} < {a.fail_under:.3f}")
        out.put(gate={"fail_under": a.fail_under, "passed": False})
        return EXIT_GATE
    if a.fail_under is not None:
        out.put(gate={"fail_under": a.fail_under, "passed": True})
    return EXIT_OK


def cmd_extend(a, out):
    """Fit, draw the base dataset and write the new rows of every step after it."""
    from .api import fit, extend
    s = _spec(a)
    t0 = time.time()
    model = fit(s, seed=a.seed)
    base = model.sample(dataset=a.dataset)
    steps = extend(model, a.until, base=base, dataset=a.dataset, start=a.start, step=a.step)
    root = Path(a.out)
    if a.with_base:
        base.to_csv(root / "base")
    written = []
    for lo, _hi, part in steps:
        if not any(len(d) for d in part.values()):
            continue
        d = root / f"delta-{lo.strftime('%Y-%m-%dT%H%M' if a.step == 'hour' else '%Y-%m-%d')}"
        d.mkdir(parents=True, exist_ok=True)
        for t, df in part.items():
            df.to_csv(d / f"{t}.csv", index=False)
        written.append({"step": str(lo), "rows": {t: len(df) for t, df in part.items()}})
    out.put(seconds=round(time.time() - t0, 1), steps=len(steps), written=written, out=str(root))
    out.line(f"{len(written)} non-empty step(s) of {len(steps)} -> {root}")
    return EXIT_OK


def _run_exit_code(res) -> int:
    """Exit code of a run with failed steps: from its first exception; reading the
    source or writing the target count as I/O unless the error is a spec error."""
    from .errors import EXIT_IO
    step, exc = res.exceptions[0]
    code = exit_code_for(exc)
    if code == 4 and (step == "load" or step.startswith("write")) and not isinstance(exc, SpecError):
        return EXIT_IO
    return code


def _mask(sec):
    from .data import mask_spec_urls
    return mask_spec_urls({"target": dict(sec)})["target"]


def _no_dp(s, what: str) -> None:
    """Refuse a command that would turn real data into spec values or models
    outside the DP accounting of a spec in DP mode (docs/dp.md#what-dp-mode-refuses)."""
    from .dp.config import section
    from .errors import PrivacyError
    if section(s.resolved if hasattr(s, "resolved") else s) is not None:
        raise PrivacyError(f"{what} reads real data outside the DP accounting, and its output would not be covered by "
                           "the guarantee; run it on a copy of the spec without synthesis.privacy.dp (internal use only)")


def cmd_verify(a, out):
    from .api import verify
    s = _spec(a)
    _no_dp(s, "verify")
    target = _location(a, "target") if (a.target or a.target_url_env) else None
    rep = verify(s, draws=a.draws, stability=not a.no_stability, out=target, privacy=not a.no_privacy,
                 pushdown=a.pushdown or "off", seed=a.seed)
    out.put(verify=rep.to_dict())
    out.line(f"model checks: {rep.passed}/{rep.total} passed ({rep.seconds}s)")
    for c in rep.failed():
        out.line(f"  FAIL {c['id']} {c['what']}: {c['value']} (target {c['target']})")
    for e in rep.errors:
        out.line(f"  could not run {e['step']}: {_scrub(str(e['error']))}")
    if a.report:
        Path(a.report).write_text(rep.to_markdown(), encoding="utf-8")
    if a.bundle:
        rep.save_bundle(a.bundle)
        out.line(f"diagnostics bundle -> {a.bundle}")
    return EXIT_OK if rep.ok else EXIT_GATE


def cmd_evaluate(a, out):
    from .api import evaluate
    from .connectors import from_spec
    s = _spec(a)
    sec = parse_source(a.synthetic)
    r = s.resolved
    with from_spec(sec, Path(".")) as conn:
        syn = {t: conn.read_table(t) for t in r["tables"] if conn.has_table(t)}
    missing = [t for t in r["tables"] if t not in syn]
    if missing:
        raise SpecError("synthetic data lacks tables: " + ", ".join(missing))
    if a.quality_gate and not a.quality:
        raise SpecError("--quality-gate needs --quality FILE")
    q = None
    if a.quality:
        from .api import assess_quality
        from .spec import read_yaml
        cfg = read_yaml(a.quality_config) if a.quality_config else None
        hold = None
        if a.holdout:
            with from_spec(parse_source(a.holdout), Path(".")) as conn:
                hold = {t: conn.read_table(t) for t in r["tables"] if conn.has_table(t)}
        q = assess_quality(s, syn, holdout=hold, config=cfg, privacy=not a.no_privacy,
                           privacy_report=a.privacy_report, score=_score_overrides(a))
        q.to_json(a.quality)
        rep = q.scorecard
        out.put(quality={k: q.vector[k] for k in ("fidelity", "utility", "integrity", "verdict")})
        for k in ("fidelity", "utility", "integrity"):
            v = q.vector[k]
            out.line(f"{k}: {v['passed']}/{v['checks']} passed, {v['failed']} failed "
                     f"({v['allowed_failures']} allowed) -> {'pass' if v['pass'] else 'FAIL'}")
        out.line(f"quality report -> {a.quality}")
    else:
        rep = evaluate(s, syn, privacy=not a.no_privacy)
    if a.output:
        rep.to_json(a.output)
    out.put(scorecard={"passed": rep.passed, "total": rep.total, "score": rep.score, "failed": rep.failed})
    _scorecard_lines(out, rep)
    if q is not None:
        sc = q.score
    else:
        from .quality.score import from_scorecard
        pr = json.loads(Path(a.privacy_report).read_text(encoding="utf-8")) if a.privacy_report else None
        sc = from_scorecard(rep.raw, privacy_report=pr, config=_score_config(a, r))
    _score_out(out, sc)
    if a.report:
        from .quality.score import to_markdown as score_md
        Path(a.report).write_text(rep.to_markdown() + "\n" + score_md(sc), encoding="utf-8")
    if a.fail_under is not None and rep.score + 1e-12 < a.fail_under:
        out.line(f"quality gate failed: {rep.score:.3f} < {a.fail_under:.3f}")
        return EXIT_GATE
    if a.quality_gate and not q.ok:
        bad = [k for k in ("fidelity", "utility", "integrity") if not q.vector[k]["pass"]]
        out.line("quality gate failed: " + ", ".join(bad) + " did not pass (2.0 report)")
        out.put(gate={"quality_vector": True, "passed": False, "failed_areas": bad})
        return EXIT_GATE
    return EXIT_OK


def _write_like(doc, spec: dict, dest) -> None:
    """Write spec (a 1.0 spec) to dest in the format of doc, the file it was read
    from: an IR document stays an IR document, with the 1.0 spec's changes merged
    into it (ir.update), so its annotations survive."""
    import yaml
    from .ir import dumps, is_ir, update
    clean = {k: v for k, v in spec.items() if not str(k).startswith("_")}
    if is_ir(doc):
        text = dumps(update(doc, json.loads(json.dumps(clean, default=str))))
    else:
        text = yaml.safe_dump(clean, sort_keys=False, width=110)
    Path(dest).write_text(text, encoding="utf-8")


def cmd_doctor(a, out):
    from .spec import from_ir, read_yaml
    b = read_bundle(a.bundle)
    issues = _doctor_module().diagnose(b)
    patches = _doctor_module().merge_patches(issues)
    md = _doctor_module().render(issues, patches, b)
    if a.report:
        Path(a.report).write_text(md, encoding="utf-8")
    out.line(md)
    out.put(issues=[{"id": i.id, "severity": i.severity, "kind": i.kind, "where": i.where, "message": i.message}
                    for i in issues], patches=patches)
    if a.apply:
        doc = read_yaml(a.spec) if a.spec else b["spec"]
        raw = from_ir(doc)
        _no_dp(raw, "doctor --apply")
        new = _doctor_module().apply_patches(raw, patches)
        dest = a.out or (str(Path(a.spec).with_suffix("")) + ".fixed.yaml" if a.spec else "spec.fixed.yaml")
        _write_like(doc, new, dest)
        out.line(f"applied {len(patches)} change(s) -> {dest}")
        out.put(fixed_spec=dest)
    return EXIT_OK


def cmd_tune(a, out):
    from .spec import load_spec, read_yaml
    _no_dp(load_spec(a.spec), "tune")
    best, bundle, hist = tune(a.spec, a.rounds)
    dest = a.out or str(Path(a.spec).with_suffix("")) + ".tuned.yaml"
    _write_like(read_yaml(a.spec), best, dest)
    if a.bundle:
        write_bundle(bundle, a.bundle)
    for h in hist:
        out.line(f"round {h['round']}: {h['passed']}/{h['total']} passed; fixes: {list(h['patches'])}")
    out.line(f"best spec -> {dest}")
    out.put(best_spec=dest, history=hist)
    return EXIT_OK


def cmd_model(a, out):
    from .spec import read_spec
    raw = read_spec(a.spec)
    stem = a.out or str(Path(a.spec).with_suffix("")) + ".model"
    md = write_model(raw, stem)
    out.line(f"wrote {md} and {stem}.json")
    out.put(markdown=md, json=f"{stem}.json")
    return EXIT_OK


def cmd_export_model(a, out):
    from .pipeline import export_model_for
    s = _spec(a)
    _no_dp(s, "export-model")
    fmts = tuple(x.strip() for x in a.formats.split(",") if x.strip())
    dest = a.out or str(Path(a.spec).with_suffix("")) + ".model"
    res = export_model_for(s.resolved, dest, draws=a.draws, formats=fmts, replica_check=not a.no_replica_check,
                           stan=a.stan)
    nok = sum(c["ok"] for c in res["checks"])
    nfail = sum(not c["ok"] and c.get("level") != "warn" for c in res["checks"])
    out.line(f"model verification: {nok}/{len(res['checks'])} checks pass")
    for c in res["checks"]:
        if not c["ok"]:
            out.line(f"  {'WARN' if c.get('level') == 'warn' else 'FAIL'} {c['check']}: {c['detail']}")
    if res.get("replica"):
        out.line(f"replica: {res['replica'].get('replica scorecard')}")
    out.line("wrote " + ", ".join(res["files"]))
    out.put(files=res["files"], checks=res["checks"], replica=res.get("replica"))
    return EXIT_OK if nfail == 0 else EXIT_GATE


def cmd_clone_schema(a, out):
    from .api import clone_schema
    made = clone_schema(_location(a, "source"), _location(a, "target"), tables=a.tables, replace=a.replace)
    out.line(f"created {len(made)} table(s): " + ", ".join(made))
    out.put(tables=made)
    return EXIT_OK


def cmd_profile(a, out):
    from .api import profile
    prof = profile(_location(a, "source"), tables=a.tables, top=a.top)
    if a.output:
        Path(a.output).write_text(json.dumps(prof, indent=1, default=str), encoding="utf-8")
    for t, d in prof.items():
        out.line(f"{t}: {d['rows']:,} rows, {len(d['columns'])} columns, primary key {d['primary_key'] or '-'}")
        for c, cd in d["columns"].items():
            nn = cd["non_null"]
            dist = cd.get("distinct", "?")
            out.line(f"    {c:<32} {cd['type']:<18} non-null {nn:>12,}  distinct {dist}")
    out.put(profile=prof)
    return EXIT_OK


def cmd_privacy(a, out):
    from . import privacy as P
    s = _spec(a)
    cfg = P.load_config(a.config) if a.config else P.load_config()
    if a.cache:
        cfg["cache"] = a.cache
    if a.jobs:
        cfg["attacks"]["membership"]["shadow"]["n_jobs"] = a.jobs
    if a.no_shadow:
        cfg["attacks"]["membership"]["shadow"]["enabled"] = False
    salt = bytes.fromhex(Path(a.salt_file).read_text().strip()) if a.salt_file and Path(a.salt_file).exists() else None
    # a spec in DP mode is audited through the DP pipeline, against its guarantee (privacy.assess)
    rep = P.assess(s, cfg, salt=salt, progress=lambda m: out.line(m))
    P.sign_off(rep, a.signed_off_by)
    paths = P.write_report(rep, a.out)
    if salt is None:
        # the salt maps person labels back to keys: kept apart from the report, readable by the owner only
        sf = Path(a.salt_file or Path(a.out) / "privacy_salt.key")
        sf.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(sf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(rep["_salt"] + "\n")
        out.line(f"pseudonym salt -> {sf} (keep it private; do not share it with the report)")
    verdicts = {n: c["verdict"] for n, c in rep["contexts"].items()}
    out.put(privacy={"verdicts": verdicts, "report": paths, "seconds": rep["timings"]["total_seconds"]})
    for n, v in verdicts.items():
        out.line(f"{n}: {v.upper()}")
    out.line(f"report -> {paths['html']}")
    if a.context:
        # verdicts from mildest to worst; blocked, and a review still waiting for its sign-off, count as fail
        rank = ("pass", "review", "fail")
        ctx = rep["contexts"].get(a.context)
        v = P.gate_verdict(ctx) if ctx else "fail"
        if rank.index(v) >= rank.index(a.fail_on):
            return EXIT_GATE
    return EXIT_OK


def cmd_ping(a, out):
    from .api import ping
    p = ping(_location(a, "source"))
    out.put(**p)
    if p.get("ok"):
        out.line(f"ok: {p['location']} ({p['tables']} tables, {p['seconds']} s)")
        return EXIT_OK
    out.line(f"cannot connect: {_scrub(str(p.get('error')))}")
    out.put(error=_scrub(str(p.get("error"))))
    return 3


def cmd_generators(a, out):
    from .generators import default_registry
    reg = default_registry()
    items = reg.list()
    if a.action == "show":
        e = reg.entries.get(a.name)
        if e is None:
            reg.entry(a.name)                      # raises with the installed names
        items = [e.info()]
    out.put(generators=items, warnings=reg.warnings)
    for g in items:
        if g.get("error"):
            out.line(f"{g['name']:<14} BROKEN  {g['error']}")
            continue
        src = "built-in" if g["source"] == "built-in" else f"{g['package']} {g['package_version']}"
        out.line(f"{g['name']:<14} {g['version']:<6} {src:<28} {g['description']}")
        if g.get("unavailable"):
            out.line(f"  unavailable: {g['unavailable']}")
        if a.action == "show":
            for k, v in g["capabilities"].items():
                out.line(f"  {k}: {', '.join(v) if isinstance(v, list) else v}")
    for w in reg.warnings:
        out.line(f"warning: {w}")
    return EXIT_OK if all(not g.get("error") for g in items) else EXIT_SPEC


def cmd_compute(a, out):
    """`relsynth compute`: the presets, the GPUs found and the plan for each GPU need."""
    from .compute import detect_gpus, presets, resolve
    # the user typed the file, so its own folder is the trusted root
    file = os.path.realpath(a.file) if a.file else None
    base = os.path.dirname(file) if file else None
    settings = {"preset": a.preset, "file": file}
    found = detect_gpus()
    out.put(presets=presets(file, base), gpus=found)
    plans = {}
    for need in ("never", "optional", "required"):
        try:
            plans[need] = resolve(settings, need, who=f"a generator with gpu: {need}", base_dir=base,
                                  gpus=found).to_dict()
        except ValueError as e:
            plans[need] = {"error": str(e)}
    out.put(plans=plans)
    out.line(f"GPUs found: {found or 'none'}")
    for need, pl in plans.items():
        out.line(f"gpu {need:<9} -> " + (f"error: {pl['error']}" if "error" in pl else
                                          f"{pl['device']} {pl['device_ids'] or ''} "
                                          f"precision {pl['precision']} {'; '.join(pl['notes'])}"))
    return EXIT_OK


# ---------------------------------------------------------------------- parser
def _common(p):
    p.add_argument("--json", action="store_true", help="print one JSON document on stdout (for CI)")
    p.add_argument("--log-level", default=None, choices=["debug", "info", "warning", "error"],
                   help="progress detail on stderr (default info; RELSYNTH_QUIET=1 sets warning)")


def _spec_args(p):
    p.add_argument("spec", help="the YAML specification")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a spec value, e.g. --set synthesis.scale.default=2 (repeatable)")
    p.add_argument("--settings", metavar="FILE", help="an engine settings file (or preset:fast | preset:thorough) "
                   "merged under the spec's synthesis block; see docs/settings.md")


def _loc_args(p, name, required=True, help_=""):
    # not required by argparse: --NAME-url-env can name the location instead (checked in _location)
    p.add_argument(f"--{name}", help=(help_ or "csv:DIR | parquet:DIR | sqlite:FILE | database URL "
                                      "(postgresql://, mssql://, oracle://, mysql://, mariadb://, "
                                      "databricks://, fabric://, snowflake://, bigquery://)")
                   + ("" if not required else f"; or give --{name}-url-env"))
    p.add_argument(f"--{name}-schema", help="database schema")
    p.add_argument(f"--{name}-password-env", help="environment variable holding the password")
    p.add_argument(f"--{name}-url-env", help="environment variable holding the whole URL")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="relsynth", description="Bayesian synthetic data for relational databases.",
                                epilog="exit codes: 0 ok, 1 quality gate failed, 2 invalid spec/arguments, "
                                       "3 connection or I/O failure, 4 engine failure")
    p.add_argument("--version", action="version", version=f"relsynth {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    s = sub.add_parser("introspect", help="draft a spec from a database or folder")
    _loc_args(s, "source")
    s.add_argument("--schema", dest="source_schema_alt", help=argparse.SUPPRESS)
    s.add_argument("--out", default="spec.yaml", help="where the drafted spec is written")
    s.add_argument("--name", default="draft", help="the spec's name")
    s.add_argument("--sample-rows", type=int, default=20000, help="random rows read per table")
    s.add_argument("--include", nargs="*", help="table-name patterns to read (regular expressions)")
    s.add_argument("--exclude", nargs="*", help="table-name patterns to leave out, e.g. sys.* DatabaseLog")
    s.add_argument("--evidence", choices=["names+data", "data"], default="names+data",
                   help="identify keys and links from values and names (default) or from values only")
    s.add_argument("--ignore-declared", action="store_true",
                   help="hide the catalog's keys and links and identify them from the data (for testing)")
    s.add_argument("--format", choices=["auto", "v1", "ir"], default="auto",
                   help="write a relsynth 1.0 spec or an IR 2.0 document; auto (default) writes IR from "
                        "release 2.0 and 1.0 before")
    s.set_defaults(fn=cmd_introspect)

    for name, hlp in (("check", "validate a spec"), ("validate", "validate a spec (alias of check)")):
        s = sub.add_parser(name, help=hlp)
        _spec_args(s)
        s.add_argument("--connect", action="store_true", help="also connect to the source and find every table")
        s.set_defaults(fn=cmd_check)

    s = sub.add_parser("plan", help="which tables are fitted from in-database statistics (no fitting)")
    _spec_args(s)
    s.add_argument("--pushdown", choices=["auto", "on", "off"], help="override synthesis.pushdown.mode")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("run", help="fit, sample, write and score")
    _spec_args(s)
    s.add_argument("--scale", type=float, help="size multiplier of the synthetic entities")
    s.add_argument("--out", help="output folder for CSV files (default: the spec's target)")
    _loc_args(s, "target", required=False, help_="write to this location instead of the spec's target")
    s.add_argument("--bundle", default="diagnostics_bundle.json", help="diagnostics bundle path ('' for none)")
    s.add_argument("--report", help="also write the scorecard and the quick score as Markdown")
    s.add_argument("--no-privacy", action="store_true", help="skip distance-to-closest-record checks")
    s.add_argument("--no-privacy-check", action="store_true",
                   help="skip the quick membership privacy check on a proxy release (docs/privacy.md)")
    s.add_argument("--no-write", action="store_true", help="score only; write no synthetic data")
    s.add_argument("--datasets", type=int, help="number of synthetic datasets (independent posterior draws)")
    s.add_argument("--mode", choices=["draw", "mean"], help="posterior draw (default) or posterior means")
    s.add_argument("--pushdown", choices=["auto", "on", "off"], help="override synthesis.pushdown.mode")
    s.add_argument("--seed", type=int, help="override synthesis.seed")
    s.add_argument("--workers", dest="synth_workers", type=_workers_arg, metavar="N|auto",
                   help="override synthesis.workers: processes to use (default auto, the available CPUs)")
    s.add_argument("--fail-under", type=float, metavar="SHARE",
                   help="quality gate: exit 1 when the share of passed checks is below SHARE (0-1)")
    s.add_argument("--scenario", help="apply this scenario of synthesis.scenarios (docs/scenarios.md)")
    _score_args(s)
    g = s.add_argument_group("governance (docs/governance/design.md)")
    g.add_argument("--registry", help="record a signed manifest of this run in this registry")
    g.add_argument("--context", help="intended release context from the organisation policy")
    g.add_argument("--release-target", help="intended target id from the context's allowed_targets")
    g.add_argument("--source-id", help="the source's id in the organisation policy (selects its privacy domain)")
    g.add_argument("--key", help="the operator's private signing key")
    g.add_argument("--privacy-report", help="privacy_report.json of `relsynth privacy` for this spec")
    g.add_argument("--assess", action="store_true", help="run the privacy assessment against the policy's contexts")
    g.add_argument("--privacy-config", help="privacy.yaml for --assess (its contexts are replaced by the policy's)")
    d = s.add_argument_group("differential privacy (docs/dp.md)")
    d.add_argument("--dp", action="store_true", help="differentially private run (the spec's synthesis.privacy.dp)")
    d.add_argument("--epsilon", type=float, help="this run's epsilon (implies --dp; overrides the spec)")
    d.add_argument("--dp-unit", help="the privacy unit table (default: the spec's, or the policy domain's); "
                                     "several units separated by commas, each with the full budget (tables disjoint)")
    d.add_argument("--dp-measure", choices=["copula", "mst", "aim"],
                   help="what stage 1 measures beyond one-way histograms: a copula (default) or two-way marginals "
                        "chosen by MST or AIM (docs/dp.md sec. 7)")
    d.add_argument("--dp-statement", help="also write the DP statement (JSON) here")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("extend", help="continue the event histories of a synthetic dataset step by step "
                                      "(new rows per day as CSV deltas)")
    _spec_args(s)
    s.add_argument("--until", required=True, help="end of the extension (date or datetime, exclusive)")
    s.add_argument("--start", help="start of the extension (default: the end of the source's time range)")
    s.add_argument("--step", default="day", choices=["hour", "day", "week", "month"], help="delta period")
    s.add_argument("--dataset", type=int, default=0, help="the base dataset (posterior draw number)")
    s.add_argument("--out", default="deltas", help="folder for delta-<period>/<table>.csv")
    s.add_argument("--with-base", action="store_true", help="also write the base dataset to <out>/base")
    s.add_argument("--seed", type=int, help="override synthesis.seed")
    s.add_argument("--workers", dest="synth_workers", type=_workers_arg, metavar="N|auto",
                   help="override synthesis.workers: processes to use (default auto, the available CPUs)")
    s.set_defaults(fn=cmd_extend)

    s = sub.add_parser("verify", help="model checks on real data (R1-R7): scorecard, convergence, "
                                      "posterior predictive checks, scale rule, structure, stability")
    _spec_args(s)
    s.add_argument("--draws", type=int, default=5, help="synthetic copies for the posterior predictive checks")
    s.add_argument("--no-stability", action="store_true", help="skip the two extra fits (R6, R7)")
    s.add_argument("--pushdown", choices=["auto", "on", "off"], help="default off: every table is loaded whole")
    s.add_argument("--seed", type=int, help="override synthesis.seed")
    s.add_argument("--workers", dest="synth_workers", type=_workers_arg, metavar="N|auto",
                   help="override synthesis.workers: processes to use (default auto, the available CPUs)")
    s.add_argument("--no-privacy", action="store_true", help="skip distance-to-closest-record checks")
    _loc_args(s, "target", required=False, help_="also write the first synthetic database here")
    s.add_argument("--report", help="write the checks as Markdown")
    s.add_argument("--bundle", help="write a diagnostics bundle with the checks (for doctor)")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("privacy", help="attack a release per person and write a privacy report per release context")
    _spec_args(s)
    s.add_argument("--config", help="privacy.yaml: privacy unit, sensitive attributes, quasi-identifiers, "
                                    "contexts and limits (docs/privacy.md)")
    s.add_argument("--out", default="privacy_report", help="folder for privacy_report.json, .md and .html")
    s.add_argument("--cache", help="folder that keeps shadow fits between runs")
    s.add_argument("--jobs", type=int, help="parallel shadow fits (default: synthesis.workers, every available CPU)")
    s.add_argument("--no-shadow", action="store_true", help="skip shadow-model membership inference (fast)")
    s.add_argument("--salt-file", help="secret salt for person labels (hex); reused when it exists, else a new "
                                       "one is written there (default: OUT/privacy_salt.key)")
    s.add_argument("--context", help="gate on this release context (internal, partner, public): exit 1 when its "
                                     "verdict reaches --fail-on")
    s.add_argument("--fail-on", default="fail", choices=["review", "fail"])
    s.add_argument("--signed-off-by", help="the person (the DPO) who signs off a 'review' verdict; without it a "
                                           "review that needs a sign-off counts as fail at the gate")
    s.set_defaults(fn=cmd_privacy)

    s = sub.add_parser("evaluate", help="score synthetic data already written")
    _spec_args(s)
    s.add_argument("--synthetic", required=True, help="where the synthetic tables are (csv:DIR, sqlite:FILE, URL)")
    s.add_argument("--output", help="write every metric as JSON")
    s.add_argument("--no-privacy", action="store_true", help="skip distance-to-closest-record checks")
    s.add_argument("--fail-under", type=float, metavar="SHARE",
                   help="quality gate: exit 1 when the share of passed checks is below SHARE (0-1)")
    s.add_argument("--quality", metavar="FILE",
                   help="also write the calibrated 2.0 quality report (fidelity, utility, integrity) as JSON")
    s.add_argument("--quality-config", metavar="YAML", help="settings of the 2.0 report (see docs/metrics.md)")
    s.add_argument("--privacy-report", metavar="FILE",
                   help="privacy_report.json of `relsynth privacy` for this release: scored in the privacy area")
    s.add_argument("--report", metavar="FILE", help="also write the scorecard and the score as Markdown")
    _score_args(s)
    s.add_argument("--holdout", metavar="LOC", help="real tables the model did not see, for TSTR/TRTS")
    s.add_argument("--quality-gate", action="store_true",
                   help="with --quality: exit 1 when an area of the 2.0 quality vector fails "
                        "(the default gate stays --fail-under until 3.0)")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("doctor", help="causes and spec fixes for a run's failures")
    s.add_argument("bundle", help="diagnostics bundle written by run or verify")
    s.add_argument("--spec", help="the spec to patch (default: the copy inside the bundle)")
    s.add_argument("--apply", action="store_true", help="write the fixed spec")
    s.add_argument("--out", help="where --apply writes the fixed spec (default: <spec>.fixed.yaml)")
    s.add_argument("--report", help="also write the report as Markdown")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("tune", help="run -> doctor -> apply until no fix remains")
    s.add_argument("spec", help="the YAML specification")
    s.add_argument("--rounds", type=int, default=3, help="largest number of run -> doctor -> apply rounds")
    s.add_argument("--out", help="where the best spec is written (default: <spec>.tuned.yaml)")
    s.add_argument("--bundle", help="also write the best round's diagnostics bundle")
    s.set_defaults(fn=cmd_tune)

    s = sub.add_parser("model", help="the data model as Markdown (Mermaid ER diagram) and JSON")
    s.add_argument("spec", help="the YAML specification")
    s.add_argument("--out", help="output path without extension (default: <spec>.model)")
    s.set_defaults(fn=cmd_model)

    s = sub.add_parser("export-model", help="the fitted Bayesian model as JSON, Markdown, PDF and Python")
    _spec_args(s)
    s.add_argument("--out", help="output folder (default: <spec>.model)")
    s.add_argument("--draws", type=int, default=5, help="posterior draws to export (draw m = dataset m of `run`)")
    s.add_argument("--formats", default="json,md,pdf,py", help="any of json, md, pdf, py")
    s.add_argument("--no-replica-check", action="store_true", help="skip scoring the standalone replica")
    s.add_argument("--stan", action="store_true", help="also check the posterior blocks with Stan (needs pystan)")
    s.set_defaults(fn=cmd_export_model)

    s = sub.add_parser("clone-schema", help="create the source's tables (keys, types, indexes) empty in a target")
    _loc_args(s, "source")
    _loc_args(s, "target")
    s.add_argument("--tables", nargs="*", help="only these tables (default: all)")
    s.add_argument("--replace", action="store_true", help="drop existing tables first")
    s.set_defaults(fn=cmd_clone_schema)

    s = sub.add_parser("profile", help="row, null and distinct counts computed in the source")
    _loc_args(s, "source")
    s.add_argument("--tables", nargs="*", help="only these tables (default: all)")
    s.add_argument("--top", type=int, default=0, help="also list the N most frequent values (shares data values)")
    s.add_argument("--output", help="write the profile as JSON")
    s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("ping", help="test a connection")
    _loc_args(s, "source")
    s.set_defaults(fn=cmd_ping)

    s = sub.add_parser("generators", help="installed generator plug-ins and their capabilities")
    s.add_argument("action", choices=["list", "show"], nargs="?", default="list")
    s.add_argument("name", nargs="?", help="generator name (for show)")
    s.set_defaults(fn=cmd_generators)

    s = sub.add_parser("compute", help="GPUs found and the device each kind of generator would get")
    s.add_argument("--preset", default="cpu", help="cpu | gpu-auto | gpu-single | gpu-multi | a preset of --file")
    s.add_argument("--file", default=None, help="a compute.yaml with more presets")
    s.set_defaults(fn=cmd_compute)

    s = sub.add_parser("version", help="versions of relsynth and its main dependencies")
    s.set_defaults(fn=cmd_version)

    from .textgen.cli import add_parser as _add_text_parser
    _add_text_parser(sub, _common)
    from .settings_cli import add_parser as _add_settings_parser
    _add_settings_parser(sub, _common)
    from .autotune.cli import add_parser as _add_autotune_parser
    _add_autotune_parser(sub, _common)
    from .ir.cli import add_parser as _add_ir_parser
    _add_ir_parser(sub, _common)
    from .governance.cli import add_parser as _add_gov_parser
    _add_gov_parser(sub, _common)
    from .documents.cli import add_parser as _add_docs_parser
    _add_docs_parser(sub, _common)
    from .agents.cli import add_parser as _add_agent_parser
    _add_agent_parser(sub, _common)

    for sp in sub.choices.values():
        _common(sp)
    return p


_URL = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>]+")


def _scrub(msg: str) -> str:
    """An error message with the password of every URL in it masked."""
    from .data import mask_url
    return _URL.sub(lambda m: mask_url(m.group(0)), msg)


def _configure_logging(level: str | None, as_json: bool) -> None:
    if level is None:
        level = "warning" if os.environ.get("RELSYNTH_QUIET") == "1" else "info"
    lg = logging.getLogger("relsynth")
    lg.setLevel(getattr(logging, level.upper()))
    if not any(getattr(h, "_relsynth", False) for h in lg.handlers):
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("[relsynth %(asctime)s] %(message)s", "%H:%M:%S"))
        h._relsynth = True
        lg.addHandler(h)
        lg.propagate = False


def main(argv=None) -> int:
    p = build_parser()
    try:
        a = p.parse_args(argv)
    except SystemExit as e:          # argparse: --help / --version exit 0, usage errors exit 2
        return int(e.code or 0)
    if getattr(a, "source_schema_alt", None) and not getattr(a, "source_schema", None):
        a.source_schema = a.source_schema_alt
    _configure_logging(a.log_level, a.json)
    out = _Out(a.json)
    out.put(command=a.cmd, version=__version__)
    try:
        code = a.fn(a, out)
    except KeyboardInterrupt:
        out.put(error="interrupted")
        out.flush(130)
        return 130
    except Exception as e:  # noqa: BLE001 - every failure becomes an exit code and one message
        code = exit_code_for(e)
        kind = "invalid spec" if isinstance(e, SpecError) else type(e).__name__
        msg = _scrub(str(e) if isinstance(e, (RelsynthError, SpecError)) else f"{type(e).__name__}: {e}")
        print(f"relsynth {a.cmd}: {kind if isinstance(e, SpecError) else 'error'}: {msg}", file=sys.stderr)
        if logging.getLogger("relsynth").isEnabledFor(logging.DEBUG):
            import traceback
            traceback.print_exc()
        out.put(error=msg, error_type=type(e).__name__)
        out.flush(code)
        return code
    out.flush(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
