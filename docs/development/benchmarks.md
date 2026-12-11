# Benchmark harness

One command runs every suite of a clean checkout and says whether anything got worse:

```bash
pip install -e ".[dev,bench]" datasketches
python -m bench all
```

`all` runs ruff, the unit and end-to-end tests, the live-server tests when
`RELSYNTH_TEST_PG_URL`, `RELSYNTH_TEST_MSSQL_URL` or `RELSYNTH_TEST_ORACLE_URL`
is set ([testing](../testing.md)), the databases of the PR and weekly tiers of the
benchmark matrix on their own seeds (`--tier` picks others), and the
statistical check suite (C00–C82 and the 2.x checks). It then compares the results with
`bench/baseline.json` and exits with 1 on a regression. The first run downloads
and builds the public databases (about 150 MB, 10 minutes); a full run takes
about 4 hours on 4 cores, most of it AdventureWorks (about 30 minutes per seed alone, 55 with five seeds in parallel; timings are in `bench/baseline.json`).

## Commands

| Command | What it does |
|---|---|
| `python -m bench list` | the datasets, their tier and whether each is available here |
| `python -m bench fetch [--tier ...]` | download (checked against pinned SHA-256 sums) or generate, and build the public databases |
| `python -m bench run [--tier pr,weekly \| --datasets ...] [--seeds 1,2,3] [--jobs 4] [--suites ...] [--no-fake \| --fake-only]` | synthesise and score; writes one history record |
| `python -m bench compare [RECORD ...] [--full [--tier ... [--hosted]]]` | a record (default: the newest in `bench/history/`), or the records of one run split over several jobs, against the baseline; `--full` with `--tier` requires only that tier's datasets |
| `python -m bench matrix --tier weekly` | the tier's CI jobs as JSON (bench.yml) |
| `python -m bench coverage [--check]` | the feature-by-dataset coverage list of `bench/README.md` |
| `python -m bench baseline RECORD...` | rebuild `bench/baseline.json` from history records |
| `python -m bench all` | everything above in order, then `compare --full` |

## The golden databases

| Dataset | Source | Checks |
|---|---|---|
| `chinook` | Chinook 1.4.5, SQLite (MIT) | scorecard, quality, determinism |
| `adventureworks` | AdventureWorks DW install script, built into SQLite (MIT) | scorecard, G1–G14, quality (5/3 null splits) |
| `contoso_sqlite` | Contoso V2 100k Parquet release plus the generator's DDL, built into SQLite (MIT) | scorecard, T1–T17, quality, privacy (customers) |
| `contoso_parquet` | the same release read as raw Parquet files | scorecard, T1–T17, quality |
| `berka` | Berka / PKDD'99 Czech bank (SyntheRela "financial": 8 tables, 1.08M rows), built into SQLite with SDV's keys | scorecard, F1–F16, quality, privacy (accounts) |
| `acs` | ACS PUMS 2019, NIST CRC national excerpt (27,253 people, 24 columns), built into SQLite | scorecard, A1–A14, quality, privacy with shadow models (people), determinism |
| `bi_corep_lr` | the maintainer's private EBA COREP extract | scorecard, B1–B8, quality |
| G7 matrix | 23 more datasets in the PR, weekly, monthly and local tiers ([bench/README.md](../../bench/README.md#the-benchmark-matrix-g7)) | scorecard, X0–X6, quality; privacy on Adult |
| `fake` | the statistical check suite (pytest -m science) | C00–C78, C600–C606 and the other science checks |

Berka and ACS were added on 2026-10-30 as the most complex databases of the
[dataset register](../datasets.md) that the harness can fetch: Berka is the
richest allowed SyntheRela database (a bridge table between clients and
accounts, two parents of the district table, a 1M-row transaction fact with a
time column, an `order` table whose name is an SQL keyword, derived and
aggregate rules) and ACS the register's reference privacy dataset (structural
missing values, a geography code, survey weights, sensitive income and
disability items). The G7 matrix (2026-11-13) added TPC-H and TPC-DS from
DuckDB's generators, MIMIC-IV demo, Synthea, Stack Exchange, RelBench rel-trial,
UCI sets, NYC TLC trips, Open Food Facts and a schema stress generator, in tiers
by cost; Chinook at scale 2 (`chinook_x2`) was dropped as over-tested (the scale
rule stays covered by C80 and the end-to-end tests). Downloads that the
development environment could not reach are pinned from their first download
on a GitHub-hosted runner.

The download URLs and checksums are in `bench/datasets.py`; licences and terms
are in the [dataset register](../datasets.md). Nothing downloaded is committed:
the cache is `bench/.cache` (or `RELSYNTH_BENCH_CACHE`). History records hold
only aggregates (scores, shares, counts), never rows.

bi/COREP is private. It runs only where `RELSYNTH_BENCH_BI_DIR` points to a
folder with `data/*.csv`, `spec.yaml` and `checks.py`; elsewhere it is reported
as skipped, which is not a regression. Its results, even the aggregates, never
enter the repository: a run writes them to `<RELSYNTH_BENCH_BI_DIR>/bench/history/`
under the same file name as the public record (which only notes that the
dataset ran), and `baseline` writes its baseline to
`<RELSYNTH_BENCH_BI_DIR>/bench/baseline.json`. `compare` merges both where they
are present.

Each 2.0 golden database runs with a frozen spec in `bench/specs/`: Chinook with the
example spec, the others with the unedited 1.0 `introspect` draft. A G7 dataset
runs with a spec written from its publisher's documentation where that documentation
describes its structure and rules, and drafts its spec at run time otherwise
(bench/README.md lists which). Freezing the
spec separates a change of the engine from a change of what `introspect`
proposes (a fresh Chinook draft adds a dependency AlbumId → MediaTypeId that
costs two checks); `introspect` itself is covered by the unit and end-to-end
tests.

## What a result is

Every real database is synthesised once per seed with `relsynth run` in a fresh
process and scored by relsynth's scorecard (one pass or fail per item) and by
its domain checks; then, each in a fresh process (`bench/assess.py`), the
suites that apply to the dataset (`--suites`, default all of them):

| Suite | What runs | Items in the record |
|---|---|---|
| `scorecard` | relsynth's 1.0 scorecard and the domain checks | `scorecard:<area>\|<metric>`, `domain:<check>` |
| `quality` | the calibrated 2.0 quality report (`relsynth.assess_quality`, targets from `benchmarks/targets.yaml`) | `quality:<check id>` (pass under the calibrated limit), `area:<fidelity\|utility\|integrity>` (the area rule of Prop. 111, exact), `goal:<metric>`, `metric:<value>` |
| `privacy` | `relsynth.privacy.assess` on a release fitted to 40% of the people, the split drawn with the run's seed (settings in `benchmarks/privacy.yaml`) | `privacy:<criterion>\|<attack>` (passes when the upper 95% bound is under the internal context's limit; per-person results are information only), `goal:privacy_internal`, `goal:privacy_<external context>_needs_dp`, `metric:privacy_<attack>`; ACS and Berka run it once more per other built-in generator (`cart`, `independent`; `privacy` in `bench/datasets.py` lists them), with the generator in each id: `privacy[cart]:<criterion>\|<attack>`, `goal:privacy_internal[cart]`, `metric:privacy_<attack>_cart` |
| `repro` | the same seed synthesised twice | `goal:deterministic` (identical files, exact) |

Every run also records its generation cost from the operating system
(`metric:cpu_seconds_per_million_rows`, `metric:peak_memory_mib`).

### Which goal each item covers

The goals are the roadmap's acceptance metrics ([acceptance metrics](../acceptance-metrics.md))
and the privacy criteria of the EDPB guidelines that T06 implements. Each is
covered by the cheapest item that decides it, on the datasets where it means
something:

| Goal | Item | Datasets |
|---|---|---|
| Referential integrity 100% | `goal:referential_integrity` (minimum `fk_integrity`), scorecard integrity items | all |
| Business rules preserved (>99%) | `goal:business_rule_preservation` (every hard rule within the real data's own violation rate), domain identities | all; Berka F1–F11 and ACS A1–A12 test rules the draft spec may miss |
| Distributions (95%+, calibrated) | `goal:distribution_match`, `area:fidelity`, `quality:` column, pair, 3-way, precision/recall checks | all |
| Cross-table structure | `quality:` fan-out, 2-hop fan-out, hop-trend and detection checks; `metric:cardinality_similarity_*`, `metric:k_hop_trend_*`, `metric:c2st_agg_accuracy_max` | multi-table databases |
| Utility gap (<5%) | `goal:utility_gap`, `area:utility`, `metric:utility_gap_max` | all with targets |
| Scale control | the quality report at another scale (C80); sizes from KB to 100 GB across the matrix | `fake`, matrix |
| Generation failures (<0.1%) | R3 (a run that errors) | all |
| Reproducibility | `goal:deterministic` | Chinook, ACS |
| Singling out, linkage, inference (EDPB) | `privacy:record_isolation\|*`, `privacy:linkage\|*`, `privacy:inference\|*` | ACS, Berka, Contoso |
| Attribute leakage of sensitive items | `privacy:inference\|attribute_*` (members minus non-members) | ACS (income decile, disabilities), Berka (loan status, balance), Contoso (spend) |
| Membership inference | `privacy:membership\|domias_*` everywhere privacy runs; shadow-model LiRA and classifier where a fit is cheap | ACS (shadows), Berka, Contoso |
| External releases need DP | `goal:privacy_partner_needs_dp`, `goal:privacy_public_needs_dp` (blocked without DP) | ACS, Berka, Contoso |
| Every built-in generator attacked (G5) | `privacy[cart]:*`, `privacy[independent]:*` and their goals | ACS, Berka |
| Quick check of every run (G5) | `metric:privacy_check_domias_auc`, `metric:privacy_check_closest_distance_auc` (tracked for R4) from the bundle's `privacy_check` | every database with a privacy unit of at least 50 people whose tables are loaded whole (not pushdown) |
| Detecting a leak at all | positive controls C600–C606 in the statistical suite | `fake` |
| Generation cost | `metric:cpu_seconds_per_million_rows`, `metric:peak_memory_mib` (notes only) | all |

AdventureWorks runs the quality report with 5/3 null splits (the default 20/10
take about an hour per seed) and no privacy suite (67 minutes per seed with
shadows in T06); Chinook has no privacy suite because its 59 customers are
below the small-population limit, where T06 showed that the attacks succeed
and only DP helps.

A domain check is judged only when it is an identity: the
real value is 0 or 1 (no duplicate, every row obeys the rule), and it passes
when the synthetic value is exactly the same. Other domain measures (a mean, a
KS distance) are recorded without a verdict. Each statistical check C00–C78 is
one pass or fail.

A history record (`bench/history/<time>-<commit>-<machine>.json`) stores the
suites that ran, and the
relsynth version, the commit and whether the tree was dirty, the machine (CPU,
Python, numpy, pandas, scipy), the seeds, and every check of every run with its
value.

## The regression rule

The baseline summarises the records of one commit over five seeds. For every
dataset it keeps the per-seed pass rate (passed / judged) and, for every check,
the seeds on which it failed. A new record regresses when

- **R1** a *calibrated* check fails: one that passed on every baseline seed (at
  least three; one for the deterministic statistical checks). An exact check
  (an identity, a scorecard item with limit 0, a statistical-suite check)
  regresses on any failing seed; a statistical scorecard item (a distance under
  a positive limit) only when it fails on more than half of the new seeds;
- **R2** the mean pass rate over the new seeds, on the checks the baseline
  has (a new kind of check counts once a baseline with it is built), falls below
  the baseline mean by
  more than the spread, max(2 × standard deviation of the baseline's per-seed
  rates, 1 / number of judged checks);
- **R3** a run errors, or (with `--full`) a dataset of the baseline did not run
  and was not skipped as unavailable;
- **R4** a tracked value (`metric:` items: SyntheRela summaries, area pass
  rates, the utility gap, attack values) moves the wrong way: its mean over the
  new seeds is worse than the baseline mean by more than
  max(0.02 × max(1, |baseline mean|), 2 × the baseline's standard deviation).
  This is the "benchmark regression flag" of the acceptance metrics; it catches
  a slow drift that no single pass or fail shows. Cost values depend on the
  machine and are only noted when they grow by more than 25%.

**Marginal misses are warnings.** A calibrated statistical check whose value misses its limit by at
most 5% of the limit (`regress.MARGIN`, the owner's rule of 2026-11-27) is listed under *Warnings* in
the comparison instead of as an R1 regression: a miss that small is within the variation of the draws
and of the machine. Exact checks (identities, limit 0), integrity items (`fk_integrity`, `tree_cycles`, goals) and privacy
checks (the attack suite and the scorecard's `dcr_ratio`, `exact_match_rate` and `text_rare_*`) are never marginal, and R4
keeps its own allowed drift.

**Accepted drift.** A dataset's `accepted` entries in `bench/datasets.py` (a regular expression over
check ids and the reason) list drift the owner accepted, such as the cost of a privacy setting in the
spec. A failed check that matches is logged with its reason during the run, and the comparison reports
it as a note instead of an R1 or R4 regression, until a baseline that holds it is built. AdventureWorks
accepts the DimProduct drift that its segment shrinkage causes.

A check that failed on some baseline seed is unstable: a borderline statistical
item that flips with the seed. It counts towards R2 but cannot trigger R1. The
rule is a heuristic chosen for this harness, not a test with a stated level:
two standard deviations would be a 95% band if per-seed rates were normal, and
the floor of one check stops a baseline whose seeds all agree from flagging
every single flip.

Results depend slightly on the machine. NumPy runs its loops on AVX-512 where
the CPU has it, which changes the last bits of floating-point results, and the
engine's draws follow them: GitHub's AVX2-only runners gave other synthetic
data than its AVX-512 ones for the same commit and seed (Adult singling-out
risk 0.0593 against 0.0286). `python -m bench` therefore pins NumPy to its
AVX2 code paths on x86-64 (`NPY_DISABLE_CPU_FEATURES`, set in
`bench/numerics.py` before NumPy loads and recorded under `machine.numerics`,
with the CPU model in the run log); `RELSYNTH_BENCH_NATIVE_SIMD=1` keeps the
CPU's own. OpenBLAS keeps its own kernel choice: forcing
`OPENBLAS_CORETYPE=Haswell` crashed runs natively on AMD EPYC 9V74 runners,
and it moved only a few compared values. Thread counts and library
versions still matter, so compare records from the same kind of
machine; the CI baseline and a laptop baseline can differ by an unstable check
or two. Five seeds cannot show that a statistical item never fails: of the
roughly 1,300 AdventureWorks items, a few pass five times by chance and then
fail on one seed of a GitHub runner (seen on main after the harness merged:
two items on one or two seeds each). The majority rule keeps these flips out
of R1 and lists them as notes, while a broken table, which fails on most
seeds, is still reported. A pull-request run of one seed keeps the
single-failure rule.

## In CI

- `ci.yml`, job `bench`, on every pull request: Chinook on five seeds,
  Contoso (Parquet) and Berka on seed 1, compared with the baseline (about 40
  minutes with the quality and privacy suites).
- `bench.yml`, on every push to main, weekly and on demand: every public
  database on five seeds and the statistical suite, one job per database in
  parallel, then one `compare --full` over all the records. The records are
  uploaded as artefacts.

## Generation failure counter

The acceptance metric `generation_failures` claims that fewer than 0.1% of runs fail
([acceptance-metrics.md](../acceptance-metrics.md)). `python -m bench failures RECORDS... [--ledger IN]
[--out OUT]` counts the generation runs of bench records into a ledger and prints the count, the failure
rate, its one-sided 95% Clopper-Pearson upper bound and whether the claim is supported (Prop. 1937).

- A generation run is one `relsynth run` of a dataset and seed. Runs whose dataset could not be built or
  whose spec could not be drafted never reach relsynth and are not counted; nor are the document sets.
- A run fails when relsynth writes no result, reports errors or exits with a code other than 0 or 1. That
  is stricter than the metric's engine errors (exit code 4): invalid specs (2), file errors (3), crashes and interrupted generations
  count too, and each failure is classed so the engine errors can be read on their own. A failed domain,
  schema or quality check after a successful run is a quality result, not a generation failure.
- The ledger counts trials: one per commit, dataset, seed and spec overrides. relsynth draws the same
  dataset again for the same seed, so a rerun is not a new trial (counting a record twice changes nothing),
  and a rerun that fails turns its trial into a failure.
- A record marks each generation when it starts, so a generation cut off by the job's time limit counts as
  an interrupted failure; a run cut off after its generation finished counts its generation's outcome.
- With no failures the bound is about 3/N, so the claim needs 2,995 runs without a failure; with failures
  it needs more (the summary says how many).
- The summary also counts the runs whose sampler removed more than 1% of a table's rows (the metric's
  second part).
- In CI the ledger carries forward from run to run: the `failure-ledger` job of `bench.yml`, on main only,
  downloads the `bench-failure-ledger` artifact of the latest earlier main run, adds the run's records and
  uploads it again (kept 90 days, so a bench run at least every 90 days keeps it). With no ledger left it
  starts again from the committed `bench/history/` records. The job summary shows the count and the bound.

## Changing the baseline

A change that improves results, or that changes them on purpose, updates the
baseline in the same pull request:

```bash
python -m bench run --label baseline          # all golden databases, five seeds
python -m bench baseline bench/history/<the new record>.json
git add bench/baseline.json bench/history/<the new record>.json
```

or let GitHub-hosted runners build it: dispatch `bench.yml` on the pull
request's branch with `rebuild_baseline` (and, to reuse the records of a run
that already finished, `records_from_run: <run id>`). Its `baseline` job copies
the records to `bench/history/`, builds `bench/baseline.json` and pushes a
signed-off commit to that branch; it never writes to main. The entries of the
datasets the run did not cover (another tier, or those left out by `only`) are
kept, so a dispatch with `only` rebuilds just those sets and the `pr` tier choice
rebuilds the PR tier's entries; `python -m bench baseline --replace` writes only
the records' datasets. A push made with the
workflow's token starts no other workflow, so push a further commit (or re-run
CI) before the pull request is reviewed.

A job runs for at most 6 hours, and three seeds of Synthea or MIMIC-IV with the
quality suite take longer. Dispatch one seed per run instead (`seeds: 1`, then 2
and 3; one run per tier runs at a time and one waits, so queue the next when the
previous starts). Each `rebuild_baseline` dispatch with `records_from_run` replaces
a dataset's entry with that run's seeds, so after the last one build the entry from
all the copied records together and commit it:

```bash
python -m bench baseline bench/history/<dataset>-<seed 1 record>.json \
    bench/history/<dataset>-<seed 2 record>.json bench/history/<dataset>-<seed 3 record>.json
```

The 2.4.0 baseline of Berka, StackExchange, Synthea and MIMIC-IV was built this
way from runs 48694482438, 48694295235 and 48707995066 (one seed each), TPC-DS
from run 48026014849 and the PR tier from run 48756220104. Before that, the baseline was built
on GitHub-hosted runners, one job per dataset: the weekly tier from bench run
43632194351, the PR tier from run 43668622863 (merged into it) and stress_m again
from run 43669219976 after its schema change (every code list now linked).

The pull request says why the numbers moved. A baseline built on a different
machine from the previous one says so in its description.

## Dependencies

The harness needs `py7zr` (the `bench` extra) to unpack the Contoso release.
py7zr is LGPL-2.1-or-later; it is a development tool and never a dependency of
the relsynth package ([licence check](../../tools/check_licenses.py)).
