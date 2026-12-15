# Known limitations of the 2.4 alpha

relsynth 2.4 was triaged on the twenty datasets of its benchmark (`bench/baseline.json`): every
failing check was fixed in the spec, fixed in the engine for its whole class of data, or explained.
This page lists what is still open, how it shows, and what you can do about it today. Tell us what
else you find: [reporting an issue](reporting-issues.md).

## Fidelity

| Limitation | Where it shows | What to do |
|---|---|---|
| **Date columns with few distinct values are drawn as continuous dates.** A date column that holds only a handful of dates (a product's start and end of sale, version dates) is modelled like any date, so synthetic rows can carry dates between the source values and date pairs the source never combines. | AdventureWorks `DimProduct.StartDate`/`EndDate` (`join_ks` 0.15-0.24 against 0.06-0.15 before 2.4; 4 real combinations). | Declare the column `type: categorical` in the spec: the dates are then drawn from the source's own values (written as text, as SQLite stores dates), or a check rule for the pairs that must hold. A generic option for low-cardinality dates is planned after the alpha. |
| **Rare partners of a link that is almost always empty are under-generated.** When a fact's second key is null on nearly every row (99.9%), the few rows with a partner come out at 0-9 per run instead of the source's 18. | StackExchange votes that carry a user (bounty votes). | Model such rows as their own table, or accept the noise on a few rows. |
| **Coarse statistics on very small tables move in steps.** A Kolmogorov-Smirnov statistic over ten parent rows can only take steps of 0.1, so a single rank flip fails a check. | Synthea `medications.PAYER` over 10 payers (`cardinality_similarity_min` 0.40 against 0.50); StackExchange `PostLinks.LinkTypeId` utility on a small table (fails on 3 of 6 seeds against 1 of 6 under the 2.3 draws). | Read such checks with their seed spread (the bench compares over several seeds); they do not indicate a broken relationship. |
| **Playlist-like link tables without reference parents mix more freely than the source.** A link table whose anchor has no parents to stratify by draws combinations of its reference keys that the source never has. | The getting-started sample (`playlist_track`: 3 of 110 checks). | `relsynth doctor` explains it; write the business rule as a check rule on the keys. |

## Privacy

| Limitation | Where it shows | What to do |
|---|---|---|
| **Some attacks have too little power on small populations.** With few people (hundreds, or few records per shadow model) an attack's confidence interval contains its limit, and the result is REVIEW or a FAIL that an independent reference generator also gets. | ACS shadow-model membership AUCs; Berka `loan.status` inference (682 loans). | Treat REVIEW as "undecided": a named reviewer signs it off, and a release outside the organisation uses [differential privacy](dp.md) whatever the attacks say. |
| **The quick score's privacy area is not a privacy assessment.** It holds copy and distance checks and the quick membership check only. | Every `relsynth run` without a privacy report. | Run `relsynth privacy` and pass its report to `relsynth evaluate --privacy-report` ([reading the score](reading-the-score.md)). |

## Speed and scale

| Limitation | Where it shows | What to do |
|---|---|---|
| **The attribute fit of some large entity tables is serial.** Its Gibbs sweep runs on one core, so more workers do not help it. | AdventureWorks synthesis: 516-781 s on a GitHub runner against a 7-minute target (TPC-H SF1, MIMIC and the CLI met their targets). | Install `relsynth[speed]` (numba kernels; already in the images) and set one BLAS thread. |
| **Generator trials are slow on large databases.** `generator_selection: trial` fits every candidate generator. | TPC-H, TPC-DS, MIMIC, Synthea and the large stress schema did not finish five candidates in a 6-hour CI job. | Use `mode: auto` (rules, no trials) or trial on a sample of the source. |
| **Scale beyond a single machine is not part of this release's tests.** | The 100 GB and 1 TB scale work is planned after the alpha. | Use in-database pushdown ([pushdown.md](pushdown.md)) and the partitioned runtime ([runtime.md](runtime.md)). |

## Other

- The CLI image is large (about 2.3 GB on disk, 400 MiB to download) because it carries every
  database driver; install the package with only the extras you need for a smaller footprint.
- Both images carry Debian 13's SQLite library (3.46.1), which Python's `sqlite3` module needs. Trivy lists
  three HIGH CVEs in it with no Debian fix yet: two in FTS5, which a crafted SQLite database can reach, and
  one in the session extension, which Python does not use. Read SQLite files only from sources you trust.
  The next image build after Debian ships a fix picks it up, since security updates are applied at build time.
- The [Limitations](../README.md#limitations) section of the README lists the long-standing ones:
  differential privacy utility, graph stores, document collections, text and the live warehouse
  tests.
