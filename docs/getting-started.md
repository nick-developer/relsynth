# Getting started

relsynth 2.4 is an **alpha** release: the engine, the score and the images are complete and tested,
and we want your feedback before 3.0 (see [how to report an issue](reporting-issues.md) and the
[known limitations](known-limitations.md)). This page takes you from installation to your first
synthetic database and its report in about ten minutes, on a small sample database that ships with
relsynth. Then it points each kind of reader to the next page.

## 1. Install

You need Python 3.12 or newer, or Docker.

```shell
pip install relsynth                     # core: SQLite, CSV, Parquet
pip install "relsynth[postgres]"         # add the driver of your database (see the README's Install section)
relsynth --version
```

Or run the signed container image, which has every database driver (see [Running in Docker](docker.md)):

```shell
docker run --rm ghcr.io/nick-developer/relsynth:2.4.1 --version
```

## 2. The sample database

`examples/quickstart/shop.db` is a small SQLite music shop: 9 tables and 6,680 rows (customers, staff,
invoices and their lines, tracks, albums, genres, playlists), generated from a known model, so it
holds no real person. `spec.yaml` next to it is the specification that `relsynth introspect` drafted
from it, unedited. The examples are not part of the pip package: get them from the repository at the
release you installed (or the source archive on its GitHub release page), and work in a copy so the
checkout stays clean:

```shell
git clone --depth 1 --branch v2.4.1 https://github.com/nick-developer/relsynth.git
cd relsynth
```

```bash
cp -r examples/quickstart my-first-run
cd my-first-run
relsynth check spec.yaml --connect
```

```text
spec OK: 9 tables, 9 relationships, 1 rules
source: reachable (sqlite:////…/my-first-run/shop.db), 9 tables
```

On your own database, `relsynth introspect` writes the first spec for you (step 6).

## 3. Synthesise

```bash
relsynth run spec.yaml --target sqlite:synthetic.db --report scorecard.md
```

relsynth reads the source once, fits one Bayesian model of the whole schema, samples it, and writes
`synthetic.db` with the same tables, keys and types. It then scores the result and prints:

```text
scorecard: 107/110 checks passed (97.3%)
  FAIL playlist_track: support (playlist_id, track_id.album_id): novel_combination_rate = 0.8109 (limit 0.0099)
  …
quick score: 98.5/100, grade A
  fidelity 95.5  utility n/a  privacy 100  integrity 100
  Quick score 98.5 (A) is the weighted geometric mean of fidelity 95.5, privacy 100 and integrity 100, …
```

Every key resolves and the spec's rule holds (integrity 100). The three failed checks are about
which tracks sit on which playlist: the unedited draft spec does not say how playlists choose tracks,
so synthetic playlists mix albums and genres more freely than the source. `relsynth doctor` explains
each failure and the spec change that addresses it:

```bash
relsynth doctor diagnostics_bundle.json
```

## 4. Read the report

`scorecard.md` holds every check, the score and how it was derived. The score has four areas
(fidelity, utility, privacy, integrity), each from 0 to 100, an overall score and a grade from A to F.
[Reading the score and grade](reading-the-score.md) explains them for data scientists and privacy
officers; [metrics.md](metrics.md) has every formula.

`relsynth run` gives a quick score from its own checks. The calibrated report runs more checks
(utility included) and takes a minute on this database:

```bash
relsynth evaluate spec.yaml --synthetic sqlite:synthetic.db --quality quality.json --report evaluation.md
```

## 5. Check privacy

The quick score's privacy area only has the copy and distance checks. A privacy assessment attacks
the release person by person. Name the table that holds the people, then run the attacks:

```bash
printf 'unit: customer\n' > privacy.yaml
relsynth privacy spec.yaml --config privacy.yaml --out privacy --no-shadow
relsynth evaluate spec.yaml --synthetic sqlite:synthetic.db --privacy-report privacy/privacy_report.json
```

The report has one page per release context: `internal` is REVIEW here (200 people are too few for
the attacks to decide; a named reviewer signs it off), and `partner` and `public` are BLOCKED,
because a release outside the organisation needs [differential privacy](dp.md). Read
`privacy/privacy_report.html`, and keep `privacy/privacy_salt.key` private.

## 6. Your own data, by role

| You are | Next |
|---|---|
| **A database administrator** | Draft a spec from your database with a read-only account: `relsynth introspect --source "postgresql://reader@db/sales" --source-password-env PGPASSWORD --out spec.yaml`. relsynth only issues `SELECT` and reads the catalogue ([security](security.md)). Large tables are summarised inside the database ([pushdown](pushdown.md)); [connectors](connectors.md) lists every source and target. |
| **A data scientist** | The same steps in Python: `rs.run("spec.yaml")` writes to the spec's target and returns the tables (`.data`), the scorecard (`.report`) and the quick score (`.quick_score`) ([API](api.md)). Two sample notebooks, banking and healthcare, are in [examples/notebooks/](../examples/notebooks/README.md). Tune fidelity, detail and privacy through the spec and [settings](settings.md); compare generators with [generator selection](generators.md). |
| **A backend developer** | Run it in a pipeline with a quality gate (`--fail-under`, `--json`; [CI/CD](cicd.md)), in the [Docker image](docker.md), or as a [service](service/README.md) with an API, SSO and approvals. |
| **A privacy officer** | [Reading the score](reading-the-score.md), the [privacy report](privacy.md), [differential privacy](dp.md) and the [assurance case](assurance/README.md). |

The [user guide](user-guide.md) walks through the same sample database in more depth, with
`relsynth verify`, `relsynth export-model` and the doctor's fixes applied.
