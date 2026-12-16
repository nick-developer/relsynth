# relsynth: privacy-first synthetic data for whole relational databases

**relsynth** reads a relational database, a cloud warehouse, a lakehouse table or a folder of CSV or Parquet files, finds its tables, keys, links and business rules, fits one Bayesian model of the whole schema, and writes a **synthetic database with the same structure**. Every primary and foreign key resolves, every declared rule holds, and the statistics follow the source. Rows are drawn from the model; only tables you declare `mode: copy` (public reference data such as country codes) are copied. It is the open-source Python package [`relsynth` on PyPI](https://pypi.org/project/relsynth/) (Apache-2.0), packaged here as two hardened, signed images.

> **Alpha.** relsynth @VERSION@ is an Alpha release. It is tested on 20 benchmark datasets, but settings and draws may still change between 2.x releases. Read the [known limitations](https://github.com/nick-developer/relsynth/blob/main/docs/known-limitations.md) and report problems on [GitHub](https://github.com/nick-developer/relsynth/issues) (never attach rows or values from your data).

## Tags

| Tag | Image |
|---|---|
| `@VERSION@`, `latest` | the `relsynth` command line with the drivers of every supported relational database, warehouse and lakehouse, and of MongoDB, Cosmos DB and DynamoDB |
| `@VERSION@-service`, `service` | the relsynth service: REST API, web UI and job worker, with single sign-on |

Both are built for **linux/amd64** and **linux/arm64** from the same wheel as the PyPI release. `latest` and `service` move to each new release: pin a version, or better a digest, in anything automated. The same images are on the GitHub Container Registry as `ghcr.io/nick-developer/relsynth` and `ghcr.io/nick-developer/relsynth-service`.

## What it does

- **Whole databases, not single tables.** Star and snowflake schemas, operational schemas, self-referencing hierarchies, order headers with lines, bridges, slowly changing dimensions, time-stamped facts, event sequences and free text.
- **Structure and rules kept.** Same columns and types; unique primary keys, resolving foreign keys, composite and unique keys, and business rules such as `amount = unit_price * quantity` or `ship_date >= order_date` on every row.
- **Bayesian statistics.** A Bayesian Gaussian copula per table over mixed types, latent segments across tables, fitted laws for counts and participation. Each synthetic database is one draw from the posterior predictive distribution; you set the scale per table (`--scale 0.1` for test data, `--scale 10` for load tests).
- **Privacy by default.** Rows are drawn from a fitted model; only tables declared `mode: copy` are copied. Every run ends with a quick membership check; `relsynth privacy` runs membership, attribute inference, singling-out and linkability attacks per person. **Differential privacy** (`--epsilon`) gives a user-level (epsilon, delta) guarantee, with a privacy budget ledger, signed run manifests and approvals for governance.
- **A score you can read.** A 0-100 score per area (fidelity, utility, privacy, integrity) and an A-F grade with privacy and integrity gates, each number explained.
- **Fast.** Parallel fit and sample on every core, in-database pushdown for tables larger than memory, partitioned generation.
- **Sources and targets.** PostgreSQL, SQL Server, Oracle, MySQL, MariaDB, SQLite, DuckDB, Databricks SQL, Microsoft Fabric, Snowflake, BigQuery, Apache Iceberg, Delta Lake, CSV and Parquet; document databases (MongoDB, Cosmos DB, DynamoDB, Couchbase) with `relsynth docs`.

Typical uses: realistic **test and development databases**, copies of production data for analytics, **AI and machine-learning training data**, load tests and demos. Whether a synthetic database may be shared is decided by your privacy assessment and release policy: `relsynth privacy` measures the risk of a release against the attacks it runs, and only differential privacy (`--epsilon`) gives a formal guarantee.

## Quick start

```shell
docker pull @IMAGE@:@VERSION@

# draft a spec from a PostgreSQL database (the password comes from the environment, never the command line)
docker run --rm -v "$PWD:/work" --user "$(id -u):0" -e PGPASSWORD \
  @IMAGE@:@VERSION@ introspect --source "postgresql://analyst@host.docker.internal/sales" \
  --source-password-env PGPASSWORD --out spec.yaml

# synthesise, with a scorecard
docker run --rm -v "$PWD:/work" --user "$(id -u):0" -e PGPASSWORD \
  @IMAGE@:@VERSION@ run spec.yaml --target sqlite:synthetic.db --report scorecard.md
```

The entry point is `relsynth` and the working folder is `/work`. `--user "$(id -u):0"` makes the files it writes yours. Reach a database on the host as `host.docker.internal` (Docker Desktop) or with `--network host` (Linux). A first run on a bundled sample database is in [getting started](https://github.com/nick-developer/relsynth/blob/main/docs/getting-started.md).

The service image listens on port 8080, keeps its data in `/var/lib/relsynth` and has a `/healthz` health check. It refuses to start without an identity provider: use the Compose file (with Keycloak) or the Helm chart as the [deployment guide](https://github.com/nick-developer/relsynth/blob/main/docs/service/deployment.md) describes.

## Security

- **Signed and attested.** Each image is signed with cosign (keyless) and carries an SBOM and SLSA build provenance. Verify before you run:

  ```shell
  cosign verify --new-bundle-format=false @IMAGE@:@VERSION@ \
    --certificate-identity-regexp '^https://github.com/nick-developer/relsynth/.github/workflows/dockerhub.yml@refs/tags/v' \
    --certificate-oidc-issuer https://token.actions.githubusercontent.com
  docker buildx imagetools inspect @IMAGE@:@VERSION@ --format '{{ json .SBOM }}'
  ```

  The digest on Docker Hub equals the digest on GHCR, so `gh attestation verify oci://@IMAGE@:@VERSION@ --repo nick-developer/relsynth` checks the same image.
- **Scanned.** A release stops before publishing if Trivy finds a HIGH or CRITICAL vulnerability that has a fix.
- **Hardened.** Non-root (uid 10001, group 0; any uid with group 0 works, as on OpenShift), no Linux capabilities needed, read-only root filesystem supported, no compiler, `curl`, `gpg`, `pip`, package cache, `bash`, `apt` or core utilities in the final image (Debian 13 base, with the OS tools a Python program never runs removed):

  ```shell
  docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
    -v "$PWD:/work" --user "$(id -u):0" @IMAGE@:@VERSION@ run spec.yaml --target sqlite:synthetic.db
  ```

- **Secrets stay out.** Pass passwords as environment variables, never in the spec or on the command line; relsynth masks secrets in its own output.

## Documentation and support

- [README](https://github.com/nick-developer/relsynth#readme), [Docker guide](https://github.com/nick-developer/relsynth/blob/main/docs/docker.md), [user guide](https://github.com/nick-developer/relsynth/blob/main/docs/user-guide.md), [reading the score](https://github.com/nick-developer/relsynth/blob/main/docs/reading-the-score.md), [privacy](https://github.com/nick-developer/relsynth/blob/main/docs/privacy.md)
- Method: [theory](https://github.com/nick-developer/relsynth/blob/main/docs/theory.md) and numbered propositions with [proofs](https://github.com/nick-developer/relsynth/blob/main/docs/proofs/relsynth-proofs.pdf)
- Issues: [GitHub issues](https://github.com/nick-developer/relsynth/issues); security problems: [private report](https://github.com/nick-developer/relsynth/security/policy)
- Changelog: [CHANGELOG.md](https://github.com/nick-developer/relsynth/blob/main/CHANGELOG.md)

License: Apache-2.0. Python package: `pip install relsynth`.

**Keywords:** synthetic data, synthetic database, relational database, test data generation, data privacy, differential privacy, privacy-preserving data, data anonymization alternative, GDPR, Bayesian statistics, Gaussian copula, generative model, AI training data, machine learning, PostgreSQL, SQL Server, Oracle, MySQL, Snowflake, Databricks, BigQuery, data warehouse, lakehouse, Python CLI.
