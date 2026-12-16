# Security

relsynth reads production databases and writes data that is meant to be shared. This page states what it protects, against what, and how each protection is tested.

## Threat model

| Asset | Threat | Protection |
|---|---|---|
| Database credentials | Leaked through spec files, logs, error messages, CI output, diagnostics bundles, process lists | Credentials come from the environment, and every output masks them (see below) |
| Source data | Synthetic rows that copy real ones; rare values that identify a person; bundles that carry rows | Bayesian synthesis (no row is copied), memorisation guards for text, privacy attacks per person ([privacy.md](privacy.md)), optional differential privacy ([dp.md](dp.md)), and aggregate-only bundles |
| The machine running relsynth | A malicious spec (YAML tricks, rule expressions, regexes) or a malicious file name | Safe YAML loading, a sandboxed expression language, regex vetting, and confined paths |
| The target database | SQL injection through table or column names or values | SQLAlchemy Core with quoted identifiers and bound values everywhere |
| The host or cluster running the images | A compromised or vulnerable container: root in the container, writable system files, extra capabilities, known-vulnerable packages, tampered or substituted images | Non-root images that run read-only with every capability dropped, no build tools, no pip and no shell tools or apt, a vulnerability gate, and signed images with SBOM and provenance (see [Containers](#containers)) |
| Data held by worker processes | Rows or credentials reaching processes or machines that should not hold them | Forked workers on the same machine share the driver's memory and send back only results; models pickled for other processes or machines carry no source or target location (see [Credentials](#credentials)) |
| The source database | Accidental writes, or heavy load | relsynth never writes to a source (as long as the run's target is not the source itself): it issues `SELECT` queries, read-only schema reflection (SQLite `PRAGMA`s, MySQL `SHOW`) and per-connection session settings (SQLite `PRAGMA foreign_keys=ON`, MySQL `SET time_zone`); pushdown reads are aggregate queries, a seeded sample and the first row of each order or running-balance group |

## Credentials

- **No passwords on the command line.** Locations take `--source-password-env VAR` or `--source-url-env VAR` (and the `--target-...` equivalents). In a spec, `password_env` and `url_env` name environment variables.
- **Masked everywhere.** `mask_url` replaces:
  - the password in `user:password@host`;
  - query parameters whose name contains password, pwd, secret, token, api key or credential (`sslpassword`, `auth_token`, ...);
  - `PWD=` inside `odbc_connect`.

  It is applied to every error message the CLI prints (`_scrub`), the JSON output, saved specs, diagnostics bundles (again when they are written, whoever built them), exported models and `ping` results. Keys named like secrets (`password`, `token`, ...) in a source or target section are written as `***`.
- **Saved specs are safe to commit.** `introspect`, `doctor --apply`, `tune` and `Spec.save` write the URL with `***` and add `url_env: RELSYNTH_SOURCE_URL`, so the run reads the real URL from the environment.
- **Workers of other processes and machines get no source or target locations.** The partitioned runtime pickles the fitted model for workers in other processes and machines (spawned `process` workers, and a broadcast to every executor of a `spark` cluster, which may spill it to their local disks). Before it is pickled, the source and target sections of every spec the model holds are reduced to their kind, so no source or target URL, file path or secret name is sent. Forked `process` workers (Linux) share the driver's memory, spec included, and the `local` executor keeps the model as it is. The fitted model itself is sent: it holds source rows where the model keeps them (copy tables, reference frames, the prepared tables), so run `spark` only on a cluster trusted with the source data.
- **CI.** Pass secrets as masked CI variables (see [cicd.md](cicd.md)), and use read-only database accounts for sources.

Tests: `test_mask_url` (six URL forms), `test_scrub_masks_urls_inside_messages`, `test_spec_urls_masked_everywhere`, `test_bundle_holds_no_password`, `test_failed_connection_logs_no_password`, `test_saved_spec_moves_password_to_environment`, `test_connection_errors_exit_3_and_mask_passwords`, `test_save_masks_passwords`, and `test_workers_get_no_source_or_target_location`.

## SQL

- Tables are reflected by name and every statement is built with SQLAlchemy Core. Identifiers are quoted by the dialect, and values are bound parameters.
- The only literals inlined into SQL are integers relsynth computes itself (the sample seed and hash range). On SQL Server the hash algorithm name is inlined too, because `HASHBYTES` does not accept it as a parameter.
- Rule expressions are never translated into SQL text; they are evaluated in Python on loaded rows.

Tests: `test_hostile_table_and_column_names_are_quoted` (SQLite) and `test_hostile_identifiers_on_server` (PostgreSQL, SQL Server, Oracle, MySQL, MariaDB). Both use names such as `x"; DROP TABLE keep; --` and `v'); DELETE FROM keep; --`, read, write, sample and compute statistics on them, and check that the other tables are untouched.

## Specifications

A spec is configuration that may come from someone else, so relsynth treats it as untrusted input.

- **YAML** is read with a safe loader that also refuses anchors and aliases. Python tags (`!!python/object`) cannot construct objects, and an alias bomb (a few lines that expand to billions of nodes) is refused before it expands.
- **Rule expressions** are parsed with Python's `ast` module and evaluated by relsynth's own interpreter, never by `eval`:
  - the allowed node types are constants, column names, `fk.column` paths, arithmetic, comparisons, `and`/`or`/`not`, `in` with constant lists, and calls to a fixed list of functions;
  - attribute access, subscripts, lambdas, comprehensions, f-strings, assignment expressions and keyword arguments are refused;
  - expressions longer than 10,000 characters or nested more than 100 levels are refused.
- **Regular expressions** in rules (`regex_match`, `regex_replace`) are vetted before use. Patterns that can backtrack catastrophically are refused, such as nested repetition `(a+)+` or repeated alternatives that can match the same text `(a|aa)+`, and so are patterns longer than 500 characters.
- **Strict validation.** Unknown keys are errors (with a "did you mean" suggestion), so a misspelt privacy setting cannot silently turn a protection off.

Tests: `test_yaml_aliases_are_refused`, `test_yaml_python_tags_are_refused`, `test_spec_cannot_construct_python_objects`, `test_rule_expressions_are_sandboxed` (10 attack forms), `test_expression_size_and_depth_limits`, `test_catastrophic_regexes_are_refused` (5 patterns) and `test_ordinary_regexes_are_accepted`.

## Files

A table name becomes a file name in folder sources and targets, so it must be a plain name:
- `..`, `.`, empty names, `/`, `\`, NUL and absolute paths are refused;
- so is any name whose file resolves outside the folder, through a symbolic link for example.

Tests: `test_inside_refuses_non_plain_names`, `test_symlinked_table_cannot_escape` and `test_file_table_names_cannot_escape_the_folder`.

A spec saved through the service comes from a tenant, so it may not point the service at its own files: top-level keys starting with `_`, a non-null `synthesis.settings_file` other than a built-in `preset:NAME`, and a non-null `synthesis.compute.file` are refused when the spec is saved and again when a job runs.

Tests: `test_spec_cannot_name_service_files` (6 forms).

## Data protection

- **Nothing is copied.** Synthetic rows are drawn from a fitted model; only tables declared `mode: copy` (a calendar, a code list) are copied. Key values are generated in the source's format, so a synthetic key that equals a real key does not carry that real row's data. `test_synthetic_rows_are_not_copies` checks that fewer than 5% of synthetic rows match a real row on their high-cardinality attributes.
- **Copy guards run by default.** They catch gross copying; they are not a privacy measurement (see [privacy.md](privacy.md#relation-to-the-existing-guards)).
  - For each table, the distance from synthetic rows to their closest real row (in rank-normal-score and one-hot space) is compared with the distance from real rows to their closest other real row (leave-one-out). The check fails when the 5th percentile of the first is below half that of the second, or when synthetic rows equal real rows more often than real rows equal each other.
  - Text outputs that reproduce rare source content are rejected (below).
  - `--no-privacy` turns the checks off, and the bundle records that.
- **Memorisation guards.**
  - Text uses only tokens that occur in at least `min_token_rows` distinct source rows.
  - A text output is rejected when it contains a run of tokens, or equals a whole text, that occurs in fewer than `min_token_rows` source rows.
  - E-mail addresses and long digit runs are replaced by typed placeholders before training.
  - Rare columns are kept independent.
- **Aggregate-only outputs.**
  - Diagnostics bundles, `verify` reports and `profile` output hold counts and statistics, not rows.
  - Frequent values appear only with an explicit `profile --top N`.
  - Counts below 5 are suppressed in what a bundle reports about category levels.
- **Pushdown.** Of a pushed fact, relsynth keeps aggregates, a seeded Bernoulli sample of about `sample_rows` rows (it can be larger, up to every row, and is the whole table when the table has no more rows than `sample_rows`) and, for order headers and running balances, the first row of each group (every row, projected to the header columns, when each group has one row). Database servers and DuckDB pick the sample by a seeded hash of each row; a file source on the pandas engine draws it at random while streaming every row, so reordering the file changes it. On the pandas engine, statistics also load and keep whole columns of the fact, which stay in memory with the fitted model.
- **Differential privacy is optional.** Without it, protection is measured, not guaranteed: `relsynth privacy` attacks the release per person ([privacy.md](privacy.md)). With `--epsilon`, a run has a user-level (ε, δ) guarantee ([dp.md](dp.md)). Under the governance policy, a release outside the organisation is refused without DP ([governance/guide.md](governance/guide.md)). Use `mode: copy` only for tables that are public anyway.

## Supply chain and code

- The core package depends on seven well-known libraries (numpy, pandas, scipy, SQLAlchemy, PyYAML, DuckDB and its SQLAlchemy dialect) and the database driver you choose; every other dependency comes with an extra you install. Versions have lower bounds only, so you can patch them yourself.
- CI runs on every change:
  - `ruff` with the `S` rule set (the flake8-bandit security rules);
  - `bandit` over `src/`;
  - `pip-audit` over the installed dependencies.

  Every suppressed finding is annotated in the code with its test ID and a reason, for example `# nosec B608` where a query is built with SQLAlchemy and not by string formatting.
- The package and the CLI connect only to the databases, warehouses and storage you name, and send no telemetry. The service also contacts the OIDC identity provider and the Vault server you configure, and exports traces only when you turn on OpenTelemetry (`relsynth[service-otel]`) and give it an endpoint.
- `subprocess` runs fixed argument lists, never a shell, in four places: `pdflatex` (when present) for the exported model's PDF, the OPA binary when the policy engine is `opa`, the GPU listing commands of `relsynth compute`, and the service worker's job runner.

## Containers

The CLI image (`ghcr.io/nick-developer/relsynth`, from `Dockerfile`) and the service image (`ghcr.io/nick-developer/relsynth-service`, from `deploy/docker/Dockerfile.service`) are built so that a restricted platform can run them unchanged:

- **Unprivileged.** Both run as uid 10001 with group 0, and work under any other uid with group 0 (OpenShift's restricted profile). They need no Linux capability (`--cap-drop ALL`) and run with `no-new-privileges`.
- **Read-only root filesystem.** The CLI writes only to the folders you mount and to `/tmp`; the service only to `/var/lib/relsynth` (a volume) and `/tmp`.
- **Nothing to build or install with, and no shell tools.** The final layers hold no compiler, `curl`, `gpg`, `pip` or package cache, and no copy of the installed wheels. The last build step (`deploy/docker/harden.sh`) removes the Debian packages a Python program never runs: `apt`, `bash`, `perl`, util-linux, ncurses, systemd's libraries, `gzip`, `tar` and the core utilities. Most open CVEs of a slim Debian base sit in those packages. The step then checks that every native library left (the interpreter, every compiled module, the ODBC driver) resolves, and fails the build if one does not. The dpkg status file is kept, so scanners still list every package that remains. Only `sh` (dash) is left, so inspect a running container with `docker cp` or an ephemeral debug container, not `docker exec ... bash`. An image built `FROM` one of them needs its own base stage to install packages.
- **Patched.** Debian security updates published after the pinned base image are applied at build time. Trivy scans both images on every pull request that touches them, every week, and in the release workflow; any HIGH or CRITICAL finding that has a fixed version fails the job and stops that image's release before it is pushed (the pull-request job also lists the HIGH and CRITICAL findings that have no fix yet) (each image has its own gate and scans every published platform, linux/amd64 and linux/arm64; PyPI publishing waits for both images).
- **Verifiable.** Release images are built for linux/amd64 and linux/arm64 from the same wheel that is published on PyPI, pushed with BuildKit's SBOM and SLSA provenance attestations, signed with cosign (keyless, the certificate names `build-images.yml` at the release tag), verified with cosign in the same job, and recorded as GitHub artifact attestations. The signature is stored as cosign's `sha256-<digest>.sig` tag, not as an OCI referrer, which a registry may list only some time after the push; verify it with `--new-bundle-format=false`, because the image's GitHub provenance attestation is a referrer bundle and cosign would otherwise look only there. The image is pushed by digest; the version and `latest` tags move to it only after the signature is verified, so a failed signing leaves the previous release's tags in place. The release dry run signs and verifies against a registry inside the job.

  ```bash
  cosign verify --new-bundle-format=false ghcr.io/nick-developer/relsynth:X.Y.Z \
    --certificate-identity-regexp '^https://github.com/nick-developer/relsynth/.github/workflows/build-images.yml@refs/tags/v' \
    --certificate-oidc-issuer https://token.actions.githubusercontent.com
  ```
- **The same bytes on Docker Hub.** After the PyPI upload, `dockerhub.yml` verifies each GHCR image's signature (`build-images.yml` at the release tag), copies it to Docker Hub by digest with its SBOM and provenance (no rebuild, so the digest is the same), signs and verifies the copy with cosign (the certificate names `dockerhub.yml` at the release tag; on Docker Hub the signature is stored as cosign's `sha256-<digest>.sig` tag rather than an OCI referrer, which Docker Hub did not list right after the push), records a GitHub artifact attestation, and runs the pulled image with no network, no capabilities and a read-only root before moving the `latest` or `service` tag. The Docker Hub token is a repository secret used only in that workflow's `dockerhub` environment and never reaches a command line.
- **The service refuses to start unauthenticated.** Its default authentication is OIDC; without an issuer it exits. Development authentication needs two explicit settings (`RELSYNTH_SVC_AUTH_MODE=dev` and `RELSYNTH_SVC_ALLOW_DEV_AUTH=true`).

Tests (`tests/container`, run by `.github/workflows/docker.yml` on the built images): the end-to-end CLI suite and every command's `--help` run inside the CLI image under a host uid with group 0, read-only, with no capabilities; SQLite, CSV, Parquet and PostgreSQL sources; `test_runs_as_uid_10001_group_0_with_a_read_only_root`, `test_no_new_privileges_and_no_capabilities`, `test_labels_and_no_build_tools_or_caches`; for the service `test_starts_hardened_under_an_arbitrary_uid_and_becomes_healthy`, `test_api_requires_authentication`, `test_root_filesystem_is_read_only_and_data_dir_writable` and `test_refuses_to_start_without_an_identity_provider`.

## Reporting a vulnerability

Report security issues privately to the maintainers of your installation rather than in a public issue tracker. Include the version (`relsynth version`) and a minimal spec that reproduces the issue, with credentials removed.
