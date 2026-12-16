# Running in Docker

Each release publishes two signed images on the GitHub Container Registry, for linux/amd64 and
linux/arm64, built from the same wheel as the PyPI package:

| Image | What it holds |
|---|---|
| `ghcr.io/nick-developer/relsynth:2.4.1` | the `relsynth` command line with the drivers of every supported relational database (PostgreSQL, SQL Server with ODBC Driver 18, Oracle, MySQL and MariaDB, SQLite, DuckDB), warehouse and lakehouse, and of MongoDB, Cosmos DB and DynamoDB; Couchbase and the `pymssql` alternative need their extras in an image built `FROM` it |
| `ghcr.io/nick-developer/relsynth-service:2.4.1` | the [service](service/README.md): API, web UI and worker |

`latest` points to the newest release. Pin a version, or better a digest, in anything automated.

The same images are on **Docker Hub**, in the `relsynth` repository: `X.Y.Z` and `latest` are the CLI,
`X.Y.Z-service` and `service` the service. They are copies by digest of the GHCR images (same bytes, same
SBOM and provenance), published after the package reaches PyPI and signed again for Docker Hub; verify them
with the identity `.github/workflows/dockerhub.yml` in place of `build-images.yml` below.

## Verify before you run

Every image is signed with cosign (keyless: the certificate names the repository's release workflow
at the release tag) and carries an SBOM and SLSA build provenance:

```shell
cosign verify --new-bundle-format=false ghcr.io/nick-developer/relsynth:2.4.1 \
  --certificate-identity-regexp '^https://github.com/nick-developer/relsynth/.github/workflows/build-images.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
gh attestation verify oci://ghcr.io/nick-developer/relsynth:2.4.1 --repo nick-developer/relsynth
```

`--new-bundle-format=false` makes cosign read the signature tag (`sha256-<digest>.sig`); without it cosign
looks only at the image's referrer bundles, finds the provenance attestation and reports no signature (cosign
may print that the flag is deprecated). Images up to 2.4.0 were signed as bundles: verify those without it.

## The command line

The image's entry point is `relsynth`, its working folder `/work`. Mount the folder that holds your
spec and where the output goes, and pass secrets as environment variables (never in the spec or on
the command line):

```shell
docker run --rm -v "$PWD:/work" --user "$(id -u):0" ghcr.io/nick-developer/relsynth:2.4.1 check spec.yaml
docker run --rm -v "$PWD:/work" --user "$(id -u):0" -e PGPASSWORD ghcr.io/nick-developer/relsynth:2.4.1 \
  run spec.yaml --target sqlite:synthetic.db --report scorecard.md
```

The getting-started sample runs the same way from a copy of `examples/quickstart`:

```shell
cp -r examples/quickstart my-first-run && cd my-first-run
docker run --rm -v "$PWD:/work" --user "$(id -u):0" ghcr.io/nick-developer/relsynth:2.4.1 \
  run spec.yaml --target sqlite:synthetic.db --report scorecard.md
```

`--user "$(id -u):0"` makes the files it writes yours. A database on the host is reached as
`host.docker.internal` (Docker Desktop) or with `--network host` (Linux).

**Hardened by default.** The images run as uid 10001 with group 0 and work under any other uid
with group 0 (OpenShift's restricted profile), need no Linux capability and no writable root
filesystem. Running them locked down changes nothing:

```shell
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$PWD:/work" --user "$(id -u):0" ghcr.io/nick-developer/relsynth:2.4.1 run spec.yaml --target sqlite:synthetic.db
```

The final layers hold no compiler, `curl`, `gpg`, `pip` or package cache, and no shell tools: `bash`, `apt`, `perl`, the core utilities and the other Debian tools a Python program never runs are removed in the last build step, which carries most of a Debian base's open CVEs away (see [security.md](security.md#containers)). Use `docker cp` or an ephemeral debug container to inspect one, not `docker exec ... bash`. Debian security updates
are applied at build time, and a release is stopped before publishing if Trivy finds a HIGH or
CRITICAL vulnerability that has a fix (see [security.md](security.md#containers)).

## The service

The service image listens on port 8080, keeps its data in `/var/lib/relsynth` (mount a volume) and
has a health check (`/healthz`). It refuses to start without an identity provider: use the docker
compose file in `deploy/compose` (with Keycloak) for one machine, or the Helm chart for Kubernetes
and OpenShift, as [service/deployment.md](service/deployment.md) describes. With the
chart, set `image.repository: ghcr.io/nick-developer/relsynth-service` (the tag defaults to the
chart's version).

## Building the images yourself

```shell
docker build -t relsynth:dev .
docker build -f deploy/docker/Dockerfile.service -t relsynth-service:dev .
```

A local build makes the wheel from your checkout; the release builds install the wheel published on PyPI.
The container tests (`tests/container`, run by `.github/workflows/docker.yml`) take any image:
`RELSYNTH_IMAGE=relsynth:dev pytest tests/container`.
