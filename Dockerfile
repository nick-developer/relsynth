# relsynth with every database driver, for CI/CD jobs and scheduled runs.
#
#   docker build -t relsynth:2.4.1 .
#   docker run --rm -v "$PWD:/work" -e PGPASSWORD relsynth:2.4.1 run /work/spec.yaml --json
#
# The image runs as an unprivileged user (uid 10001, group 0, so it also runs under an arbitrary
# uid as on OpenShift), needs no writable root filesystem (mount the folder with the spec and any
# CSV / Parquet files at /work; add a tmpfs at /tmp for --read-only), and holds no compiler, pip
# cache or build tool. Credentials come from environment variables.
#
# The release images are built from the same wheel that is published on PyPI (the release
# workflow passes it as a build context):
#
#   docker buildx build --build-context release-wheel=dist/ --build-arg WHEEL=release-wheel .
#
# Without that the wheel is built from this checkout. The base image is pinned by the digest of
# its multi-arch index (Dependabot's docker updates move the digest and the tag together); Debian
# security updates published since that digest are applied at build time.
ARG WHEEL=source-wheel

FROM python:3.14-slim-trixie@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e AS base

FROM base AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install --no-cache-dir build==1.2.2 && python -m build --wheel --outdir /dist

# the wheel at the root of a stage, as in a release-wheel build context
FROM scratch AS source-wheel
COPY --from=build /dist/ /

FROM ${WHEEL} AS wheel

FROM base
ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="relsynth" \
      org.opencontainers.image.description="relsynth CLI: privacy-first Bayesian synthetic data for whole relational databases, with keys, business rules and statistics kept; drivers for PostgreSQL, SQL Server, Oracle, MySQL, MariaDB, SQLite, DuckDB, cloud warehouses, Iceberg, Delta, CSV and Parquet; quality score, privacy attacks and optional differential privacy" \
      org.opencontainers.image.vendor="relsynth project" \
      org.opencontainers.image.source="https://github.com/nick-developer/relsynth" \
      org.opencontainers.image.url="https://github.com/nick-developer/relsynth" \
      org.opencontainers.image.documentation="https://github.com/nick-developer/relsynth/blob/main/docs/docker.md" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
ARG DEBIAN_FRONTEND=noninteractive
# Microsoft's package signing key for repositories created since 2025 (Debian 13 among them) is used only if
# its fingerprint is this one (published by Microsoft in https://packages.microsoft.com/keys/README)
ARG MS_KEY_FPR=AA86F75E427A19DD33346403EE4D7792F748182B
# ... and the key file itself is byte-for-byte this one (SHA-256 of microsoft-2025.asc, 2026-12-15)
ARG MS_KEY_SHA256=d45224d594d969f084232deaaf97c58ca502a9d964c362d7aaef5a76e16b3dd1
# a failed command in a pipe must fail the build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Debian security updates, then Microsoft ODBC Driver 18 for SQL Server (pyodbc). The driver is
# proprietary software under Microsoft's own licence terms (accepted by ACCEPT_EULA=Y), not under
# Apache-2.0: see NOTICE. curl and gnupg only to add the repository, removed in the same layer.
# libgssapi-krb5-2 is installed by name: the driver links it, but its package does not depend on it, so
# autoremove would drop it with curl (deploy/docker/native_check.py fails the build if it is missing).
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends curl gnupg ca-certificates unixodbc \
 && curl -fsSL -o /tmp/microsoft.asc https://packages.microsoft.com/keys/microsoft-2025.asc \
 && echo "$MS_KEY_SHA256  /tmp/microsoft.asc" | sha256sum -c - \
 && test "$(gpg --show-keys --with-colons /tmp/microsoft.asc | awk -F: '/^fpr/ {print $10}')" = "$MS_KEY_FPR" \
 && gpg --dearmor -o /usr/share/keyrings/microsoft.gpg /tmp/microsoft.asc && rm -f /tmp/microsoft.asc \
 && echo "deb [arch=amd64,arm64 signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/debian/13/prod trixie main" \
      > /etc/apt/sources.list.d/mssql-release.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 libgssapi-krb5-2 \
 && apt-get purge -y curl gnupg && apt-get autoremove -y && apt-get clean && rm -rf /var/lib/apt/lists/* /var/log/*
COPY LICENSE NOTICE /usr/share/doc/relsynth/
# Every command of the CLI works in the image: the database drivers and lakehouse formats ([all]),
# governance (gov), IR validation (ir), differential privacy (dp), document stores (documents) and the
# compiled kernels (speed). Local language models and neural generators (torch) are left out.
# The wheel is bind-mounted, so no copy of it stays in a layer. pip is removed afterwards: nothing installs
# packages at run time, and the libraries it vendors (urllib3, msgpack, pkg_resources) are scanner findings;
# an image built FROM this one gets pip back with `python -m ensurepip`. The bundled test suites of pandas,
# NumPy, SciPy and pyarrow and their C headers are removed: nothing imports them at run time.
RUN --mount=type=bind,from=wheel,target=/wheels \
    pip install --no-cache-dir "$(ls /wheels/relsynth-*.whl)[all,gov,ir,dp,documents,speed]" \
 && pip uninstall -y pip \
 && site="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
 && rm -rf "$site"/pandas/tests "$site"/pyarrow/tests "$site"/pyarrow/include "$site"/numpy/_core/include \
 && find "$site"/numpy "$site"/scipy -type d -name tests -prune -exec rm -rf {} + \
 && rm -rf /root/.cache \
 && useradd --create-home --uid 10001 --gid 0 relsynth
# The tools a one-shot Python program never runs (apt, bash, perl, util-linux, ncurses, coreutils, ...) are
# removed with their open CVEs, and every native library left is checked to resolve (deploy/docker/harden.sh, native_check.py).
# This is the last RUN: the image has no bash and no core utilities after it.
RUN --mount=type=bind,source=deploy/docker,target=/tmp/harden sh /tmp/harden/harden.sh
SHELL ["/bin/sh", "-c"]
USER 10001:0
WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/home/relsynth
# a one-shot command, not a server: no health check
HEALTHCHECK NONE
ENTRYPOINT ["relsynth"]
CMD ["--help"]
