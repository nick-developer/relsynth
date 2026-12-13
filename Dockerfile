# relsynth with every database driver, for CI/CD jobs and scheduled runs.
#
#   docker build -t relsynth:2.4.0 .
#   docker run --rm -v "$PWD:/work" -e PGPASSWORD relsynth:2.4.0 run /work/spec.yaml --json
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

FROM python:3.14-slim-bookworm@sha256:e60ad028afdcdd14772a3d46decf0eaf616720f9102aeb4397a2045ff6718c3d AS base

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
# Microsoft's package signing key is used only if its fingerprint is this one (published by Microsoft)
ARG MS_KEY_FPR=BC528686B50D79E339D3721CEB3E94ADBE1229CF
# ... and the key file itself is byte-for-byte this one (SHA-256 of microsoft.asc, 2026-12-13)
ARG MS_KEY_SHA256=2fa9c05d591a1582a9aba276272478c262e95ad00acf60eaee1644d93941e3c6
# a failed command in a pipe must fail the build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Debian security updates, then Microsoft ODBC Driver 18 for SQL Server (pyodbc). The driver is
# proprietary software under Microsoft's own licence terms (accepted by ACCEPT_EULA=Y), not under
# Apache-2.0: see NOTICE. curl and gnupg only to add the repository, removed in the same layer.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends curl gnupg ca-certificates unixodbc \
 && curl -fsSL -o /tmp/microsoft.asc https://packages.microsoft.com/keys/microsoft.asc \
 && echo "$MS_KEY_SHA256  /tmp/microsoft.asc" | sha256sum -c - \
 && test "$(gpg --show-keys --with-colons /tmp/microsoft.asc | awk -F: '/^fpr/ {print $10}')" = "$MS_KEY_FPR" \
 && gpg --dearmor -o /usr/share/keyrings/microsoft.gpg /tmp/microsoft.asc && rm -f /tmp/microsoft.asc \
 && echo "deb [arch=amd64,arm64 signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
      > /etc/apt/sources.list.d/mssql-release.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 \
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
USER 10001:0
WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/home/relsynth
# a one-shot command, not a server: no health check
HEALTHCHECK NONE
ENTRYPOINT ["relsynth"]
CMD ["--help"]
