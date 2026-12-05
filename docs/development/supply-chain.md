# Supply chain: SBOM, signatures and provenance

Every release of relsynth ships, next to the wheel and sdist on the GitHub release page:

| File | What it is | Standard |
|---|---|---|
| `relsynth.cdx.json` | Software bill of materials of the wheel installed with the `[all]` extra, which holds most database and file-format connectors (not `mssql-pymssql`, `documents` or `couchbase`) and none of the other extras (all Python dependencies of that install, versions, licences, package URLs); generated reproducibly, with a serial number derived from the wheel's SHA-256 (`tools/sbom_serial.py`) because the SBOM attestation requires one | CycloneDX 1.6 |
| `*.sigstore.json` | Sigstore bundle of each wheel, sdist and the SBOM: keyless signature by the GitHub identity of the release build workflow (`build-release.yml`; releases before it: `pypi_upload.yml`), with its Rekor transparency-log entry | Sigstore |
| `SHA256SUMS` | Checksums of the wheel and sdist | |
| GitHub attestations | SLSA v1 build provenance of the wheel and sdist, and the SBOM bound to the wheel | SLSA v1.0, in-toto |
| PyPI attestations | PEP 740 attestations created by trusted publishing | PEP 740 |

The release workflow is [`pypi_upload.yml`](../../.github/workflows/pypi_upload.yml). It runs the complete CI gate first, then calls the reusable workflow [`build-release.yml`](../../.github/workflows/build-release.yml): its `build` job builds once and generates the SBOM from a clean install, without any signing permission, and its `sign` job signs and attests those files; `pypi_upload.yml` then attaches the files to the release and uploads to PyPI with trusted publishing (no long-lived token). The release tools are installed from hash-locked requirement files (`.github/requirements/release-build.txt`, `release-sign.txt`). CI runs the same build, SBOM and signature steps on every change (`build` and `sign` jobs of `ci.yml`), but signs with the CI workflow's identity, so it cannot catch a mistake in `build-release.yml` itself; dispatching `pypi_upload.yml` on a branch runs `build-release.yml` end to end without publishing.

## Verifying a release

```bash
V=2.3.0   # a release built by build-release.yml; for earlier releases (2.2.0 and before) write pypi_upload.yml
pip download "relsynth==$V" --no-deps -d dl && cd dl
# 1. the Sigstore signature, made by this repository's release build workflow
python -m pip install sigstore
python -m sigstore verify identity "relsynth-$V-py3-none-any.whl" \
  --bundle "relsynth-$V-py3-none-any.whl.sigstore.json" \
  --cert-identity "https://github.com/nick-developer/relsynth/.github/workflows/build-release.yml@refs/tags/v$V" \
  --cert-oidc-issuer https://token.actions.githubusercontent.com
# 2. the SLSA build provenance and the SBOM attestation, pinned to the build workflow (SLSA Build L3)
gh attestation verify "relsynth-$V-py3-none-any.whl" --repo nick-developer/relsynth \
  --signer-workflow nick-developer/relsynth/.github/workflows/build-release.yml
gh attestation verify "relsynth-$V-py3-none-any.whl" --repo nick-developer/relsynth \
  --signer-workflow nick-developer/relsynth/.github/workflows/build-release.yml \
  --predicate-type https://cyclonedx.org/bom
```

## SLSA level

- **SLSA v1.0 Build Level 3 for releases built by `build-release.yml`** (the first release after the change that added it; earlier releases meet Build Level 2). The build runs on GitHub-hosted runners in a reusable workflow that the release workflow calls, so the caller's steps cannot reach its runners. The package's build backend and the dependency installs for the SBOM run in a job without the `id-token` permission, so they cannot obtain the OIDC token that signing and attesting need; a separate job, which runs no package code, signs and attests the built files. The provenance is generated and signed by the build platform (GitHub artifact attestations, Sigstore-backed) with the reusable workflow as the signer. GitHub documents the reusable-workflow pattern for Build Level 3; a verifier gets the guarantee by pinning the workflow (`--signer-workflow`, above).
- Releases before it: Build Level 2. The build ran on GitHub-hosted runners from a versioned workflow, with platform-generated provenance, but inside the release workflow itself.
- Source track: protected `main` with required review and status checks ([repository settings](repository-settings.md)) and signed-off commits.

References: [SLSA v1.0 levels](https://slsa.dev/spec/v1.0/levels), [CycloneDX](https://cyclonedx.org/specification/overview/), [Sigstore](https://docs.sigstore.dev/), [GitHub artifact attestations](https://docs.github.com/en/actions/security-for-github-actions/using-artifact-attestations).
