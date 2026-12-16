# SPDX-License-Identifier: Apache-2.0
# Sourced (bash) by .github/workflows/build-images.yml and .github/workflows/dockerhub.yml.
# verify_signed REF: cosign verify of an image against the signer $SIGNER (the signing workflow at the release
# tag) and GitHub's OIDC issuer; $COSIGN_FLAGS (optional) adds registry flags, such as the insecure-registry
# flags of a dry run. --new-bundle-format=false reads the signature tag (sha256-<digest>.sig): the images also
# carry a GitHub provenance attestation as a bundle referrer, and cosign would otherwise read only bundles. A
# registry may list a just-pushed signature a moment late, so up to 6 tries, 10 s apart.
verify_signed() {
  local i
  for i in 1 2 3 4 5 6; do
    # shellcheck disable=SC2086
    cosign verify --new-bundle-format=false ${COSIGN_FLAGS:-} --certificate-identity "$SIGNER" \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com "$1" > /dev/null && return 0
    echo "::warning::no verified signature on $1 yet (try $i of 6)"; sleep 10
  done
  echo "::error::no verified signature on $1"; return 1
}
