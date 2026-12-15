# SPDX-License-Identifier: Apache-2.0
# Sourced by .github/workflows/dockerhub.yml (bash). verify_signed REF: cosign verify of a Docker Hub image
# against the signer $SIGNER (dockerhub.yml at the release tag) and GitHub's OIDC issuer. The registry may
# answer a moment late after a push, so up to 6 tries, 10 s apart.
verify_signed() {
  local i
  for i in 1 2 3 4 5 6; do
    cosign verify --certificate-identity "$SIGNER" \
      --certificate-oidc-issuer https://token.actions.githubusercontent.com "$1" > /dev/null && return 0
    echo "::warning::no verified signature on $1 yet (try $i of 6)"; sleep 10
  done
  echo "::error::no verified signature on $1"; return 1
}
