#!/usr/bin/env bash
# Build the portable Ubuntu 22.04 (glibc 2.35) Linux x86-64 release tarball,
# SHA256SUMS, and minimal ~40 MB runtime Docker image for Ember.
#
# Usage:
#   tools/release/build-tarball-ubuntu22.sh [version] [out_dir]
# Example:
#   tools/release/build-tarball-ubuntu22.sh 0.4.1 dist

set -euo pipefail

VERSION="${1:-0.4.1}"
OUT_DIR="${2:-dist}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
IMAGE_TAG="ghcr.io/ember-inference-engine/ember:v${VERSION}"
TARBALL_NAME="ember-v${VERSION}-linux-x86_64.tar.gz"

mkdir -p "${REPO_ROOT}/${OUT_DIR}"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

echo "==> Building portable glibc-2.35 Docker image (${IMAGE_TAG})..."
docker build \
  --file "${REPO_ROOT}/Dockerfile" \
  --tag "${IMAGE_TAG}" \
  --tag "ghcr.io/ember-inference-engine/ember:latest" \
  "${REPO_ROOT}"

echo "==> Extracting compiled ember binary and verifying glibc compatibility..."
CID="$(docker create "${IMAGE_TAG}")"
trap 'docker rm -f "${CID}" >/dev/null 2>&1 || true; rm -rf "${STAGE_DIR}"' EXIT

PKG_DIR="${STAGE_DIR}/ember-v${VERSION}-linux-x86_64"
mkdir -p "${PKG_DIR}"
docker cp "${CID}:/usr/local/bin/ember" "${PKG_DIR}/ember"
chmod 0755 "${PKG_DIR}/ember"

# Verify the binary carries no glibc symbol newer than 2.35 (Ubuntu 22.04 floor).
MAX_GLIBC="$(
  objdump -T "${PKG_DIR}/ember" 2>/dev/null \
    | grep -oE 'GLIBC_[0-9]+\.[0-9]+' \
    | sort -Vu \
    | tail -n 1 || true
)"
echo "    Highest GLIBC symbol required: ${MAX_GLIBC:-none}"
if [[ -n "${MAX_GLIBC}" ]]; then
  MINOR="${MAX_GLIBC#GLIBC_2.}"
  if [[ "${MAX_GLIBC}" == GLIBC_2.* ]] && (( MINOR > 35 )); then
    echo "ERROR: binary requires ${MAX_GLIBC} (> GLIBC_2.35); refusing tarball." >&2
    exit 1
  fi
fi

install -m 0644 "${REPO_ROOT}/LICENSE" "${PKG_DIR}/LICENSE"
install -m 0644 "${REPO_ROOT}/NOTICE" "${PKG_DIR}/NOTICE"
install -m 0644 "${REPO_ROOT}/CARGO-NOTICES.txt" "${PKG_DIR}/CARGO-NOTICES.txt"
install -m 0644 "${REPO_ROOT}/README.md" "${PKG_DIR}/README.md"
install -m 0755 "${REPO_ROOT}/tools/observability/ember_live.py" "${PKG_DIR}/ember_live.py"

echo "==> Packing ${OUT_DIR}/${TARBALL_NAME}..."
tar -C "${STAGE_DIR}" -czf "${REPO_ROOT}/${OUT_DIR}/${TARBALL_NAME}" "ember-v${VERSION}-linux-x86_64"

(
  cd "${REPO_ROOT}/${OUT_DIR}"
  sha256sum "${TARBALL_NAME}" > SHA256SUMS
  cat SHA256SUMS
)

echo "==> Done:"
echo "    Tarball: ${OUT_DIR}/${TARBALL_NAME}"
echo "    SHA256:  ${OUT_DIR}/SHA256SUMS"
echo "    Image:   ${IMAGE_TAG} (push with: docker push ${IMAGE_TAG})"
