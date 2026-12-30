#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-/tmp/vp9rs_gpu_colab.tar.gz}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PARENT_DIR="$(dirname "${REPO_DIR}")"
REPO_NAME="$(basename "${REPO_DIR}")"

tar -czf "$OUT" \
  -C "$PARENT_DIR" \
  --exclude="${REPO_NAME}/target" \
  --exclude="${REPO_NAME}/.git" \
  "$REPO_NAME"

ls -lh "$OUT"
echo "On Colab GPU VM:"
echo "  tar -xzf $(basename "$OUT") && cd ${REPO_NAME} && bash scripts/colab_setup_vulkan.sh"
echo "  cargo run --release --features gpu --example gpu_smoke"
