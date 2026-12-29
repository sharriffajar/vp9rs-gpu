#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-/tmp/vp9rs_gpu_colab.tar.gz}"
ROOT="/root"

tar -czf "$OUT" \
  -C "$ROOT" \
  --exclude='vp9rs-gpu/target' \
  --exclude='vp9rs-gpu/.git' \
  --exclude='vp9rs/crates/vp9rs-core/target' \
  vp9rs-gpu \
  vp9rs/crates/vp9rs-core/Cargo.toml \
  vp9rs/crates/vp9rs-core/src

# Make vp9rs/crates/vp9rs-core standalone inside the tarball by stripping workspace keys?
# On Colab, clone https://github.com/sharriffajar/vp9rs.git --branch v0.2.1 --depth 1 next to vp9rs-gpu,
# OR keep workspace Cargo.toml in the tarball. Including workspace Cargo.toml makes it 100% self-contained.
tar -czf "$OUT" \
  -C "$ROOT" \
  --exclude='vp9rs-gpu/target' \
  --exclude='vp9rs-gpu/.git' \
  --exclude='vp9rs/target' \
  vp9rs-gpu \
  vp9rs/Cargo.toml \
  vp9rs/Cargo.lock \
  vp9rs/crates/vp9rs-core/Cargo.toml \
  vp9rs/crates/vp9rs-core/src

ls -lh "$OUT"
echo "On Colab GPU VM:"
echo "  tar -xzf vp9rs_gpu_colab.tar.gz && cd vp9rs-gpu && cargo run --release --features gpu --example gpu_smoke"
