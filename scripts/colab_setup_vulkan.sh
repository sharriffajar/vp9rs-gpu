#!/usr/bin/env bash
set -euo pipefail

# Configure NVIDIA Vulkan ICD on fresh Colab GPU VMs so wgpu selects the
# hardware GPU instead of silently falling back to Mesa llvmpipe.
NVIDIA_LIB_DIR="/usr/lib64-nvidia"
ICD_PATH="/usr/share/vulkan/icd.d/nvidia_icd.json"
EGL_LIB="${NVIDIA_LIB_DIR}/libEGL_nvidia.so.0"

if [[ ! -f "${EGL_LIB}" ]]; then
  echo "error: ${EGL_LIB} not found; is this a Colab GPU runtime?" >&2
  exit 1
fi

mkdir -p "$(dirname "${ICD_PATH}")"
cat > "${ICD_PATH}" <<EOF
{"file_format_version":"1.0.0","ICD":{"library_path":"${EGL_LIB}","api_version":"1.3.0"}}
EOF

export LD_LIBRARY_PATH="${NVIDIA_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export VK_ICD_FILENAMES="${ICD_PATH}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

if command -v vulkaninfo >/dev/null 2>&1; then
  if ! vulkaninfo --summary 2>&1 | grep -Eqi "NVIDIA|Tesla|L4|A100|H100"; then
    echo "error: vulkaninfo did not report an NVIDIA GPU after writing ${ICD_PATH}" >&2
    exit 1
  fi
  echo "ok: NVIDIA Vulkan ICD active (${ICD_PATH})"
else
  echo "ok: wrote ${ICD_PATH} (install vulkan-tools to verify with vulkaninfo)"
fi

echo "Run with:"
echo "  LD_LIBRARY_PATH=${NVIDIA_LIB_DIR} VK_ICD_FILENAMES=${ICD_PATH} XDG_RUNTIME_DIR=/tmp <cmd>"
