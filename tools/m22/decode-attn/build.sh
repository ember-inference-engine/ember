#!/bin/sh
# Regenerate the shipped decode_attn.ptx from m22_decode_heads.cu.
#
# The PTX is what ember loads with cuModuleLoadData at boot (the driver JITs it
# for the device actually present), so the runtime needs no nvcc. Regenerate and
# commit it whenever the .cu changes:
#
#   sh tools/m22/decode-attn/build.sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
NVCC=${NVCC:-nvcc}
command -v "$NVCC" >/dev/null 2>&1 || NVCC=/usr/local/cuda/bin/nvcc
"$NVCC" -ptx -arch="${ARCH:-compute_120}" -O3 \
    -o "$root/crates/ember-cli/src/decode_attn.ptx" \
    "$root/tools/m22/decode-attn/m22_decode_heads.cu"
