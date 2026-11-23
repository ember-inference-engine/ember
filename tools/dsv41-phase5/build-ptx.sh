#!/usr/bin/env bash
# Regenerate crates/ember-cli/src/decode_batch.ptx from the phase-5 kernel
# source. The committed PTX is the module `decode_batch::image()` embeds; this
# script exists so the source and the shipped image can be checked against
# each other without the serving build needing a CUDA toolkit.
#
#   tools/dsv41-phase5/build-ptx.sh
#   OUT=/tmp/x.ptx tools/dsv41-phase5/build-ptx.sh
#
# `decode_batch.cu` includes the vendored phase-4 translation unit under
# `tools/dsv41-kernels/`, which carries the phase-2 batch-1 GEMV, the phase-3
# batched GEMV and the phase-4 act-quant kernel unchanged. That is the same
# source tree the phase-4 `prefill_batch.ptx` was generated from; nvcc 13.4 and
# -arch=sm_120 are the cell's toolchain and the device the kernels are measured
# on.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-"$HERE/crates/ember-cli/src/decode_batch.ptx"}
NVCC=${NVCC:-nvcc}

if command -v "$NVCC" >/dev/null 2>&1; then
  NVCC=$(command -v "$NVCC")
else
  for c in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
    if [ -x "$c" ]; then NVCC="$c"; break; fi
  done
fi
if [ ! -x "$NVCC" ]; then
  echo "nvcc not found; set NVCC=/path/to/nvcc" >&2
  exit 2
fi
"$NVCC" -ptx -arch=sm_120 -O3 -I "$HERE/tools/dsv41-kernels" \
  -o "$OUT" "$HERE/tools/dsv41-phase5/decode_batch.cu"

missing=0
for symbol in \
  dsv41_multirow_attn_split_kernel \
  dsv41_multirow_attn_combine_kernel \
  dsv41_act_quant_kernel \
  dsv41_fp8_gemv_kernel \
  dsv41_fp8_gemv_batched_kernel; do
  if ! grep -q "^[[:space:]]*\.visible \.entry $symbol" "$OUT"; then
    echo "generated PTX has no $symbol entry" >&2
    missing=1
  fi
done
[ "$missing" = 0 ] || exit 1

printf 'ptx    %s\n' "$OUT"
printf 'bytes  %s\n' "$(stat -c%s "$OUT")"
printf 'sha256 %s\n' "$(sha256sum "$OUT" | cut -d' ' -f1)"
