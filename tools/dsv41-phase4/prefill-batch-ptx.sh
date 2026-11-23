#!/usr/bin/env bash
# Regenerate crates/ember-cli/src/prefill_batch.ptx from the phase-3 DSV41
# kernel source under `tools/dsv41-kernels/`. The committed PTX is the artifact
# the serving module embeds; this script exists so the module and its source can
# be checked against each other, not so every build needs a CUDA toolkit.
#
#   tools/dsv41-phase4/prefill-batch-ptx.sh
#   OUT=/tmp/x.ptx tools/dsv41-phase4/prefill-batch-ptx.sh
#
# The image must contain `dsv41_fp8_gemv_batched_kernel`; the script refuses a
# PTX that does not. nvcc 13.4, -arch=sm_120 is the cell's toolchain and the
# device the kernel was measured on.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-"$HERE/crates/ember-cli/src/prefill_batch.ptx"}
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
  -o "$OUT" "$HERE/tools/dsv41-kernels/dsv41_fp8_gemv_phase3.cu"

if ! grep -q '^[[:space:]]*\.visible \.entry dsv41_fp8_gemv_batched_kernel' "$OUT"; then
  echo "generated PTX has no dsv41_fp8_gemv_batched_kernel entry" >&2
  exit 1
fi
printf 'ptx   %s\n' "$OUT"
printf 'bytes %s\n' "$(stat -c%s "$OUT")"
printf 'sha256 %s\n' "$(sha256sum "$OUT" | cut -d' ' -f1)"
