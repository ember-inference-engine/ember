#!/usr/bin/env bash
# Regenerate crates/ember-cli/src/logits_gather.ptx from the fast logits
# gather kernels. The committed PTX is what `logits_gather::image()` embeds;
# this script exists so the source and the shipped image can be checked
# against each other without a CUDA toolkit in the serving build.
#
#   tools/logits-gather/build-ptx.sh
#   OUT=/tmp/x.ptx tools/logits-gather/build-ptx.sh
#
# CUDA 13.4 and -arch=sm_120 are the toolchain and device the kernels are
# measured on (RTX PRO 6000 Blackwell, SM 12.0).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-"$HERE/crates/ember-cli/src/logits_gather.ptx"}
NVCC=${NVCC:-nvcc}
if command -v "$NVCC" >/dev/null 2>&1; then
  NVCC=$(command -v "$NVCC")
else
  for c in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
    if [ -x "$c" ]; then NVCC=$c; break; fi
  done
fi
if [ ! -x "$NVCC" ]; then echo "nvcc not found" >&2; exit 2; fi
"$NVCC" -ptx -arch=sm_120 -O3 -o "$OUT" "$HERE/tools/logits-gather/logits_gather.cu"
for symbol in ember_logits_gather_dst ember_logits_gather_rendezvous; do
  grep -q "^[[:space:]]*\.visible \.entry $symbol" "$OUT" || {
    echo "generated PTX has no $symbol entry" >&2; exit 1; }
done
printf 'ptx    %s\nbytes  %s\nsha256 %s\n' "$OUT" "$(stat -c%s "$OUT")" "$(sha256sum "$OUT" | cut -d' ' -f1)"
