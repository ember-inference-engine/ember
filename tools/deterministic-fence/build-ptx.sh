#!/bin/sh
# build-ptx.sh — regenerate the deterministic departure fence PTX.
#
# The kernel is device code the package's cubin does not carry, like the
# committed decode_attn/decode_batch/prefill_batch/logits_gather PTX: the driver
# JITs it at module load. `crates/ember-cli/src/deterministic_fence.ptx` is the
# committed image; this script asserts the entry point, the system-scope
# acquire/release pair and the bounded-spin trap the loader and the model check
# depend on.
#
# usage: tools/deterministic-fence/build-ptx.sh [nvcc ...]

set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
nvcc=${NVCC:-nvcc}
out=$root/crates/ember-cli/src/deterministic_fence.ptx
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

"$nvcc" -ptx -arch=sm_120 -O3 \
    -o "$tmp/deterministic_fence.ptx" \
    "$root/tools/deterministic-fence/deterministic_fence.cu"

grep -q '\.visible \.entry ember_deterministic_departure' "$tmp/deterministic_fence.ptx" || {
    echo "build-ptx.sh: the image has no ember_deterministic_departure entry" >&2
    exit 1
}
grep -q 'atom\.add\.acq_rel\.sys\.u64' "$tmp/deterministic_fence.ptx" || {
    echo "build-ptx.sh: the arrive is not a system-scope release atomic" >&2
    exit 1
}
grep -q 'ld\.acquire\.sys\.b64' "$tmp/deterministic_fence.ptx" || {
    echo "build-ptx.sh: the poll is not a system-scope acquire load" >&2
    exit 1
}
grep -q 'trap;' "$tmp/deterministic_fence.ptx" || {
    echo "build-ptx.sh: the image has no bounded-spin trap" >&2
    exit 1
}

mv "$tmp/deterministic_fence.ptx" "$out"
echo "wrote $out"
