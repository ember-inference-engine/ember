#!/bin/bash
# Standalone bit-exact + timing check for the fast logits gather.
#
#   tools/logits-gather/check.sh [ptx]
#
# Uses GPUs 0-3 (this host exposes the ticket's GPUs 2-5 as ordinals 0-3 in
# the container). One runtime at a time: stop any Ember server first. The
# harness feeds synthetic shard logits through the committed PTX, compares
# every byte of every rank's gathered buffer against the plain concatenation
# for 1, 8 and 32 rows, and reports the median of 50 launches.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
PTX=${1:-"$HERE/crates/ember-cli/src/logits_gather.ptx"}
BIN=${TMPDIR:-/tmp}/ember-logits-gather-check
[ -f "$PTX" ] || { echo "no PTX: $PTX" >&2; exit 2; }
CXX=${CXX:-g++}
"$CXX" -O2 -std=c++17 -I/usr/local/cuda/include -x c++ \
  -o "$BIN" "$HERE/tools/logits-gather/check.cu" -lcuda
exec "$BIN" "$PTX"
