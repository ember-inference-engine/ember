#!/usr/bin/env bash
# Off-card P4 compile sweep (kit p4_compile_check.py) against scratch reflink copies of the kernel cache's
# b12x/ and triton/ compile caches (the export cache is not written).  #2479 c138993
#
# usage: OUT=<dir> bash p4check.sh [extra p4_compile_check.py args]
# env: VE=<export venv>, KC=<kernel cache>, SCRATCH=<scratch dir for b12x/triton copies>,
#   ARGV=<export argv JSON>, OUT=<output dir>,
#   LOOP_DIR=<parent of the recipes/flashinfer/runtime checkouts (prefix libraries)>,
#   KIT=<kit dir holding p4_compile_check.py> (default: script dir)
# exit: p4_compile_check.py rc, 2 usage or missing input
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VE=${VE:?set VE to the export venv}
KC=${KC:?set KC to the kernel cache directory}
SCRATCH=${SCRATCH:?set SCRATCH to the scratch cache directory}
ARGV=${ARGV:?set ARGV to the export argv JSON}
OUT=${OUT:?set OUT to the output directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
KIT=${KIT:-$SCRIPT_DIR}
[ -f "$KIT/p4_compile_check.py" ] || { echo "p4check.sh: missing $KIT/p4_compile_check.py (set KIT)" >&2; exit 2; }
[ -x "$VE/bin/python" ] || { echo "p4check.sh: missing $VE/bin/python" >&2; exit 2; }
[ -d "$SCRATCH/b12x" ] || cp -a --reflink=always "$KC/b12x" "$SCRATCH/b12x"
[ -d "$SCRATCH/triton" ] || cp -a --reflink=always "$KC/triton" "$SCRATCH/triton"
# Same process env as the export launch (launch.json env_set + env_b12x_flare), CUDA hidden.
exec env -i CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PATH="$PATH" HOME="$HOME" \
  ${CUDA_HOME:+CUDA_HOME="$CUDA_HOME"} \
  CPLUS_INCLUDE_PATH="$LOOP_DIR/prefix/usr/include/python3.12" \
  CPATH="$LOOP_DIR/prefix/usr/include/python3.12:$LOOP_DIR/prefix/usr/include/x86_64-linux-gnu:$LOOP_DIR/prefix/usr/include" \
  LIBRARY_PATH="$LOOP_DIR/prefix/usr/lib/x86_64-linux-gnu" \
  LD_LIBRARY_PATH="$LOOP_DIR/prefix/usr/lib/x86_64-linux-gnu" \
  PKG_CONFIG_PATH="$LOOP_DIR/prefix/usr/lib/x86_64-linux-gnu/pkgconfig" \
  "$VE/bin/python" "$KIT/p4_compile_check.py" --argv "$ARGV" --kernel-cache "$KC" \
  --compile-cache-dir "$SCRATCH/b12x" --triton-cache-dir "$SCRATCH/triton" \
  --env B12X_PREFILL_LIVE_TOKENS_GATING=1 --out "$OUT" "$@"
