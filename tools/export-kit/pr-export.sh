#!/usr/bin/env bash
# c140107: after pr-check.sh <pr> finishes with debug_serve.ok=true, start the export at once on the same
# pins/argv/cache (no review/merge gate).  #2479 c140107 c140190
# NOSA=1 / SAEXT0=1 must match the pr-check.sh run (argv variant; prep.sh out dirs carry -nosa / -nosaext).
# GATE=none (only on an explicit owner/coordinator GO, e.g. c140190 option 0) skips the debug-serve gate; pid may be '-'.
#
# usage: pr-export.sh <pr-check-pid|-> <env-file> <variant> [runtime-src]
# env: PREP_DIR, OFF, LOOP_DIR; KIT=<kit dir> (default: script dir)
#   KC=<debug-serve kernel cache> (default $OFF/dserve/kc-c1024-1214-combined-1216-r4cold)
#   runtime-src defaults to $OFF/src/runtime-0efec0526f64-c137854
# exit: 0 export invocation finished (PREXP export rc=), 1 debug-serve gate not passed
set -u
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
OFF=${OFF:?set OFF to the official-text-v14 directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KIT=${KIT:-$SCRIPT_DIR}
PID=${1:?usage: pr-export.sh <pr-check-pid|-> <env-file> <variant> [runtime-src]}
E=${2:?usage: pr-export.sh <pr-check-pid|-> <env-file> <variant> [runtime-src]}
V=${3:?usage: pr-export.sh <pr-check-pid|-> <env-file> <variant> [runtime-src]}
RT_SRC=${4:-$OFF/src/runtime-0efec0526f64-c137854}
KC=${KC:-$OFF/dserve/kc-c1024-1214-combined-1216-r4cold}
SUF=; [ "${NOSA:-0}" = 1 ] && SUF=-nosa; [ "${SAEXT0:-0}" = 1 ] && SUF=-nosaext
while [ "$PID" != - ] && kill -0 "$PID" 2>/dev/null; do sleep 10; done
if [ "${GATE:-debug}" = none ]; then
  echo "PREXP debug-serve gate skipped (GATE=none) $(date -u +%FT%TZ)"
else
  ok=$(jq -r '.debug_serve.ok // false' "$PREP_DIR/debug-serve$SUF-$V/exit.json" 2>/dev/null || echo false)
  echo "PREXP debug ok=$ok $(date -u +%FT%TZ) $PREP_DIR/debug-serve$SUF-$V"
  [ "$ok" = true ] || { echo "PREXP STOP: debug-serve did not pass; no export"; exit 1; }
fi
cd "$PREP_DIR"
echo "PREXP export start $V$SUF $(date -u +%FT%TZ)"
env COLD_TUNING_STORE=1 KC=$KC CURRENT_ENV=$E SHADOW=2 CPKV=1 VARIANT=$V \
  RUNTIME_SRC=$RT_SRC/ignition PYTHONFAULTHANDLER=1 \
  KIT=$KIT PREP_DIR=$PREP_DIR OFF=$OFF LOOP_DIR=$LOOP_DIR \
  bash "$SCRIPT_DIR/prep.sh" export > "$PREP_DIR/export$SUF-$V.log" 2>&1
echo "PREXP export rc=$? $(date -u +%FT%TZ)"
