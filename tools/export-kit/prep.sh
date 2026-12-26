#!/usr/bin/env bash
# Export-kit prep driver: dry-run, debug-serve, or export on the pins/argv in the run env.  #2479 c135060
#
# usage: [NOSA=1] [SAEXT0=1] prep.sh dry|debug|export
#   dry    seeds the cache copies once if absent and runs CPU preflight + catalog dry-run
#   debug  runs DEBUG_SERVE=1 DEBUG_SERVE_GO=1
#   export runs EXPORT_GO=1 (only on a GO naming pins/argv, after a dry on the same env)
#   NOSA=1   row-8 argv without --sa-extension-depth / --split-speculative-drafts (c135302); out dirs get -nosa
#   SAEXT0=1 row-8 argv without --sa-extension-depth only (c140183 option 1); out dirs get -nosaext
#   SHADOW=<n> overrides EP_SHADOW_EXPERTS; PREFILL_TBO=0|1 overrides DP_EP_PREFILL_TBO (c136852);
#   CPKV=0|1 overrides DP_EP_CP_SHARDED_KV_DECODE (Row 8, c139441);
#   VARIANT=<name> gives the run its own run dir and out dir (measurements, c135476).
# env: PREP_DIR, PREP_ENV=<run env file> (default $PREP_DIR/prep.env); KIT=<kit dir> (default: script dir)
# exit: 2 missing env file or bad mode; otherwise echoes PREP RC <mode> <rc>
set -uo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
PREP_ENV=${PREP_ENV:-$PREP_DIR/prep.env}
[ -f "$PREP_ENV" ] || { echo "prep.sh: missing $PREP_ENV (copy prep.env.example and fill the required paths)" >&2; exit 2; }
KIT=${KIT:-$SCRIPT_DIR}
unset GIT_INDEX_FILE _PYTHON_SYSCONFIGDATA_NAME PYTHONPATH CUDA_VISIBLE_DEVICES
source "$PREP_ENV"
SUF=
if [ "${NOSA:-0}" = 1 ]; then export SA_EXTENSION_DEPTH= SPLIT_SPECULATIVE_DRAFTS=0; SUF=-nosa; fi
# SAEXT0=1: row8 argv without --sa-extension-depth only (c140183 option 1); out dirs get -nosaext.
if [ "${SAEXT0:-0}" = 1 ]; then export SA_EXTENSION_DEPTH=; SUF=-nosaext; fi
# SHADOW=<n> overrides EP_SHADOW_EXPERTS; PREFILL_TBO=0|1 overrides DP_EP_PREFILL_TBO (c136852);
# CPKV=0|1 overrides DP_EP_CP_SHARDED_KV_DECODE (Row 8, c139441);
# VARIANT=<name> gives the run its own run dir and out dir (measurements, c135476).
if [ -n "${SHADOW:-}" ]; then export EP_SHADOW_EXPERTS=$SHADOW; fi
if [ -n "${PREFILL_TBO:-}" ]; then export DP_EP_PREFILL_TBO=$PREFILL_TBO; fi
if [ -n "${CPKV:-}" ]; then export DP_EP_CP_SHARDED_KV_DECODE=$CPKV; fi
if [ -n "${VARIANT:-}" ]; then export EXPORT_STAMP=$EXPORT_STAMP-$VARIANT; SUF=$SUF-$VARIANT; fi
case ${1:?usage: prep.sh dry|debug|export} in
  dry)
    if [ -e "$KERNEL_CACHE" ] || [ -e "$CORE_CACHE" ]; then export PREPARE_CACHE_COPIES=0; else export PREPARE_CACHE_COPIES=1; fi
    DRY=1 OUT=$PREP_DIR/dry$SUF bash "$KIT/run.sh" ;;
  debug)
    DRY=0 DEBUG_SERVE=1 DEBUG_SERVE_GO=1 OUT=$PREP_DIR/debug-serve$SUF bash "$KIT/run.sh" ;;
  export)
    DRY=0 EXPORT_GO=1 OUT=$PREP_DIR/export$SUF bash "$KIT/run.sh" ;;
  *) echo "usage: prep.sh dry|debug|export"; exit 2 ;;
esac
echo "PREP RC $1 $? $(date -u +%FT%TZ)"
