#!/usr/bin/env bash
# combined-1216 venvs from the prep pins (debug-serve: QUALIFICATION=1); KINDS="export debug-serve" by default.
# Runtime is the last export's head 0efec052 (c135060), which is behind runtime origin/main, so the kit's
# all-repo REQUIRE_ORIGIN_MAIN=1 refuses it (12:10Z). Instead: REQUIRE_ORIGIN_MAIN=0, then this script requires
# pin==origin/main for recipes and flashinfer and pin ancestor-of origin/main for runtime, from the build's pins.tsv.
# PIN_CHECK=ancestor (c137645 bisect diagnostics only) relaxes recipes/flashinfer to ancestor-of origin/main as well;
# PIN_CHECK=none (c137854: unmerged PR head named on #2479, diagnostics only) skips the recipes/flashinfer check.
# FI_SRC_SUFFIX names the flashinfer source clone (default combined1216); a fresh suffix gives a fresh clone, since an
# installed clone carries untracked LICENSE.* files that fail build_venv.sh's clean-checkout check on reuse.
# CURRENT_ENV=<file> builds from that env file instead of $PREP_DIR/current.env (c137782 bisect prebuilds); the build
# output and pins copies then carry the tag in their names.
#
# usage: [CURRENT_ENV=<file>] [KINDS="export debug-serve"] [PIN_CHECK=main|ancestor|none] build-venvs.sh
# env: PREP_DIR, OFF, LOOP_DIR, WORK, PYTHON_BIN=<python3.12>; KIT=<kit dir> (default: script dir)
# exit: 0 ok, 2 bad PIN_CHECK, 3 pin check failed, build_venv.sh rc on build failure
set -uo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
OFF=${OFF:?set OFF to the official-text-v14 directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
WORK=${WORK:?set WORK to the scratch work directory}
PYTHON_BIN=${PYTHON_BIN:?set PYTHON_BIN to the Python 3.12 interpreter}
KIT=${KIT:-$SCRIPT_DIR}
CURRENT_ENV=${CURRENT_ENV:-}
ENV_FILE=${CURRENT_ENV:-$PREP_DIR/current.env}
[ -f "$ENV_FILE" ] || { echo "build-venvs.sh: missing $ENV_FILE" >&2; exit 2; }
export OFF LOOP_DIR PYTHON_BIN
source "$ENV_FILE"  # PINS + TAG, written by repin.sh
source "$PINS"
PIN_CHECK=${PIN_CHECK:-main}
case $PIN_CHECK in main) col=5 ;; ancestor) col=6 ;; none) col=0 ;; *) echo "PIN_CHECK must be main|ancestor|none"; exit 2 ;; esac
for kind in ${KINDS:-export debug-serve}; do
  q=0; [ $kind = debug-serve ] && q=1
  echo "VENV BUILD START $kind $(date -u +%FT%TZ)"
  REQUIRE_ORIGIN_MAIN=0 QUALIFICATION=$q VENV=$OFF/venv-$kind-$TAG LOG_PREFIX=$kind-venv-$TAG \
    WORK_DIR=$WORK/$kind-venv-$TAG \
    FI_SRC=$OFF/src/flashinfer-${FLASHINFER_SHA:0:12}-$kind-${FI_SRC_SUFFIX:-combined1216} \
    bash "$KIT/build_venv.sh" > "$PREP_DIR/build-venv-$kind${CURRENT_ENV:+-$TAG}.out" 2>&1
  rc=$?; echo "VENV BUILD RC $kind $rc $(date -u +%FT%TZ)"; [ $rc = 0 ] || exit $rc
  T=$WORK/$kind-venv-$TAG/pins.tsv; cp "$T" "$PREP_DIR/pins-$kind${CURRENT_ENV:+-$TAG}.tsv"
  awk -F'\t' -v c=$col -v r=${RT_PIN_CHECK:-ancestor} 'c && ($1=="recipes"||$1=="flashinfer") && $c!="yes" {bad=1}
    r!="none" && $1=="runtime" && $6!="yes" {bad=1}
    {print "  pin", $1, $2, "==main:" $5, "ancestor:" $6} END {exit bad}' "$T" || { echo "PIN CHECK FAILED $kind ($PIN_CHECK)"; exit 3; }
done
echo "VENVS OK"
