#!/usr/bin/env bash
# Pre-merge check of fix-PR heads (c140094, c140107): repin recipes=<PR head> + fi c5ebe96692 + runtime 0efec052
# (or RT_PR=<runtime PR> [RT_SHA=<pinned head>]: that runtime PR head, c140189), build export+debug-serve venvs
# (PIN_CHECK=none: unmerged heads, diagnostics only; skipped when both venvs for the tag exist), run the off-card
# helios manifest check on the catalog (manifest_check.py, c140189), then debug-serve ONLY (no export) with the
# row-8 argv and kc r4cold.  The off-card check is a gate before any card use: refusals exit 6 unless OFFCARD=warn.
# NOSA=1 / SAEXT0=1 pass through to prep.sh (argv variants).  #2479 c140094 c140107 c140189
#
# usage: [RT_PR=n [RT_SHA=sha]] pr-check.sh <recipes-pr-number> [recipes-sha]
# env: PREP_DIR, OFF, LOOP_DIR, WORK, ARGV_TEMPLATE=<row-8 debug-serve argv JSON>
#   KIT=<kit dir> (default: script dir; holds build_venv.sh and catalog_dryrun.py)
#   FI=<flashinfer pin> (default c5ebe96692...), KC=<debug-serve kernel cache>
#   RT_SRC=<runtime source dir> (default $OFF/src/runtime-0efec0526f64-c137854)
#   PIN_CHECK / FI_SRC_SUFFIX / OFFCARD / FORGEJO_TOKEN optional.
# exit: 0 debug-serve ran (exit.json carries the gate), 4 fetch/pin error, 5 pins lack 280 W,
#       build-venvs rc, 6 off-card manifest refusals, 2 usage
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
OFF=${OFF:?set OFF to the official-text-v14 directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
WORK=${WORK:?set WORK to the scratch work directory}
ARGV_TEMPLATE=${ARGV_TEMPLATE:?set ARGV_TEMPLATE to the row-8 debug-serve argv JSON}
KIT=${KIT:-$SCRIPT_DIR}
N=${1:?usage: pr-check.sh <recipes-pr-number> [recipes-sha]}
FI=${FI:-c5ebe96692f2f37efc8e9a9b202190fb47e7d722}
KC=${KC:-$OFF/dserve/kc-c1024-1214-combined-1216-r4cold}
cd "$PREP_DIR"
fetch() {
  if [ -n "${FORGEJO_TOKEN:-}" ]; then
    git -C "$LOOP_DIR/$1" -c "http.extraHeader=Authorization: token $FORGEJO_TOKEN" fetch -q origin "refs/pull/$2/head"
  else
    git -C "$LOOP_DIR/$1" fetch -q origin "refs/pull/$2/head"
  fi
}
fetch recipes "$N" || exit 4
H=$(git -C "$LOOP_DIR/recipes" rev-parse FETCH_HEAD); S=${2:-$H}  # optional pinned head (c140107: newer head only if it touches what runs)
git -C "$LOOP_DIR/recipes" merge-base --is-ancestor "$S" "$H" || { echo "PRCHK $S is not in PR $N (head $H)"; exit 4; }
[ "$S" = "$H" ] || echo "PRCHK PR head is $H; pinned $S"
RTN= RTV= RT_SRC=${RT_SRC:-$OFF/src/runtime-0efec0526f64-c137854}
if [ -n "${RT_PR:-}" ]; then
  fetch runtime "$RT_PR" || exit 4
  RH=$(git -C "$LOOP_DIR/runtime" rev-parse FETCH_HEAD); RTN=${RT_SHA:-$RH}
  git -C "$LOOP_DIR/runtime" merge-base --is-ancestor "$RTN" "$RH" || { echo "PRCHK runtime $RTN is not in PR $RT_PR (head $RH)"; exit 4; }
  [ "$RTN" = "$RH" ] || echo "PRCHK runtime PR head is $RH; pinned $RTN"
  RTV=-rt${RTN:0:8} RT_SRC=$OFF/src/runtime-${RTN:0:12}-rtpr$RT_PR
fi
V=row8-pr$N-r${S:0:8}$RTV
SUF=; [ "${NOSA:-0}" = 1 ] && SUF=-nosa; [ "${SAEXT0:-0}" = 1 ] && SUF=-nosaext
E=$PREP_DIR/bisect-env/pr$N-r${S:0:8}$RTV-fi${FI:0:10}.env
mkdir -p "$PREP_DIR/bisect-env" "$WORK/offcard"
echo "PRCHK recipes $S runtime ${RTN:-0efec052} variant $V$SUF $(date -u +%FT%TZ)"
POWER_LIMIT_W=280.0 CURRENT_ENV=$E NO_FETCH=1 RUNTIME_PIN=$RTN PREP_DIR=$PREP_DIR LOOP_DIR=$LOOP_DIR \
  bash "$SCRIPT_DIR/repin.sh" "$S" "$FI" | tail -1
PINS=$(grep -oP '^PINS=\K.*' "$E"); TAG=$(grep -oP '^TAG=\K.*' "$E")
grep -q 'POWER_LIMIT_W=280.0' "$PINS" || { echo "PRCHK pins lack 280 W"; exit 5; }
if [ -d "$OFF/venv-export-$TAG" ] && [ -d "$OFF/venv-debug-serve-$TAG" ]; then
  echo "PRCHK venvs reused $TAG"
else
  CURRENT_ENV=$E PIN_CHECK=none RT_PIN_CHECK=${RTN:+none} FI_SRC_SUFFIX=${FI_SRC_SUFFIX:-pr$N} RT_SRC=$RT_SRC \
    KIT=$KIT PREP_DIR=$PREP_DIR OFF=$OFF LOOP_DIR=$LOOP_DIR WORK=$WORK \
    bash "$SCRIPT_DIR/build-venvs.sh" > "build-venvs-pr$N$RTV.log" 2>&1
  rc=$?; echo "PRCHK venvs rc=$rc $(date -u +%FT%TZ) $(tail -1 "build-venvs-pr$N$RTV.log")"; [ $rc = 0 ] || exit $rc
fi
# Off-card gate: the row8 argv (template from the r6303d031 run; same flags, its --config path), filtered like prep.sh.
A=$WORK/offcard/argv-$V$SUF.json
jq --arg nosa "${NOSA:-0}" --arg saext0 "${SAEXT0:-0}" '. as $a
  | ([if $nosa == "1" then "--sa-extension-depth", "--split-speculative-drafts" else empty end,
      if $saext0 == "1" then "--sa-extension-depth" else empty end]) as $drop
  | [range(length) | select(($a[.] as $f | $drop | index($f)) or (. > 0 and ($a[.-1] as $f | $drop | index($f))) | not)
     | $a[.]]' "$ARGV_TEMPLATE" > "$A"
"$OFF/venv-debug-serve-$TAG/bin/python" "$SCRIPT_DIR/manifest_check.py" --kit "$KIT" --argv "$A" \
  --out "$WORK/offcard/manifest-$V$SUF.json" > "$WORK/offcard/manifest-$V$SUF.out" 2> "$WORK/offcard/manifest-$V$SUF.err"
rc=$?; echo "PRCHK offcard rc=$rc $(head -1 "$WORK/offcard/manifest-$V$SUF.out" | jq -c '{ok,graphs_checked,graphs_refused,catalog_wide_refusal}' 2>/dev/null)"
[ $rc = 0 ] || [ "${OFFCARD:-gate}" = warn ] || { echo "PRCHK STOP: off-card manifest refusals; no cards"; exit 6; }
env COLD_TUNING_STORE=1 KC=$KC CURRENT_ENV=$E SHADOW=2 CPKV=1 VARIANT=$V \
  RUNTIME_SRC=$RT_SRC/ignition PYTHONFAULTHANDLER=1 \
  KIT=$KIT PREP_DIR=$PREP_DIR OFF=$OFF LOOP_DIR=$LOOP_DIR WORK=$WORK \
  bash "$SCRIPT_DIR/prep.sh" debug > "$PREP_DIR/debug-serve$SUF-$V.log" 2>&1
rc=$?
ok=$(jq -r '.debug_serve.ok // false' "$PREP_DIR/debug-serve$SUF-$V/exit.json" 2>/dev/null || echo false)
echo "PRCHK debug rc=$rc ok=$ok $(date -u +%FT%TZ) variant $V$SUF env $E"
