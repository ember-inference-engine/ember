#!/usr/bin/env bash
# Catalog check (with P5 forecast, stop before tuning) on recipes <r> + flashinfer <fi> + runtime 0efec052 (c138047).
# Builds venvs (PIN_CHECK=none, separate runtime checkout), runs measure-before-tuning.sh THROUGH_COMPILE=1,
# prints NEWCHK summary lines, then repins current.env back to FINAL_RECIPES/FINAL_FI.  #2479 c138047
#
# usage: newest-check.sh <recipes-sha> <fi-sha>
# env: PREP_DIR, OFF, LOOP_DIR, WORK; RT_SRC optional (default $OFF/src/runtime-0efec0526f64-c137854);
#   FINAL_RECIPES (default 9ffe5daa), FINAL_FI (default bb90b6df15); KIT optional (default: script dir)
# exit: 0 check finished (even on build/run failure); 2 usage
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
OFF=${OFF:?set OFF to the official-text-v14 directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
WORK=${WORK:?set WORK to the scratch work directory}
KIT=${KIT:-$SCRIPT_DIR}
R=${1:?usage: newest-check.sh <recipes-sha> <fi-sha>} F=${2:?usage: newest-check.sh <recipes-sha> <fi-sha>}
RT=${RT_SRC:-$OFF/src/runtime-0efec0526f64-c137854}
FINAL_RECIPES=${FINAL_RECIPES:-9ffe5daa} FINAL_FI=${FINAL_FI:-bb90b6df15}
N=newest-r${R:0:8}-fi${F:0:10}; E=$PREP_DIR/bisect-env/$N.env
mkdir -p "$PREP_DIR/bisect-env"
cd "$PREP_DIR"
CURRENT_ENV=$E NO_FETCH=1 PREP_DIR=$PREP_DIR LOOP_DIR=$LOOP_DIR bash "$SCRIPT_DIR/repin.sh" "$R" "$F" | tail -1
T=$(grep -oP 'TAG=\K\S+' "$E")
RT_SRC=$RT CURRENT_ENV=$E KINDS=debug-serve PIN_CHECK=none FI_SRC_SUFFIX=main${F:0:8} \
  PREP_DIR=$PREP_DIR OFF=$OFF LOOP_DIR=$LOOP_DIR WORK=$WORK KIT=$KIT \
  bash "$SCRIPT_DIR/build-venvs.sh" > "build-venvs-$N-$T.log" 2>&1
rc=$?; echo "NEWCHK $N build rc=$rc $(date -u +%T) $(tail -1 "build-venvs-$N-$T.log")"
if [ $rc = 0 ]; then
  cp "$E" current.env
  RUNTIME_SRC=$RT STUCK_S=300 THROUGH_COMPILE=1 PREP_DIR=$PREP_DIR OFF=$OFF LOOP_DIR=$LOOP_DIR WORK=$WORK KIT=$KIT \
    bash "$SCRIPT_DIR/measure-before-tuning.sh" "$N" 0 > /dev/null 2>&1
  echo "NEWCHK $N run rc=$? $(date -u +%T)"
  grep -E 'forecast|STUCK|snapshot|\[ *(OK|FAILED)|exited|util 0|STILL|before tuning|after releasing|REFUSED|reading 5' \
    "debug-serve-nosa-$N/measure.txt" | cut -c1-400 | sed "s/^/NEWCHK /"
  f="debug-serve-nosa-$N/export.log"; [ -f "$f" ] && { tr '\r' '\n' < "$f" | grep -a -v '^b12x ' > "$f.tmp"; mv "$f.tmp" "$f"; }
fi
PREP_DIR=$PREP_DIR LOOP_DIR=$LOOP_DIR NO_FETCH=1 bash "$SCRIPT_DIR/repin.sh" "$FINAL_RECIPES" "$FINAL_FI" | tail -1
