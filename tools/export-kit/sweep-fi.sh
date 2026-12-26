#!/usr/bin/env bash
# Full off-card P4 compile sweep for recipes $RS (default 500a01e115) + runtime 0efec052 + the given fi commit
# (c138993 pattern): pins env (repin.sh, NO_FETCH) -> export venv (build-venvs.sh PIN_CHECK=none) -> p4check.sh
# with a fresh scratch kc copy.  #2479 c138993 c139736
#
# usage: [RS=<recipes sha>] [SEED=<warm p4check scratch>] [WORKERS=14] sweep-fi.sh <fi-commit> <label>
#   (fetch the commit into $LOOP_DIR/flashinfer first, e.g. refs/pull/N/head).  SEED reflinks that scratch's
#   b12x/ + triton/ compile caches in, so only programs changed since it compile.
# env: PREP_DIR, OFF, LOOP_DIR, WORK, ARGV=<export argv JSON>,
#   KC optional (default $OFF/dserve/kc-c1024-1214-combined-1216),
#   RT_SRC optional (default $OFF/src/runtime-0efec0526f64-c137854),
#   KIT optional (default: script dir)
# exit: 0 sweep finished (p4check failures are logged, not fatal); 2 usage; repin/build failures propagate
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
OFF=${OFF:?set OFF to the official-text-v14 directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
WORK=${WORK:?set WORK to the scratch work directory}
ARGV=${ARGV:?set ARGV to the export argv JSON}
KC=${KC:-$OFF/dserve/kc-c1024-1214-combined-1216}
RT_SRC=${RT_SRC:-$OFF/src/runtime-0efec0526f64-c137854}
KIT=${KIT:-$SCRIPT_DIR}
FI=${1:?usage: sweep-fi.sh <fi-commit> <label>}
LABEL=${2:?usage: sweep-fi.sh <fi-commit> <label>}
RS=${RS:-500a01e115c606a5ab9adc71dbbfdce63a5fb915}
source "$LOOP_DIR/build-env.sh" >/dev/null 2>&1 || true
unset GIT_INDEX_FILE
FS=$(git -C "$LOOP_DIR/flashinfer" rev-parse "$FI^{commit}")
RS=$(git -C "$LOOP_DIR/recipes" rev-parse "$RS^{commit}")
N=fi${FS:0:10}; [ "$RS" = 500a01e115c606a5ab9adc71dbbfdce63a5fb915 ] || N=r${RS:0:8}-$N
mkdir -p "$PREP_DIR/bisect-env"
ENVF=$PREP_DIR/bisect-env/$LABEL-r${RS:0:8}-fi${FS:0:10}.env
CURRENT_ENV=$ENVF NO_FETCH=1 PREP_DIR=$PREP_DIR LOOP_DIR=$LOOP_DIR bash "$SCRIPT_DIR/repin.sh" "$RS" "$FS"
TAG=$(grep -oP '^TAG=\K.*' "$ENVF")
[ -x "$OFF/venv-export-$TAG/bin/python" ] || CURRENT_ENV=$ENVF KINDS=export PIN_CHECK=none \
  RT_SRC=$RT_SRC FI_SRC_SUFFIX=$LABEL PREP_DIR=$PREP_DIR OFF=$OFF LOOP_DIR=$LOOP_DIR WORK=$WORK KIT=$KIT \
  bash "$SCRIPT_DIR/build-venvs.sh" > "$PREP_DIR/build-venvs-$LABEL.log" 2>&1
echo "SWEEP venv $TAG $(date -u +%FT%TZ)"
mkdir -p "$OFF/p4check-scratch-$N" "$PREP_DIR/p4check-$N"
if [ -n "${SEED:-}" ] && [ ! -d "$OFF/p4check-scratch-$N/b12x" ]; then
  cp -a --reflink=always "$SEED/b12x" "$SEED/triton" "$OFF/p4check-scratch-$N/"
fi
VE=$OFF/venv-export-$TAG SCRATCH=$OFF/p4check-scratch-$N OUT=$PREP_DIR/p4check-$N/full \
  KC=$KC ARGV=$ARGV LOOP_DIR=$LOOP_DIR KIT=$KIT \
  bash "$SCRIPT_DIR/p4check.sh" --workers ${WORKERS:-14} --report-seconds 300 > "$PREP_DIR/p4check-$N/full.log" 2>&1 || true
echo "SWEEP done $(date -u +%FT%TZ)"
prefix=$(printf '%s' "$OFF" | sed 's/[][\.*^$+#]/\\&/g')
grep -a -E '^P4C (done|distinct)' "$PREP_DIR/p4check-$N/full.log" | sed -E "s#${prefix}/venv-[^ ]*/site-packages/##" | cut -c1-400
