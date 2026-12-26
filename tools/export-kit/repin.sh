#!/usr/bin/env bash
# Pin recipes + flashinfer (default: their current origin/main, or the given commits) with the runtime
# pinned to RUNTIME_PIN (documented default 0efec052..., the last export's head), and point current.env
# (sourced by prep.env and build-venvs.sh) at the new pins file.  #2479 c135060 c137782 c140189
#
# usage: repin.sh [recipes-commit flashinfer-commit]
# env: PREP_DIR=<run state dir> LOOP_DIR=<parent of recipes/flashinfer/runtime checkouts>
#   CURRENT_ENV=<file>       write that env file instead of $PREP_DIR/current.env
#   NO_FETCH=1               skip the origin fetch (c137782 bisect)
#   RUNTIME_PIN=<commit>     pin that runtime commit instead of the documented default
#   POWER_LIMIT_W=<watts>    power limit written to the pins (default 325.0)
# exit: 0 ok, non-zero on missing env or git/source failure
set -euo pipefail
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
LOOP_DIR=${LOOP_DIR:?set LOOP_DIR to the parent of the recipes/flashinfer/runtime checkouts}
RUNTIME_PIN=${RUNTIME_PIN:-}
RUNTIME_DEFAULT=0efec0526f64cd5f17cef4265492c074f74b66d1
RUNTIME_REF=${RUNTIME_PIN:-$RUNTIME_DEFAULT}
POWER_LIMIT_W=${POWER_LIMIT_W:-325.0}
source "$LOOP_DIR/build-env.sh" >/dev/null 2>&1 || true
unset GIT_INDEX_FILE
[ "${NO_FETCH:-0}" = 1 ] || for r in recipes flashinfer; do git -C "$LOOP_DIR/$r" fetch -q origin main; done
RS=$(git -C "$LOOP_DIR/recipes" rev-parse "${1:-origin/main}^{commit}"); RT=$(git -C "$LOOP_DIR/recipes" rev-parse "$RS^{tree}")
FS=$(git -C "$LOOP_DIR/flashinfer" rev-parse "${2:-origin/main}^{commit}"); FT=$(git -C "$LOOP_DIR/flashinfer" rev-parse "$FS^{tree}")
RTS=$(git -C "$LOOP_DIR/runtime" rev-parse "${RUNTIME_REF}^{commit}")
RTT=$(git -C "$LOOP_DIR/runtime" rev-parse "$RTS^{tree}")
TAG=${RTS:0:8}-r${RS:0:8}-fi${FS:0:10}
F=$PREP_DIR/pins.env.combined${RUNTIME_PIN:+-rt${RTS:0:8}}-r${RS:0:8}-fi${FS:0:10}
cat > "$F" <<PINS
# combined-1216 prep pins ($(date -u +%FT%TZ)): recipes $RS, flashinfer $FS (fork main); runtime $RTS${RUNTIME_PIN:+ (runtime PR head)}.
export RUNTIME_SHA=$RTS RUNTIME_TREE=$RTT
export RECIPES_SHA=$RS RECIPES_TREE=$RT
export FLASHINFER_SHA=$FS FLASHINFER_TREE=$FT
export TORCH_VERSION=2.14.1+cu132 POWER_LIMIT_W=$POWER_LIMIT_W
export EXPORT_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522
PINS
printf 'PINS=%s\nTAG=%s\n' "$F" "$TAG" > "${CURRENT_ENV:-$PREP_DIR/current.env}"
echo "REPIN runtime $RTS recipes $RS flashinfer $FS tag $TAG"
