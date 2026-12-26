#!/usr/bin/env bash
# After pr-export.sh <pid> finishes: locate the package, then run ember-check.sh across the EMBERS builds
# and classify.py on it.  CPU only.  #2479 c140107 c140206 c140207
#
# usage: post-export-check.sh <pr-export-pid|-> <variant> <pr-export-output-file>
#   pr-export-output-file: the caller-owned file that pr-export.sh's stdout was redirected to
# env: WORK=<scratch work dir>, PKG=<exported package dir>, EMBER_CHECK=<ember-check.sh>,
#   EMBERS="tag=/path/to/ember ..." (space-separated; e.g. f8353f6c=... pr2508=... main-deabda93=...),
#   PY=<python> (default python3)
# exit: 0 done, 1 no package, 2 usage
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:?set WORK to the scratch work directory}
PKG=${PKG:?set PKG to the exported package directory}
EMBER_CHECK=${EMBER_CHECK:?set EMBER_CHECK to ember-check.sh}
EMBERS=${EMBERS:?set EMBERS to space-separated tag=/path/to/ember entries}
PY=${PY:-python3}
USAGE='usage: post-export-check.sh <pr-export-pid|-> <variant> <pr-export-output-file>'
PID=${1:?$USAGE}
V=${2:?$USAGE}
OUT=${3:?$USAGE}
while [ "$PID" != - ] && kill -0 "$PID" 2>/dev/null; do sleep 15; done
echo "PEC export chain done $(date -u +%FT%TZ): $(tail -1 "$OUT")"
[ -f "$PKG/model.safetensors" ] || { echo "PEC no package at $PKG"; exit 1; }
echo "PEC package $PKG files=$(find "$PKG" -type f | wc -l) size=$(du -sh --apparent-size "$PKG" | cut -f1)"
mkdir -p "$WORK"
CUDA_VISIBLE_DEVICES="" "$PY" "$SCRIPT_DIR/unmapped_args_gate.py" \
  "$PKG" --json-out "$WORK/unmapped-args-$V.json" \
  > "$WORK/unmapped-args-$V.out" 2>&1
gate_rc=$?
sed "s/^/PEC unmapped-gate /" "$WORK/unmapped-args-$V.out"
if [ "$gate_rc" -ne 0 ]; then
  echo "PEC FAILED unmapped-args gate (rc=$gate_rc) on $PKG" >&2
  exit 1
fi
for b in $EMBERS; do
  tag=${b%%=*}; bin=${b#*=}
  O=$WORK/ember-check-$V-$tag
  EMBER="$bin" nice -n 19 bash "$EMBER_CHECK" "$PKG" "$O" | sed "s/^/PEC $tag /"
  (cd "$O" && "$PY" "$SCRIPT_DIR/classify.py" graphs-json.out inspect-all-json.out 2>&1 | tail -3 | sed "s/^/PEC $tag classify /")
done
echo "PEC DONE $(date -u +%FT%TZ)"
