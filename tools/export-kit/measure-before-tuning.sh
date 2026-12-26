#!/usr/bin/env bash
# Run no-SA debug-serve up to the "before tuning" memory line only, then stop it.  #2479 c135476
# usage: measure-before-tuning.sh <variant-name> <ep-shadow-experts>
# env: PREP_DIR=<run state dir>; KIT optional (default: script dir)
# Writes $PREP_DIR/debug-serve-nosa-<variant>/measure.txt: the rank-0 log lines plus per-card nvidia-smi memory at
# the moment the line appears; stops the flare process group (SIGTERM, then SIGKILL after 60 s); 5 empty-card readings.
# STUCK_S=<n> (c137645 catalog bisect): also stop once "Construct graph catalog" has run n s without completing,
# snapshotting per-card memory, utilization and power draw first.
# THROUGH_COMPILE=1 (c137854): run the CPU P5 cache forecast in preflight; if it reports 0 will-measure, keep the
# same boot going past "before tuning" through P5 and stop at the "Compile model forwards" outcome instead.
# exit: 0 measurement finished, 1 prep exited before launch, 2 cards occupied
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREP_DIR=${PREP_DIR:?set PREP_DIR to the run state directory}
V=${1:?variant} S=${2:?shadow experts}
OUT=$PREP_DIR/debug-serve-nosa-$V
LOG=$PREP_DIR/debug-nosa-$V.log
rm -rf "$OUT"; mkdir -p "$OUT"
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$OUT/measure.txt"; }
cards() { nvidia-smi --query-gpu=index,memory.used,memory.free,power.limit --format=csv,noheader | tr '\n' ';'; }
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .; }

[ "$(apps)" = 0 ] || { say "REFUSED: cards occupied: $(cards)"; exit 2; }
say "start variant=$V EP_SHADOW_EXPERTS=$S cards: $(cards)"
P5SKIP=1; [ "${THROUGH_COMPILE:-0}" = 1 ] && P5SKIP=0
(cd "$PREP_DIR" && NOSA=1 SHADOW=$S VARIANT=$V SKIP_P5_FORECAST=$P5SKIP bash "$SCRIPT_DIR/prep.sh" debug > "$LOG" 2>&1) &
prep=$!

pid= run=
until [ -n "$pid" ]; do
  kill -0 $prep 2>/dev/null || { say "prep exited before launch: $(tail -3 "$LOG" | tr '\n' ' ')"; exit 1; }
  pid=$(grep -oP 'PHASE start pid=\K[0-9]+' "$LOG" | head -1); run=$(grep -oP 'PHASE start pid=[0-9]+ run=\K\S+' "$LOG" | head -1)
  sleep 2
done
say "launched pid=$pid run=$run"
through=
if [ "${THROUGH_COMPILE:-0}" = 1 ]; then
  fc=$(grep -a -m1 '^p5 forecast:' "$LOG")
  wm=$(printf '%s' "$fc" | grep -oP '\b\K[0-9]+(?= will measure)')
  say "${fc:-p5 forecast: (none in prep log)}"
  if [ "$wm" = 0 ]; then through=1; say "P5 forecast 0 will measure: continuing through P5 to Compile model forwards"
  else say "P5 forecast will measure ${wm:-?}: stopping at before tuning (no retune)"; fi
fi

hit= stuck= cat_t0=
while kill -0 "$pid" 2>/dev/null; do
  if [ -z "$through" ] && grep -aq 'before tuning' "$run/export.log" 2>/dev/null; then hit=1; break; fi
  if [ -n "$through" ] && grep -aqE '(OK|FAILED) *\] Compile model forwards' "$run/export.log" 2>/dev/null; then hit=1; break; fi
  if [ -n "${STUCK_S:-}" ]; then
    if [ -z "$cat_t0" ] && grep -aq 'STARTED  \] Construct graph catalog' "$run/export.log" 2>/dev/null; then
      cat_t0=$(date +%s); say "Construct graph catalog started"
    fi
    if [ -n "$cat_t0" ] && [ $(( $(date +%s) - cat_t0 )) -ge "$STUCK_S" ]; then stuck=1; break; fi
  fi
  sleep 0.5
done
if [ -n "$hit" ]; then
  snap=$(cards)
  kill -TERM -- "-$pid" 2>/dev/null
  say "before-tuning snapshot (nvidia-smi index,used,free,limit): $snap"
  grep -a -E 'Resident model tensors|Construct graph catalog\.  |Graph operand allocation|before tuning|after releasing|Compile model forwards|Tune|P5' "$run/export.log" | tr '\r' '\n' | grep -a -v '^b12x ' | grep -a -E '\[ *(OK|FAILED)|before tuning|after releasing' | tee -a "$OUT/measure.txt"
  grep -a -A2 'Graph operand allocation' "$run/export.log" | tail -2 | tee -a "$OUT/measure.txt"
  say "SIGTERM sent to process group $pid"
elif [ -n "$stuck" ]; then
  snap=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader | tr '\n' ';')
  kill -TERM -- "-$pid" 2>/dev/null
  say "STUCK: Construct graph catalog not complete after ${STUCK_S}s; snapshot (index,used,util,draw): $snap"
  say "last log line: $(tail -c 400 "$run/export.log" | tr '\r' '\n' | grep -a . | tail -1)"
  say "SIGTERM sent to process group $pid"
else
  say "flare exited before the before-tuning line: $(grep -a -E 'FAILED|Error' "$run/export.log" | tail -3 | tr '\n' ' ')"
fi
for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
kill -0 "$pid" 2>/dev/null && { kill -KILL -- "-$pid" 2>/dev/null; say "SIGKILL process group $pid"; }
wait $prep
say "prep rc=$? $(tail -1 "$LOG")"
for _ in $(seq 120); do [ "$(apps)" = 0 ] && break; sleep 1; done
for i in 1 2 3 4 5; do say "reading $i apps=$(apps) $(cards) listen18469=$(ss -ltn | grep -c ':18469 ')"; sleep 2; done
# c137689: a catalog spin can keep the cards at 100% util with no process after the stop; wait (<=20 min) for util 0.
busy() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk '$1!=0{b=1} END{exit !b}'; }
t0=$(date +%s)
while busy && [ $(( $(date +%s) - t0 )) -lt 1200 ]; do sleep 10; done
if busy; then say "CARDS STILL BUSY after 1200 s: $(nvidia-smi --query-gpu=index,utilization.gpu,power.draw --format=csv,noheader | tr '\n' ';')"
else say "cards util 0 after $(( $(date +%s) - t0 )) s: $(nvidia-smi --query-gpu=index,utilization.gpu,power.draw,pstate --format=csv,noheader | tr '\n' ';')"; fi
cp "$run/export.log" "$LOG" "$OUT/" 2>/dev/null
