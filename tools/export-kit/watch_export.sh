#!/usr/bin/env bash
# Read-only 5-minute watcher for one supervised export/debug-serve run (checklist item 12).
# Every WATCH_SECONDS (default 300) prints one `WATCH <utc> ...` heartbeat (free disk, last supervisor event,
# last P5 tick) and a `WATCH ALERT ...` line for each new failure-looking line in export.log since the last read;
# exits with `WATCH EXIT ...` once the supervisor writes exit.json. Run it as a notify service on ^WATCH.
#
# usage: watch_export.sh <run-dir> <receipt-dir>
# exit: 0 once <receipt-dir>/exit.json appears (prints WATCH EXIT); 2 on usage error. Runs until then.
set -u
if [ "$#" -ne 2 ]; then
  echo "usage: watch_export.sh <run-dir> <receipt-dir>" >&2
  exit 2
fi
RUN=$1 OUT=$2
EVERY=${WATCH_SECONDS:-300}
LOG=$RUN/export.log
ALERT_RE='Traceback|[A-Za-z]+Error\b|\bERROR\b|\[ *FAILED *\]|Killed|CUDA error|out of memory|Segmentation fault|core dumped|RuntimeError'
off=0
while :; do
  now=$(date -u +%FT%TZ)
  free=$(df -BG --output=avail "$RUN" 2>/dev/null | tail -1 | tr -dc 0-9)
  last_ev=$(tail -1 "$OUT/events.jsonl" 2>/dev/null | jq -c '{utc, kind, name, status, detail} | with_entries(select(.value != null))' 2>/dev/null)
  last_p5=$(tail -1 "$RUN/p5.jsonl" 2>/dev/null | jq -r '.line' 2>/dev/null | cut -c1-220)
  if [ -f "$LOG" ]; then
    size=$(stat -c %s "$LOG")
    [ "$size" -lt "$off" ] && off=0
    if [ "$size" -gt "$off" ]; then
      tail -c +"$((off + 1))" "$LOG" | head -c "$((size - off))" | grep -aE "$ALERT_RE" | head -5 | cut -c1-300 \
        | sed "s|^|WATCH ALERT $now |"
      off=$size
    fi
    log_age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  else
    log_age=-1
  fi
  echo "WATCH $now free=${free}GiB log_age=${log_age}s event=${last_ev:-none} p5=${last_p5:-none}"
  if [ -f "$OUT/exit.json" ]; then
    echo "WATCH EXIT $(jq -c '{returncode, stalled, p5_cold_stopped, wall_seconds, debug_serve}' "$OUT/exit.json")"
    exit 0
  fi
  sleep "$EVERY"
done
