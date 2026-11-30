#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Replay the Azure conversation trace through the router for several configurations on a running fleet.
# Usage: fleet_trace.sh <fleet dir> <gpus> "<name|mode|roles[|policy json]>" ...
set -uo pipefail
D=$1; GPUS=$2; shift 2
export HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT"
URL=http://127.0.0.1:8500; START=${START:-0}; WIN=${WIN:-58.4}; SPD=${SPD:-2.5}; MAXIN=${MAXIN:-1024}
for cfg in "$@"; do IFS='|' read -r NAME MODE ROLES POLICY <<< "$cfg"
  [ -f "$D/controller.pid" ] && kill "$(cat "$D/controller.pid")" 2>/dev/null; sleep 1
  for g in ${GPUS//,/ }; do rm -f "$D/disable_gpu$g"; done; rm -f "$D/events.jsonl"
  nohup python -m specdec.controller --gpus $GPUS --roles $ROLES --mode $MODE --dir "$D" --port 8500 ${POLICY:+--policy "$POLICY"} > "$D/controller_$NAME.log" 2>&1 &
  echo $! > "$D/controller.pid"; until curl -sf $URL/health >/dev/null 2>&1; do sleep 0.5; done; sleep 2
  OUT="$D/trace_$NAME"; mkdir -p "$OUT"; echo "[$(date '+%T')] start $NAME"
  python "$ROOT/scripts/profile/replay_trace.py" --url $URL --start-min $START --window-min $WIN --speedup $SPD --max-in $MAXIN ${OUTMULT:+--out-mult $OUTMULT} ${MINOUT:+--min-out $MINOUT} ${MAXOUT:+--max-out $MAXOUT} ${TOK:+--tokenizer "$TOK"} ${REPLAY_EXTRA:-} --out "$OUT" 2>&1 | grep -v Warning
  cp "$D/events.jsonl" "$OUT/events.jsonl"; echo "[$(date '+%T')] done $NAME"
done
kill "$(cat "$D/controller.pid")" 2>/dev/null; echo "=== TRACE DONE"
