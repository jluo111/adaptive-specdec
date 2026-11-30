#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Follow-up runs after overnight.sh finishes (controls added once the first results were in).
set -uo pipefail
cd "$ROOT"; GPUS=0,1,2,3
LOG="$ROOT/results/overnight/master.log"; say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
foreign() { nvidia-smi -i $GPUS --query-compute-apps=pid --format=csv,noheader | while read -r p; do [ -n "$p" ] && ps -o user= -p "$p"; done | grep -vc "^$(id -un)" ; }
mine() { nvidia-smi -i $GPUS --query-compute-apps=pid --format=csv,noheader | while read -r p; do [ -n "$p" ] && ps -o user= -p "$p"; done | grep -c "^$(id -un)"; }
healthy() { for g in 0 1 2 3; do curl -sf -m 5 -o /dev/null http://127.0.0.1:$((8400+g))/health && curl -sf -m 5 -o /dev/null http://127.0.0.1:$((8300+g))/health || return 1; done; }
wait_clear() { local i; for i in $(seq 1 120); do [ "$(foreign)" = 0 ] && [ "$(mine)" = 0 ] && return 0; sleep 30; done; return 1; }
start_fleet() { # dir + env already exported
  wait_clear || { say "GPUs 0-3 not free after 60 min; giving up on $1"; return 1; }
  mkdir -p "$1"; bash scripts/fleet_up.sh $GPUS "$1" > "$1/up.log" 2>&1 & local pid=$!
  local i; for i in $(seq 1 90); do sleep 10; healthy && { say "fleet up: $1"; return 0; }; kill -0 $pid 2>/dev/null || break; done
  healthy && return 0; say "fleet failed to start: $1"; bash scripts/fleet_down.sh "$1" >/dev/null 2>&1; return 1; }
run_one() { # kind(phased|trace) dir cfg   -> 0 ok, 1 invalid
  local kind=$1 d=$2 cfg=$3 name=${3%%|*}
  [ "$(foreign)" = 0 ] || { say "foreign process on GPUs 0-3 before $name"; return 1; }
  healthy || { say "fleet unhealthy before $name"; return 1; }
  say "start $kind $name"
  bash scripts/fleet_$kind.sh "$d" $GPUS "$cfg" >> "$d/$kind.log" 2>&1
  healthy || { say "fleet unhealthy after $name -> INVALID"; return 1; }
  [ "$(foreign)" = 0 ] || { say "foreign process appeared during $name -> INVALID"; return 1; }
  say "done $kind $name"; return 0; }
run() { # kind dir cfg ; retry once with a fresh fleet
  run_one "$@" && return 0
  say "retrying ${3%%|*} with a fresh fleet"; bash scripts/fleet_down.sh "$2" >/dev/null 2>&1; sleep 10
  for f in "$2"/bench_"${3%%|*}" "$2"/trace_"${3%%|*}"; do [ -d "$f" ] && mv "$f" "$f.invalid_$(date +%H%M%S)"; done
  start_fleet "$2" && run_one "$@" && return 0
  say "SKIPPED ${3%%|*} after retry"; return 1; }
PROBE='{"min_interval":60,"window":30}'

say "follow-up: waiting for the main chain"
until grep -q "ALL DONE" "$LOG" || ! pgrep -f "scripts/overnight.sh" >/dev/null; do sleep 30; done; sleep 20
# ---------- 8B: AR with least-loaded routing (control for the routing difference), adaptive started from all-V on the light trace ----------
F="$ROOT/results/fleet/f5"
if start_fleet "$F"; then
  run phased "$F" "ph_ar_ll|routing|V,V,V,V"
  export START=24 WIN=25 SPD=1.25
  run trace "$F" "lt_adaptive_v2_fromAR|adaptive|V,V,V,V"
  unset START WIN SPD
  say "FOLLOWUP 8B DONE"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
# ---------- 14B: AR with least-loaded routing ----------
Q="$ROOT/results/fleet/q14b"
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B VERIFIER_MEM=0.80 DRAFTER_MEM=0.08 TOK=$M/Qwen3-14B NLOW=1600 NHIGH=6000
if start_fleet "$Q"; then
  run phased "$Q" "ph_ar_ll|routing|V,V,V,V"
  say "FOLLOWUP 14B DONE"
fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1
say "FOLLOWUP ALL DONE; my GPU processes: $(mine)"
