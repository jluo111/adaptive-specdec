#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Third chain: stock-AR controls and validation of slow="probe3" (added after the multi-agent review).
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
healthy() { for g in 0 1 2 3; do curl -sf -m 5 -o /dev/null http://127.0.0.1:$((8400+g))/health || return 1; [ "${STOCK_AR:-0}" = 1 ] || curl -sf -m 5 -o /dev/null http://127.0.0.1:$((8300+g))/health || return 1; done; }
P3='{"slow":"probe3","min_interval":60,"window":30,"settle":15,"margin":0.05}'
T3='{"slow":"probe3","settle":20,"margin":0.05}'
say "chain 3: waiting for the follow-up chain"
until grep -q "FOLLOWUP ALL DONE" "$LOG" || ! pgrep -f "scripts/overnight2.sh" >/dev/null; do sleep 30; done; sleep 20
# ---------- a. 8B stock vLLM AR (no proposer, 90% memory), least-loaded routing ----------
F="$ROOT/results/fleet/f6_stock"; export STOCK_AR=1
if start_fleet "$F"; then
  run phased "$F" "ph_stock_ar|routing|V,V,V,V"
  export START=24 WIN=25 SPD=1.25; run trace "$F" "lt_stock_ar|routing|V,V,V,V"; unset START WIN SPD
  run trace "$F" "hv_stock_ar|routing|V,V,V,V"
  say "CHAIN3 a DONE"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1; unset STOCK_AR
# ---------- b. 8B probe3 ----------
F="$ROOT/results/fleet/f7"
if start_fleet "$F"; then
  run trace "$F" "hv_adaptive_v3|adaptive|V,V,V,D|$T3"
  export START=24 WIN=25 SPD=1.25; run trace "$F" "lt_adaptive_v3_fromAR|adaptive|V,V,V,V|$T3"; unset START WIN SPD
  run phased "$F" "ph_adaptive_v3|adaptive|V,V,V,D|$P3"
  say "CHAIN3 b DONE"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
# ---------- c. 14B: stock AR, then probe3 ----------
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B TOK=$M/Qwen3-14B NLOW=1600 NHIGH=6000
Q="$ROOT/results/fleet/q14_stock"; export STOCK_AR=1
if start_fleet "$Q"; then run phased "$Q" "ph_stock_ar|routing|V,V,V,V"; say "CHAIN3 c1 DONE"; fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1; unset STOCK_AR
Q="$ROOT/results/fleet/q14c"; export VERIFIER_MEM=0.80 DRAFTER_MEM=0.08
if start_fleet "$Q"; then run phased "$Q" 'ph_adaptive_v3|adaptive|V,V,V,D|{"slow":"probe3","min_interval":60,"window":30,"settle":30,"margin":0.05}'; say "CHAIN3 c2 DONE"; fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1
say "CHAIN3 ALL DONE; my GPU processes: $(mine)"
