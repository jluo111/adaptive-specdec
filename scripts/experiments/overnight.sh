#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Unattended overnight run (2026-11-22). GPUs 0-3 only. Every stage writes a marker line to the master log.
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

# ---------- stage 1: Qwen3-14B, take over the running fleet after its 4 fixed configurations ----------
Q="$ROOT/results/fleet/q14"
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B VERIFIER_MEM=0.80 DRAFTER_MEM=0.08 TOK=$M/Qwen3-14B NLOW=1600 NHIGH=6000
say "stage 1: waiting for the 14B fixed configurations"
until [ "$(grep -c 'phase3_low_c32 done' "$Q/phased.log" 2>/dev/null)" -ge 4 ] || ! pgrep -f "fleet_phased.sh $Q" >/dev/null; do sleep 10; done
for p in $(pgrep -f "bash -c TARGET_DIR=$M/Qwen3-14B"); do kill "$p" 2>/dev/null; done
for p in $(pgrep -f "fleet_phased.sh $Q"); do kill "$p" 2>/dev/null; done
for p in $(pgrep -f "vllm bench serve"); do kill "$p" 2>/dev/null; done
[ -f "$Q/controller.pid" ] && kill "$(cat "$Q/controller.pid")" 2>/dev/null
[ -d "$Q/bench_ph_adaptive" ] && mv "$Q/bench_ph_adaptive" "$Q/bench_ph_adaptive.partial_oldpolicy"
say "14B fixed configs finished: $(grep -c 'phase3_low_c32 done' "$Q/phased.log") of 4; chain taken over"; sleep 60
healthy || { say "14B fleet not healthy at takeover; restarting"; bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1; start_fleet "$Q"; }
run phased "$Q" "ph_adaptive_v2|adaptive|V,V,V,D|$PROBE"
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1; say "STAGE 1 DONE"
unset TARGET_DIR DRAFT_DIR VERIFIER_MEM DRAFTER_MEM TOK NLOW NHIGH

# ---------- stage 2: Llama 8B phased: static 2+2 and the new adaptive ----------
F="$ROOT/results/fleet/f4"
if start_fleet "$F"; then
  run phased "$F" "ph_static_2v2d|static|V,V,D,D"
  run phased "$F" "ph_adaptive_v2|adaptive|V,V,V,D|$PROBE"
  say "STAGE 2 DONE"
  # ---------- stage 3: Azure trace, light then heavy ----------
  export START=24 WIN=25 SPD=1.25
  run trace "$F" "lt_static_2v2d|static|V,V,D,D"
  run trace "$F" "lt_adaptive_v2|adaptive|V,V,V,D"
  unset START WIN SPD
  run trace "$F" "hv_adaptive_v2|adaptive|V,V,V,D"
  say "STAGE 3 DONE"
  # ---------- stage 4: repeats of the phased comparison ----------
  for r in 2 3; do
    run phased "$F" "ph_ar_r$r|static|V,V,V,V"
    run phased "$F" "ph_static_3v1d_r$r|static|V,V,V,D"
    run phased "$F" "ph_routing_3v1d_r$r|routing|V,V,V,D"
    run phased "$F" "ph_adaptive_v2_r$r|adaptive|V,V,V,D|$PROBE"
    say "STAGE 4 repeat $r DONE"
  done
else say "stage 2-4 skipped: no fleet"; fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
say "ALL DONE; my GPU processes: $(mine)"
