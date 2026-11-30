#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Repeats (runs 2 and 3) of the v3.2 policy on 14B and 8B, same scenarios and settings as chain_v32.sh. GPUs 0-3.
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
(until grep -q "V32REP ALL DONE" "$LOG"; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(vmstat 1 2 | tail -1)"; sleep 4; done > "$ROOT/results/overnight/host_vmstat_chain_v32rep.log" 2>&1 &)
BG=$DS/burstgpt/BurstGPT_without_fails_1.csv
clear_env() { unset START WIN SPD REPLAY_EXTRA MAXIN MAXOUT OUTMULT MINOUT; }
longout() { clear_env; export MAXIN=256 OUTMULT=4 MINOUT=64 MAXOUT=1024; }
# ---------- 14B ----------
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B TOK=$M/Qwen3-14B VERIFIER_MEM=0.80 DRAFTER_MEM=0.08
T32='{"slow":"probe3","settle":30,"margin":0.05,"table_override":true}'
Q="$ROOT/results/fleet/q14v32b"
if start_fleet "$Q"; then
  for r in 2 3; do
    longout; export START=24 WIN=3.6 SPD=0.18;  run trace "$Q" "long_lt_adaptive_v32_r$r|adaptive|V,V,V,D|$T32"
    longout; export START=0 WIN=8.6 SPD=0.36;   run trace "$Q" "long_hv_adaptive_v32_r$r|adaptive|V,V,V,D|$T32"
    clear_env; export MAXIN=2500 MAXOUT=1024 REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 1 --bg-duration 1200"
    run trace "$Q" "bg_lt_adaptive_v32_r$r|adaptive|V,V,V,D|$T32"
    clear_env; export NLOW=1600 NHIGH=6000
    run phased "$Q" "ph_adaptive_v32_r$r|adaptive|V,V,V,D|{\"slow\":\"probe3\",\"min_interval\":60,\"window\":30,\"settle\":30,\"margin\":0.05,\"table_override\":true}"
    unset NLOW NHIGH
  done
  say "V32REP 14B DONE"
fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1
# ---------- 8B (verifier 80%, drafter 12%) ----------
unset TARGET_DIR DRAFT_DIR TOK; export VERIFIER_MEM=0.80 DRAFTER_MEM=0.12
T32='{"slow":"probe3","settle":20,"margin":0.05,"table_override":true}'
F="$ROOT/results/fleet/f8v32b"
if start_fleet "$F"; then
  for r in 2 3; do
    longout; export START=24 WIN=7.2 SPD=0.36;  run trace "$F" "long_lt_adaptive_v32_r$r|adaptive|V,V,V,D|$T32"
    longout; export START=0 WIN=17.2 SPD=0.72;  run trace "$F" "long_hv_adaptive_v32_r$r|adaptive|V,V,V,D|$T32"
    clear_env; run phased "$F" "ph_adaptive_v32_r$r|adaptive|V,V,V,D|{\"slow\":\"probe3\",\"min_interval\":60,\"window\":30,\"settle\":15,\"margin\":0.05,\"table_override\":true}"
    clear_env; run trace "$F" "hv_adaptive_v32_r$r|adaptive|V,V,V,D|$T32"
    export START=24 WIN=25 SPD=1.25; run trace "$F" "lt_adaptive_v32_fromAR_r$r|adaptive|V,V,V,V|$T32"
    clear_env
  done
  say "V32REP 8B DONE"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
say "V32REP ALL DONE; my GPU processes: $(mine)"
