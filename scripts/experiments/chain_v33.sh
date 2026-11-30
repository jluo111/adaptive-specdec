#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Hardware validation of v3.3 (= v3.2 + judge_equal_load). Runs after chain_v32rep.sh. GPUs 0-3.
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
until grep -q "V32REP ALL DONE" "$LOG" || ! pgrep -f "bash scripts/chain_v32rep.sh" >/dev/null; do sleep 30; done; sleep 20
(until grep -q "V33 ALL DONE" "$LOG"; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(vmstat 1 2 | tail -1)"; sleep 4; done > "$ROOT/results/overnight/host_vmstat_chain_v33.log" 2>&1 &)
BG=$DS/burstgpt/BurstGPT_without_fails_1.csv
clear_env() { unset START WIN SPD REPLAY_EXTRA MAXIN MAXOUT OUTMULT MINOUT; }
longout() { clear_env; export MAXIN=256 OUTMULT=4 MINOUT=64 MAXOUT=1024; }
X='"table_override":true,"judge_equal_load":true'
# ---------- 14B ----------
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B TOK=$M/Qwen3-14B VERIFIER_MEM=0.80 DRAFTER_MEM=0.08
T33="{\"slow\":\"probe3\",\"settle\":30,\"margin\":0.05,$X}"
Q="$ROOT/results/fleet/q14v33"
if start_fleet "$Q"; then
  for r in 1 2 3; do longout; export START=24 WIN=3.6 SPD=0.18; run trace "$Q" "long_lt_adaptive_v33_r$r|adaptive|V,V,V,D|$T33"; done
  longout; export START=0 WIN=8.6 SPD=0.36; run trace "$Q" "long_hv_adaptive_v33|adaptive|V,V,V,D|$T33"
  clear_env; export MAXIN=2500 MAXOUT=1024 REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 1 --bg-duration 1200"
  run trace "$Q" "bg_lt_adaptive_v33|adaptive|V,V,V,D|$T33"
  clear_env; export NLOW=1600 NHIGH=6000
  run phased "$Q" "ph_adaptive_v33|adaptive|V,V,V,D|{\"slow\":\"probe3\",\"min_interval\":60,\"window\":30,\"settle\":30,\"margin\":0.05,$X}"
  unset NLOW NHIGH; say "V33 14B DONE"
fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1
# ---------- 8B (verifier 80%, drafter 12%) ----------
unset TARGET_DIR DRAFT_DIR TOK; export VERIFIER_MEM=0.80 DRAFTER_MEM=0.12
T33="{\"slow\":\"probe3\",\"settle\":20,\"margin\":0.05,$X}"
F="$ROOT/results/fleet/f8v33"
if start_fleet "$F"; then
  for r in 1 2 3; do longout; export START=24 WIN=7.2 SPD=0.36; run trace "$F" "long_lt_adaptive_v33_r$r|adaptive|V,V,V,D|$T33"; done
  longout; export START=0 WIN=17.2 SPD=0.72; run trace "$F" "long_hv_adaptive_v33|adaptive|V,V,V,D|$T33"
  clear_env; run phased "$F" "ph_adaptive_v33|adaptive|V,V,V,D|{\"slow\":\"probe3\",\"min_interval\":60,\"window\":30,\"settle\":15,\"margin\":0.05,$X}"
  clear_env; run trace "$F" "hv_adaptive_v33|adaptive|V,V,V,D|$T33"
  export START=24 WIN=25 SPD=1.25; run trace "$F" "lt_adaptive_v33_fromAR|adaptive|V,V,V,V|$T33"
  clear_env; say "V33 8B DONE"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
say "V33 ALL DONE; my GPU processes: $(mine)"
