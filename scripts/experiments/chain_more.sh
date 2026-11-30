#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Chain: (A) 8B long-output workload, (B) BurstGPT conversation log on 14B, (C) BurstGPT on 8B. GPUs 0-3.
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
(while pgrep -f "scripts/chain_more.sh" >/dev/null; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(vmstat 1 2 | tail -1)"; sleep 4; done > "$ROOT/results/overnight/host_vmstat_chain_more.log" 2>&1 &)
BG=$DS/burstgpt/BurstGPT_without_fails_1.csv
model_8b()  { unset TARGET_DIR DRAFT_DIR TOK VERIFIER_MEM DRAFTER_MEM; T3='{"slow":"probe3","settle":20,"margin":0.05}'; }
model_14b() { export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B TOK=$M/Qwen3-14B; T3='{"slow":"probe3","settle":30,"margin":0.05}'; }
one_set() {  # <stock dir> <fleet dir> <label>   (light / heavy functions must be defined by the caller)
  local QS=$1 QF=$2 LABEL=$3
  export STOCK_AR=1; unset VERIFIER_MEM DRAFTER_MEM
  if start_fleet "$QS"; then light; run trace "$QS" "lt_stock_ar|routing|V,V,V,V"; heavy; run trace "$QS" "hv_stock_ar|routing|V,V,V,V"; fi
  bash scripts/fleet_down.sh "$QS" >/dev/null 2>&1; unset STOCK_AR
  [ -n "${TARGET_DIR:-}" ] && export VERIFIER_MEM=0.80 DRAFTER_MEM=0.08
  if start_fleet "$QF"; then
    light; run trace "$QF" "lt_static_3v1d|static|V,V,V,D"; run trace "$QF" "lt_static_2v2d|static|V,V,D,D"; run trace "$QF" "lt_adaptive_v31|adaptive|V,V,V,D|$T3"
    heavy; run trace "$QF" "hv_adaptive_v31|adaptive|V,V,V,D|$T3"; run trace "$QF" "hv_static_3v1d|static|V,V,V,D"
  fi
  bash scripts/fleet_down.sh "$QF" >/dev/null 2>&1; say "MORE $LABEL DONE"; }

# ---------- A. 8B, long outputs (Azure arrivals, input <= 256, output = 4x trace clipped to 64-1024) ----------
model_8b; export MAXIN=256 OUTMULT=4 MINOUT=64 MAXOUT=1024; unset REPLAY_EXTRA
light() { export START=24 WIN=7.2 SPD=0.36; }; heavy() { export START=0 WIN=17.2 SPD=0.72; }
one_set "$ROOT/results/fleet/f8L_stock" "$ROOT/results/fleet/f8L" "A 8B long-output"

# ---------- B. 14B, BurstGPT conversation log (real arrivals and real lengths) ----------
model_14b; unset OUTMULT MINOUT; export MAXIN=2500 MAXOUT=1024
light() { export REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 1 --bg-duration 1200"; }
heavy() { export REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 2 --bg-duration 1200"; }
one_set "$ROOT/results/fleet/q14B_stock" "$ROOT/results/fleet/q14B" "B 14B BurstGPT"

# ---------- C. 8B, BurstGPT conversation log ----------
model_8b
light() { export REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 2 --bg-duration 1200"; }
heavy() { export REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 4 --bg-duration 1200"; }
one_set "$ROOT/results/fleet/f8B_stock" "$ROOT/results/fleet/f8B" "C 8B BurstGPT"
say "MORE ALL DONE; my GPU processes: $(mine)"
