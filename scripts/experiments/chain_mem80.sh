#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Middle memory split for 8B: verifier 80%, drafter 12%. Does it keep both the high-load and the long-input results?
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
(until grep -q "MEM80 ALL DONE" "$LOG"; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(vmstat 1 2 | tail -1)"; sleep 4; done > "$ROOT/results/overnight/host_vmstat_chain_mem80.log" 2>&1 &)
T3='{"slow":"probe3","settle":20,"margin":0.05}'; P3='{"slow":"probe3","min_interval":60,"window":30,"settle":15,"margin":0.05}'
BG=$DS/burstgpt/BurstGPT_without_fails_1.csv
export VERIFIER_MEM=0.80 DRAFTER_MEM=0.12
F="$ROOT/results/fleet/m80"
if start_fleet "$F"; then
  run phased "$F" "ph_ar|routing|V,V,V,V"; run phased "$F" "ph_static_3v1d|static|V,V,V,D"; run phased "$F" "ph_adaptive_v31|adaptive|V,V,V,D|$P3"
  export START=24 WIN=25 SPD=1.25
  run trace "$F" "lt_static_3v1d|static|V,V,V,D"; run trace "$F" "lt_adaptive_v31_fromAR|adaptive|V,V,V,V|$T3"
  unset START WIN SPD; export MAXIN=2500 MAXOUT=1024 REPLAY_EXTRA="--format burstgpt --trace $BG --bg-n 3000 --bg-k 2 --bg-duration 1200"
  run trace "$F" "bg_lt_static_3v1d|static|V,V,V,D"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
say "MEM80 ALL DONE; my GPU processes: $(mine)"
