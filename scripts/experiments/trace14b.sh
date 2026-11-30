#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Azure trace replay on Qwen3-14B + 0.6B (light and heavy), 4 GPUs.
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
T3='{"slow":"probe3","settle":30,"margin":0.05}'
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B TOK=$M/Qwen3-14B
light() { export START=24 WIN=12.5 SPD=0.625; }; heavy() { export START=0 WIN=30 SPD=1.25; }
(while pgrep -f "scripts/trace14b.sh" >/dev/null; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(vmstat 1 2 | tail -1)"; sleep 4; done > "$ROOT/results/overnight/host_vmstat_trace14b.log" 2>&1 &)
# ---- stock vLLM AR ----
Q="$ROOT/results/fleet/q14t_stock"; export STOCK_AR=1
if start_fleet "$Q"; then light; run trace "$Q" "lt_stock_ar|routing|V,V,V,V"; heavy; run trace "$Q" "hv_stock_ar|routing|V,V,V,V"; say "TRACE14B stock DONE"; fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1; unset STOCK_AR
# ---- our fleet ----
Q="$ROOT/results/fleet/q14t"; export VERIFIER_MEM=0.80 DRAFTER_MEM=0.08
if start_fleet "$Q"; then
  light; run trace "$Q" "lt_static_3v1d|static|V,V,V,D"; run trace "$Q" "lt_static_2v2d|static|V,V,D,D"; run trace "$Q" "lt_adaptive_v31|adaptive|V,V,V,D|$T3"
  say "TRACE14B light DONE"
  heavy; run trace "$Q" "hv_adaptive_v31|adaptive|V,V,V,D|$T3"; run trace "$Q" "hv_static_3v1d|static|V,V,V,D"; run trace "$Q" "hv_static_2v2d|static|V,V,D,D"
  say "TRACE14B heavy DONE"
fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1
say "TRACE14B ALL DONE; my GPU processes: $(mine)"
