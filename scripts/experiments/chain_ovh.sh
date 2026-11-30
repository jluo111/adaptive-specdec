#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# (1) Attribute the AR deployment overhead on 8B. (2) Repeats of the v3.1 policy. GPUs 0-3.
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
HASD=1
healthy() { for g in 0 1 2 3; do curl -sf -m 5 -o /dev/null http://127.0.0.1:$((8400+g))/health || return 1; [ "$HASD" = 0 ] || curl -sf -m 5 -o /dev/null http://127.0.0.1:$((8300+g))/health || return 1; done; }
(until grep -q "OVH+REPEATS ALL DONE" "$LOG"; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg) $(vmstat 1 2 | tail -1)"; sleep 4; done > "$ROOT/results/overnight/host_vmstat_chain_ovh.log" 2>&1 &)
variant() {  # name stock(0/1) mem resident_drafter(0/1)
  local name=$1 stock=$2 mem=$3 dr=$4 D="$ROOT/results/fleet/ovh_$1"
  unset STOCK_AR RESIDENT_DRAFTER NO_DRAFTER; export VERIFIER_MEM=$mem; HASD=$dr
  if [ "$stock" = 1 ]; then export STOCK_AR=1; [ "$dr" = 1 ] && export RESIDENT_DRAFTER=1; else [ "$dr" = 0 ] && export NO_DRAFTER=1; fi
  if start_fleet "$D"; then run phased "$D" "ph_ar|routing|V,V,V,V"; fi
  bash scripts/fleet_down.sh "$D" >/dev/null 2>&1; say "OVH $name DONE"; }
variant stock_m90        1 0.9 0
variant stock_m60        1 0.6 0
variant stock_m60_dr     1 0.6 1
variant proposer_m90     0 0.9 0
variant proposer_m60     0 0.6 0
variant proposer_m60_dr  0 0.6 1
unset STOCK_AR RESIDENT_DRAFTER NO_DRAFTER VERIFIER_MEM; HASD=1; say "OVH ALL DONE"

# ---------- repeats of v3.1 (same settings as the first runs) ----------
P3='{"slow":"probe3","min_interval":60,"window":30,"settle":15,"margin":0.05}'; T3='{"slow":"probe3","settle":20,"margin":0.05}'
F="$ROOT/results/fleet/f9"
if start_fleet "$F"; then
  for r in 2 3; do
    run phased "$F" "ph_adaptive_v31_r$r|adaptive|V,V,V,D|$P3"
    run trace "$F" "hv_adaptive_v31_r$r|adaptive|V,V,V,D|$T3"
    export START=24 WIN=25 SPD=1.25; run trace "$F" "lt_adaptive_v31_fromAR_r$r|adaptive|V,V,V,V|$T3"; unset START WIN SPD
  done
  say "REPEATS 8B DONE"
fi
bash scripts/fleet_down.sh "$F" >/dev/null 2>&1
export TARGET_DIR=$M/Qwen3-14B DRAFT_DIR=$M/Qwen3-0.6B TOK=$M/Qwen3-14B NLOW=1600 NHIGH=6000 VERIFIER_MEM=0.80 DRAFTER_MEM=0.08
Q="$ROOT/results/fleet/q14e"
if start_fleet "$Q"; then
  for r in 2 3; do run phased "$Q" "ph_adaptive_v31_r$r|adaptive|V,V,V,D|{\"slow\":\"probe3\",\"min_interval\":60,\"window\":30,\"settle\":30,\"margin\":0.05}"; done
  say "REPEATS 14B DONE"
fi
bash scripts/fleet_down.sh "$Q" >/dev/null 2>&1
say "OVH+REPEATS ALL DONE; my GPU processes: $(mine)"
