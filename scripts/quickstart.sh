#!/usr/bin/env bash
# Smallest end-to-end run: bring up a fleet, run the adaptive controller, replay a few minutes of the
# Azure conversation trace through it, print a summary, and shut everything down.
#
# Usage: bash scripts/quickstart.sh [gpus, default "0,1"] [replay length in minutes, default 4]
#   With two GPUs the fleet starts as one verifier GPU and one drafter GPU.
#   With four GPUs ("0,1,2,3") it starts as three verifier GPUs and one drafter GPU, as in our experiments.
# Needs: the core models and data (scripts/download_models.sh core, scripts/download_data.sh core).
# The slow loop changes roles at most once every 180 s, so a short run shows at most one role change.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -uo pipefail
GPUS="${1:-0,1}"; MINUTES="${2:-4}"
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
[ "$N" -ge 2 ] || { echo "need at least two GPUs (one verifier, one drafter)" >&2; exit 1; }
# Light load: the trace is slowed to about 1.9 requests per second for each verifier GPU.
read -r ROLES SPD WIN < <(python - "$N" "$MINUTES" <<'EOF'
import sys
n, minutes = int(sys.argv[1]), float(sys.argv[2]); spd = round(0.3 * (n - 1), 3)
print(",".join(["V"] * (n - 1) + ["D"]), spd, round(minutes * spd, 3))
EOF
)
DIR="$ROOT/results/fleet/quickstart"
POLICY='{"slow":"probe3","settle":20,"margin":0.05,"table_override":true,"judge_equal_load":true,"abort_equal_load":true}'

echo "[1/4] starting a resident verifier and a resident drafter on each of GPUs $GPUS (about a minute)"
VERIFIER_MEM=${VERIFIER_MEM:-0.80} DRAFTER_MEM=${DRAFTER_MEM:-0.12} bash "$ROOT/scripts/fleet_up.sh" "$GPUS" "$DIR" || exit 1
trap 'bash "$ROOT/scripts/fleet_down.sh" "$DIR" >/dev/null 2>&1' EXIT

echo "[2/4] replaying the Azure trace through the router for $MINUTES minutes (roles at start: $ROLES)"
START=24 WIN="$WIN" SPD="$SPD" MAXIN=1024 \
  bash "$ROOT/scripts/fleet_trace.sh" "$DIR" "$GPUS" "quickstart|adaptive|$ROLES|$POLICY" || exit 1

echo "[3/4] summary"
python "$ROOT/scripts/bench/analyze_fleet_trace.py" "$DIR" quickstart
python - "$DIR" <<'EOF'
import json, sys
d = sys.argv[1]; ev = [json.loads(l) for l in open(f"{d}/trace_quickstart/events.jsonl")]
moves = [e for e in ev if e["event"] == "roles" and e["why"] != "init"]
hit = miss = pend = 0
for g in range(16):
    try: c = json.load(open(f"{d}/counters_gpu{g}")); hit += c["hit"]; miss += c["miss"]; pend += c["pend"]
    except (OSError, ValueError): pass
tot = hit + miss + pend
print(f"role changes: {len(moves)}" + "".join(f"\n  {e['why']}" for e in moves))
if tot: print(f"decode steps that found drafts ready: {hit / tot:.0%} ({hit} of {tot})")
EOF

echo "[4/4] stopping the fleet; raw results are in ${DIR#$ROOT/}"
