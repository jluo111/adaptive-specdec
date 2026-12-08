#!/usr/bin/env bash
# How long does a role change take to reach a verifier?
#
# Starts one verifier GPU and one drafter GPU, keeps a steady closed-loop load on the verifier, and switches the
# verifier's drafter list off and on by rewriting its control file exactly as the controller does in
# Fleet.apply_roles() (write a temporary file, then rename). The plug-in logs every decode step, so the log shows
# when drafts stop after "off" and when the first drafts are used after "on".
#
# Usage: bash scripts/profile/role_switch_latency.sh [gpus, default "0,1"] [switches each way, default 10] [concurrency, default 16]
# Output: results/profiling/role_switch/ (toggles.jsonl, proposer_gpu<N>.jsonl) and a summary on stdout.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
set -uo pipefail
GPUS="${1:-0,1}"; N="${2:-10}"; CONC="${3:-16}"
IFS=',' read -r GV GD <<< "$GPUS"
[ -n "${GD:-}" ] || { echo "need two GPUs: one verifier, one drafter" >&2; exit 1; }
DIR="$ROOT/results/profiling/role_switch"; mkdir -p "$DIR"
rm -f "$DIR"/proposer_gpu*.jsonl "$DIR/toggles.jsonl" "$DIR/events.jsonl"
export HF_HUB_OFFLINE=1
CTL=""; LOAD=""
trap 'kill $CTL $LOAD 2>/dev/null; bash "$ROOT/scripts/fleet_down.sh" "$DIR" >/dev/null 2>&1' EXIT

echo "[1/4] starting the engines on GPUs $GPUS"
STATS=1 VERIFIER_MEM=${VERIFIER_MEM:-0.80} DRAFTER_MEM=${DRAFTER_MEM:-0.12} bash "$ROOT/scripts/fleet_up.sh" "$GPUS" "$DIR" || exit 1

echo "[2/4] router in static mode: GPU $GV verifies, GPU $GD drafts"
python -m specdec.controller --gpus "$GPUS" --roles V,D --mode static --dir "$DIR" --port 8500 > "$DIR/controller.log" 2>&1 &
CTL=$!
until curl -sf http://127.0.0.1:8500/health >/dev/null 2>&1; do sleep 0.5; done

echo "[3/4] steady load ($CONC concurrent requests), then $N switches off and on"
vllm bench serve --backend vllm --base-url http://127.0.0.1:8500 --model llama8b --tokenizer "${TOK:-$M/Llama-3.1-8B-Instruct}" \
  --temperature 0 --seed 42 --num-warmups 0 --disable-tqdm --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" \
  --spec-bench-output-len 512 --num-prompts 100000 --max-concurrency "$CONC" --request-rate inf > "$DIR/load.log" 2>&1 &
LOAD=$!
sleep 30
python - "$DIR" "$GV" "$GD" "$N" <<'EOF'
import json, os, sys, time
d, gv, gd, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
path = f"{d}/drafters_gpu{gv}"; url = f"http://127.0.0.1:{8300 + int(gd)}"
log = open(f"{d}/toggles.jsonl", "w", buffering=1)
def write(urls):                       # same steps as Fleet.apply_roles() in specdec/controller.py
    tmp = path + ".tmp"; json.dump(urls, open(tmp, "w")); os.replace(tmp, path)
    log.write(json.dumps({"t": time.time(), "on": bool(urls)}) + "\n")
for i in range(n):
    write([]); time.sleep(10 + 0.37 * (i % 3))        # off; the odd sleeps spread the switches over the 0.5 s polling period
    write([url]); time.sleep(15 + 0.23 * (i % 4))     # on
EOF
kill $LOAD 2>/dev/null; LOAD=""

echo "[4/4] summary"
python "$ROOT/scripts/profile/summarize_role_switch.py" "$DIR" "$GV"
