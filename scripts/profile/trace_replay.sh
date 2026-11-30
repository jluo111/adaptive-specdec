#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Usage: trace_replay.sh <config: ar|draft_k3> <gpu> [start_min] [window_min] [speedup]
set -uo pipefail
CONFIG=$1; GPU=$2; START=${3:-0}; WIN=${4:-20}; SPD=${5:-2}; MAXIN=${6:-3500}; TAG=${7:-}
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
OUT="$ROOT/results/profiling/trace_replay/${CONFIG}${TAG}"; mkdir -p "$OUT"; PORT=$((8200+GPU)); URL=http://127.0.0.1:$PORT
SPEC=(); [ "$CONFIG" = draft_k3 ] && SPEC=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$M/Llama-3.2-1B-Instruct\",\"num_speculative_tokens\":3}")
vllm serve "$M/Llama-3.1-8B-Instruct" --served-model-name llama8b --port $PORT --max-model-len 4096 --gpu-memory-utilization 0.9 --max-num-seqs 128 "${SPEC[@]}" > "$OUT/server.log" 2>&1 &
PID=$!; until curl -sf $URL/health >/dev/null 2>&1; do sleep 2; kill -0 $PID 2>/dev/null || { echo "server died"; exit 1; }; done
nvidia-smi dmon -i "$GPU" -s um -d 1 -o T > "$OUT/gpu_dmon.log" 2>&1 & DMON=$!
echo "[$(date '+%T')] server ready, replaying"
python "$ROOT/scripts/profile/replay_trace.py" --url $URL --start-min $START --window-min $WIN --speedup $SPD --max-in $MAXIN --out "$OUT" 2>&1 | grep -v Warning
kill $PID $DMON 2>/dev/null; echo "[$(date '+%T')] === REPLAY FINISHED $CONFIG"
