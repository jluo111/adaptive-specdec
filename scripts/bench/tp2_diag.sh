#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Does a 2-GPU (tensor parallel) vLLM engine start? Usage: tp2_diag.sh <tag> [ENV=val ...]
TAG=$1; shift; D="$ROOT/results/baseline_qwen32tp2/diag"; mkdir -p "$D"
export HF_HUB_OFFLINE=1
env "$@" CUDA_VISIBLE_DEVICES=0,1 vllm serve $M/Qwen3-0.6B --served-model-name t --port 8690 --tensor-parallel-size 2 --max-model-len 2048 --gpu-memory-utilization 0.3 ${EXTRA:-} > "$D/$TAG.log" 2>&1 &
P=$!; ok=no
for i in $(seq 1 36); do sleep 5; curl -sf -o /dev/null http://127.0.0.1:8690/health && { ok=yes; break; }; kill -0 $P 2>/dev/null || break; done
echo "$TAG: healthy=$ok after $((i*5))s; last log line: $(tail -1 "$D/$TAG.log" | cut -c1-150)"
pkill -P $P 2>/dev/null; kill $P 2>/dev/null; sleep 5
for q in $(pgrep -u "$(id -un)" -f "VLLM:[:]"); do kill -9 "$q" 2>/dev/null; done; kill -9 $P 2>/dev/null; sleep 3
