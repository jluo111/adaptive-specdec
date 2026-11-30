#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Single-GPU colocated baseline for any target/draft pair.
# Usage: [TP=2] run_coloc_generic.sh <name> <gpu or gpu,gpu> <target dir> [draft dir] [k]     (no draft dir = AR)
set -uo pipefail
NAME=$1; GPU=$2; TARGET=$3; DRAFT=${4:-}; K=${5:-3}
export HF_HUB_OFFLINE=1
OUT="$ROOT/results/baseline_${SUITE:-qwen14}/$NAME"; mkdir -p "$OUT"; PORT=$((8600+${GPU%%,*}))
SPEC=(); [ -n "$DRAFT" ] && SPEC=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$K}")
CUDA_VISIBLE_DEVICES=$GPU vllm serve "$TARGET" --served-model-name tgt --port $PORT --max-model-len 4096 --gpu-memory-utilization 0.9 --max-num-seqs 128 --tensor-parallel-size ${TP:-1} ${VLLM_EXTRA:-} "${SPEC[@]}" > "$OUT/server.log" 2>&1 &
PID=$!; until curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1; do sleep 3; kill -0 $PID 2>/dev/null || { echo "$NAME server died"; exit 1; }; done
grep -oE "GPU KV cache size: [0-9,]+ tokens" "$OUT/server.log" | head -1
TOK="$TARGET" SERVED=tgt bash "$ROOT/scripts/bench/bench_endpoint.sh" http://127.0.0.1:$PORT "$OUT"
kill $PID; echo "=== FINISHED $NAME"
