#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Why is "AR with the custom proposer attached" slower than stock vLLM AR? One GPU per variant, same load.
# Usage: ar_gap_test.sh <name> <gpu> <stock|proposer> [extra vllm args...]
set -uo pipefail
NAME=$1; GPU=$2; KIND=$3; shift 3
export HF_HUB_OFFLINE=1
OUT="$ROOT/results/ar_gap/$NAME"; mkdir -p "$OUT"; PORT=$((8700+GPU))
SPEC=(); if [ "$KIND" = proposer ]; then echo '[]' > "$OUT/drafters"; export PYTHONPATH="$ROOT" SPECDEC_DRAFTER_FILE="$OUT/drafters"
  SPEC=(--speculative-config '{"method":"custom_class","model":"specdec.overlap_proposer.OverlapDraftProposer","num_speculative_tokens":3}'); fi
CUDA_VISIBLE_DEVICES=$GPU vllm serve "$M/Llama-3.1-8B-Instruct" --served-model-name llama8b --port $PORT --max-model-len 4096 --gpu-memory-utilization 0.9 --max-num-seqs 128 "${SPEC[@]}" "$@" > "$OUT/server.log" 2>&1 &
PID=$!; until curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1; do sleep 3; kill -0 $PID 2>/dev/null || { echo "$NAME died"; exit 1; }; done
for c in 8 64; do
  vllm bench serve --backend vllm --base-url http://127.0.0.1:$PORT --model llama8b --tokenizer "$M/Llama-3.1-8B-Instruct" --temperature 0 --seed 42 --num-warmups 0 \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,99 --save-result --result-dir "$OUT" --result-filename "c$c.json" --disable-tqdm \
    --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" --spec-bench-output-len 512 --num-prompts $((c*15)) --max-concurrency $c --request-rate inf > "$OUT/c$c.log" 2>&1
done
kill $PID; echo "=== done $NAME"
