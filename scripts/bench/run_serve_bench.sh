#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Benchmark one serving configuration of the original (colocated) speculative decoding system.
# Usage: run_serve_bench.sh <config> <gpu>
#   config: ar | draft_k3 | draft_k5 | eagle3_k3
# Phases: A) ShareGPT request-rate sweep  B) Spec-Bench per-category + concurrency  C) HumanEval
set -uo pipefail
CONFIG=$1; GPU=$2

TARGET=$M/Llama-3.1-8B-Instruct; DRAFT=$M/Llama-3.2-1B-Instruct; EAGLE=$M/EAGLE3-LLaMA3.1-Instruct-8B
OUT="$ROOT/results/baseline/$CONFIG"; mkdir -p "$OUT"
PORT=$((8000 + GPU)); URL=http://127.0.0.1:$PORT
export CUDA_VISIBLE_DEVICES=$GPU
SERVED=llama8b

case "$CONFIG" in
  ar)        SPEC=() ;;
  draft_k3)  SPEC=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":3}") ;;
  draft_k5)  SPEC=(--speculative-config "{\"method\":\"draft_model\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":5}") ;;
  eagle3_k3) SPEC=(--speculative-config "{\"method\":\"eagle3\",\"model\":\"$EAGLE\",\"num_speculative_tokens\":3}") ;;
  *) echo "unknown config $CONFIG"; exit 1 ;;
esac

log() { echo "[$(date '+%F %T')] [$CONFIG] $*" | tee -a "$OUT/timeline.log"; }

# --- GPU utilization sampler (1 Hz) for the whole run ---
nvidia-smi dmon -i "$GPU" -s um -d 1 -o T > "$OUT/gpu_dmon.log" 2>&1 &
DMON_PID=$!

# --- start server ---
log "starting vllm serve on GPU $GPU port $PORT"
HF_HUB_OFFLINE=1 vllm serve "$TARGET" --served-model-name $SERVED --port $PORT \
  --max-model-len 4096 --gpu-memory-utilization 0.9 --max-num-seqs 128 \
  "${SPEC[@]}" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 120); do
  curl -sf "$URL/health" >/dev/null 2>&1 && break
  if ! kill -0 $SERVER_PID 2>/dev/null; then log "server died during startup"; kill $DMON_PID; exit 1; fi
  sleep 5
done
curl -sf "$URL/health" >/dev/null || { log "server not healthy after 10 min"; kill $SERVER_PID $DMON_PID; exit 1; }
log "server ready"

scrape() { curl -s "$URL/metrics" | grep -E "^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|^vllm:spec_decode_num_accepted_tokens_per_pos_total" > "$1"; }

run_bench() {  # name, then extra bench args
  local name=$1; shift
  scrape "$OUT/${name}.metrics_before.txt"
  log "bench $name start"
  vllm bench serve --backend vllm --base-url "$URL" --model $SERVED --tokenizer "$TARGET" \
    --temperature 0 --seed 42 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$OUT" --result-filename "${name}.json" --disable-tqdm \
    "$@" > "$OUT/${name}.bench.log" 2>&1
  local rc=$?
  scrape "$OUT/${name}.metrics_after.txt"
  log "bench $name done rc=$rc"
}

# --- Phase A: ShareGPT request-rate sweep ---
for rate in 1 2 4 8 16 32; do
  run_bench "sharegpt_rate${rate}" --dataset-name sharegpt \
    --dataset-path "$DS/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json" \
    --num-prompts 300 --request-rate $rate
done

# --- Phase B: Spec-Bench per category at concurrency 8, then whole set at 32 / 64 ---
# MT-Bench rows carry fine-grained categories, so use the original MT-Bench file (same jsonl schema) instead.
run_bench "specbench_mt_bench_c8" --dataset-name spec_bench --dataset-path "$DS/mt_bench/question.jsonl" \
  --spec-bench-output-len 512 --num-prompts 80 --max-concurrency 8 --request-rate inf
for cat in translation summarization qa math_reasoning rag; do
  run_bench "specbench_${cat}_c8" --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" \
    --spec-bench-category $cat --spec-bench-output-len 512 --num-prompts 80 --max-concurrency 8 --request-rate inf
done
for c in 32 64; do
  run_bench "specbench_all_c${c}" --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" \
    --spec-bench-output-len 512 --num-prompts 480 --max-concurrency $c --request-rate inf
done

# --- Phase C: HumanEval (code) at concurrency 8 / 32 ---
for c in 8 32; do
  run_bench "humaneval_c${c}" --dataset-name hf --dataset-path openai/openai_humaneval --hf-split test \
    --hf-output-len 512 --num-prompts 164 --max-concurrency $c --request-rate inf
done

log "all phases done; stopping server"
kill $SERVER_PID 2>/dev/null; sleep 5; kill -9 $SERVER_PID 2>/dev/null; kill $DMON_PID 2>/dev/null
log "=== FINISHED $CONFIG"
