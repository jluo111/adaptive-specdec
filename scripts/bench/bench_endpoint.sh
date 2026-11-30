#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Run the baseline subset against an already-running endpoint. Usage: bench_endpoint.sh <url> <outdir>
set -uo pipefail
URL=$1; OUT=$2; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1
T=${TOK:-$M/Llama-3.1-8B-Instruct}; SERVED=${SERVED:-llama8b}
scrape() { curl -s "$URL/metrics" | grep -E "^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|^vllm:spec_decode_num_accepted_tokens_per_pos_total" > "$1"; }
run() { local name=$1; shift; scrape "$OUT/$name.metrics_before.txt"
  vllm bench serve --backend vllm --base-url "$URL" --model $SERVED --tokenizer "$T" --temperature 0 --seed 42 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --result-dir "$OUT" --result-filename "$name.json" --disable-tqdm "$@" > "$OUT/$name.bench.log" 2>&1
  scrape "$OUT/$name.metrics_after.txt"; echo "[$(date '+%T')] done $name rc=$?"; }
for rate in ${RATES:-1 4 8 16 32}; do run "sharegpt_rate$rate" --dataset-name sharegpt --dataset-path "$DS/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json" --num-prompts 300 --request-rate $rate; done
run specbench_mt_bench_c8 --dataset-name spec_bench --dataset-path "$DS/mt_bench/question.jsonl" --spec-bench-output-len 512 --num-prompts 80 --max-concurrency 8 --request-rate inf
for c in 32 64; do run "specbench_all_c$c" --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" --spec-bench-output-len 512 --num-prompts 480 --max-concurrency $c --request-rate inf; done
echo "=== BENCH FINISHED"
