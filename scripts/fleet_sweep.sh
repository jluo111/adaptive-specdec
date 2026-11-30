#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Equal-GPU comparison on a running fleet. Usage: fleet_sweep.sh <fleet dir> <gpus> "<name|mode|roles> ..."
set -uo pipefail
D=$1; GPUS=$2; shift 2
export HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT"
T=${TOK:-$M/Llama-3.1-8B-Instruct}; URL=http://127.0.0.1:8500
scrape() { for g in ${GPUS//,/ }; do curl -s http://127.0.0.1:$((8400+g))/metrics | grep -E "^vllm:(spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|generation_tokens_total)" | sed "s/^/gpu$g /"; done > "$1"; }
run() { local out=$1 name=$2; shift 2; scrape "$out/$name.metrics_before.txt"
  vllm bench serve --backend vllm --base-url $URL --model llama8b --tokenizer "$T" --temperature 0 --seed 42 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --result-dir "$out" --result-filename "$name.json" --disable-tqdm "$@" > "$out/$name.bench.log" 2>&1
  scrape "$out/$name.metrics_after.txt"; echo "[$(date '+%T')] $(basename $out) $name done"; }
for cfg in "$@"; do IFS='|' read -r NAME MODE ROLES POLICY <<< "$cfg"
  [ -f "$D/controller.pid" ] && kill "$(cat "$D/controller.pid")" 2>/dev/null; sleep 1
  for g in ${GPUS//,/ }; do rm -f "$D/disable_gpu$g"; done; rm -f "$D/events.jsonl"
  nohup python -m specdec.controller --gpus $GPUS --roles $ROLES --mode $MODE --dir "$D" --port 8500 ${POLICY:+--policy "$POLICY"} > "$D/controller_$NAME.log" 2>&1 &
  echo $! > "$D/controller.pid"; until curl -sf $URL/health >/dev/null 2>&1; do sleep 0.5; done; sleep 2
  OUT="$D/bench_$NAME"; mkdir -p "$OUT"
  for rate in ${RATES:-8 32 64}; do run "$OUT" "sharegpt_rate$rate" --dataset-name sharegpt --dataset-path "$DS/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json" --num-prompts ${NPROMPTS:-800} --request-rate $rate; done
  for c in ${CONCS:-32 256}; do run "$OUT" "specbench_all_c$c" --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" --spec-bench-output-len 512 --num-prompts 960 --max-concurrency $c --request-rate inf; done
  cp "$D/events.jsonl" "$OUT/events.jsonl"
done
kill "$(cat "$D/controller.pid")" 2>/dev/null; echo "=== SWEEP DONE"
