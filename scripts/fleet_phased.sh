#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Continuous low -> high -> low load on a running fleet, one controller per configuration (no restarts between phases).
# Usage: fleet_phased.sh <fleet dir> <gpus> "<name|mode|roles[|policy json]>" ...
set -uo pipefail
D=$1; GPUS=$2; shift 2
export HF_HUB_OFFLINE=1 PYTHONPATH="$ROOT"
T=${TOK:-$M/Llama-3.1-8B-Instruct}; URL=http://127.0.0.1:8500
LOW=${LOW:-32}; HIGH=${HIGH:-256}; NLOW=${NLOW:-2400}; NHIGH=${NHIGH:-8000}
scrape() { for g in ${GPUS//,/ }; do curl -s http://127.0.0.1:$((8400+g))/metrics | grep -E "^vllm:(spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|generation_tokens_total)" | sed "s/^/gpu$g /"; done > "$1"; }
phase() { local out=$1 name=$2 conc=$3 n=$4; scrape "$out/$name.metrics_before.txt"
  vllm bench serve --backend vllm --base-url $URL --model llama8b --tokenizer "$T" --temperature 0 --seed 42 --num-warmups 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --result-dir "$out" --result-filename "$name.json" --disable-tqdm \
    --dataset-name spec_bench --dataset-path "$DS/spec_bench/question.jsonl" --spec-bench-output-len 512 --num-prompts $n --max-concurrency $conc --request-rate inf > "$out/$name.bench.log" 2>&1
  scrape "$out/$name.metrics_after.txt"; echo "[$(date '+%T')] $(basename $out) $name done"; }
for cfg in "$@"; do IFS='|' read -r NAME MODE ROLES POLICY <<< "$cfg"
  [ -f "$D/controller.pid" ] && kill "$(cat "$D/controller.pid")" 2>/dev/null; sleep 1
  for g in ${GPUS//,/ }; do rm -f "$D/disable_gpu$g"; done; rm -f "$D/events.jsonl"
  nohup python -m specdec.controller --gpus $GPUS --roles $ROLES --mode $MODE --dir "$D" --port 8500 ${POLICY:+--policy "$POLICY"} > "$D/controller_$NAME.log" 2>&1 &
  echo $! > "$D/controller.pid"; until curl -sf $URL/health >/dev/null 2>&1; do sleep 0.5; done; sleep 2
  OUT="$D/bench_$NAME"; mkdir -p "$OUT"
  phase "$OUT" phase1_low_c$LOW $LOW $NLOW; phase "$OUT" phase2_high_c$HIGH $HIGH $NHIGH; phase "$OUT" phase3_low_c$LOW $LOW $NLOW
  cp "$D/events.jsonl" "$OUT/events.jsonl"
done
kill "$(cat "$D/controller.pid")" 2>/dev/null; echo "=== PHASED DONE"
