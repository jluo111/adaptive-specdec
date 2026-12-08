#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Reconfiguration cost (deliverable 2, 4d): engine start-up breakdown and warm-standby switch cost.
# Usage: reconfig_cost.sh <gpu>
set -uo pipefail
GPU=$1; export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
OUT="$ROOT/results/profiling/reconfig_run2"; PORT=$((8100+GPU)); URL=http://127.0.0.1:$PORT
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log_gpu$GPU.txt"; }

start_and_time() {  # name model [extra args...]
  local name=$1 model=$2; shift 2
  local t0 t_health t_first
  t0=$(date +%s.%N)
  vllm serve "$model" --served-model-name m --port $PORT --max-model-len 4096 --gpu-memory-utilization 0.9 "$@" > "$OUT/${name}.server.log" 2>&1 &
  local pid=$!
  until curl -sf $URL/health >/dev/null 2>&1; do sleep 0.5; kill -0 $pid 2>/dev/null || { log "$name died"; return 1; }; done
  t_health=$(echo "$(date +%s.%N) - $t0" | bc)
  local f0=$(date +%s.%N)
  curl -s $URL/v1/completions -H 'Content-Type: application/json' -d '{"model":"m","prompt":"The quick brown fox","max_tokens":32,"temperature":0}' >/dev/null
  t_first=$(echo "$(date +%s.%N) - $f0" | bc)
  local f1=$(date +%s.%N)
  curl -s $URL/v1/completions -H 'Content-Type: application/json' -d '{"model":"m","prompt":"Once upon a time","max_tokens":32,"temperature":0}' >/dev/null
  local t_second=$(echo "$(date +%s.%N) - $f1" | bc)
  # breakdown from server log
  local w=$(grep -oE "Loading weights took [0-9.]+ seconds" "$OUT/${name}.server.log" | grep -oE "[0-9.]+" | paste -sd+ | bc)
  local ml=$(grep -oE "Model loading took [0-9.]+ GiB memory and [0-9.]+ seconds" "$OUT/${name}.server.log" | head -1)
  local g=$(grep -oE "Graph capturing finished in [0-9.]+ secs" "$OUT/${name}.server.log" | grep -oE "[0-9.]+" | paste -sd+ | bc)
  local ie=$(grep -oE "init engine \(profile, create kv cache, warmup model\) took [0-9.]+ seconds" "$OUT/${name}.server.log" | grep -oE "[0-9.]+ seconds" | grep -oE "[0-9.]+")
  local k0=$(date +%s.%N); kill $pid; while kill -0 $pid 2>/dev/null; do sleep 0.2; done
  while nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 0.2; done
  local t_kill=$(echo "$(date +%s.%N) - $k0" | bc)
  log "RESULT name=$name launch_to_health_s=$t_health weights_load_s=${w:-NA} model_loading='${ml:-NA}' graph_capture_s=${g:-NA} init_engine_s=${ie:-NA} first_req_s=$t_first second_req_s=$t_second teardown_s=$t_kill"
}

for trial in 1 2 3; do
  start_and_time "llama8b_ar_t$trial" "$M/Llama-3.1-8B-Instruct"
  start_and_time "llama1b_ar_t$trial" "$M/Llama-3.2-1B-Instruct"
  start_and_time "llama8b_spec_k3_t$trial" "$M/Llama-3.1-8B-Instruct" --speculative-config "{\"method\":\"draft_model\",\"model\":\"$M/Llama-3.2-1B-Instruct\",\"num_speculative_tokens\":3}"
done

# --- warm standby switch: engine idle for 2 min, then a burst at 8 req/s; compare early vs steady TTFT ---
log "standby test: starting spec_k3 engine, idling 120 s"
vllm serve "$M/Llama-3.1-8B-Instruct" --served-model-name m --port $PORT --max-model-len 4096 --gpu-memory-utilization 0.9 \
  --speculative-config "{\"method\":\"draft_model\",\"model\":\"$M/Llama-3.2-1B-Instruct\",\"num_speculative_tokens\":3}" > "$OUT/standby.server.log" 2>&1 &
pid=$!; until curl -sf $URL/health >/dev/null 2>&1; do sleep 1; done; sleep 120
log "standby test: firing burst"
vllm bench serve --backend vllm --base-url $URL --model m --tokenizer "$M/Llama-3.1-8B-Instruct" --dataset-name sharegpt \
  --dataset-path "$DS/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json" --num-prompts 240 --request-rate 8 --temperature 0 --seed 7 \
  --save-result --save-detailed --result-dir "$OUT" --result-filename standby_burst.json --disable-tqdm > "$OUT/standby_burst.bench.log" 2>&1
kill $pid; log "=== DONE reconfig_cost gpu$GPU"
