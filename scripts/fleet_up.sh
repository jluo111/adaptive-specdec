#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Start a fleet: on every GPU a resident drafter (1B) and a resident verifier (8B, overlapped proposer).
# Usage: fleet_up.sh <gpus comma-separated> <dir>      (engines only; start the controller separately)
set -uo pipefail
GPUS=$1; DIR=$2
export HF_HUB_OFFLINE=1; mkdir -p "$DIR"; : > "$DIR/pids"
# wait until an engine answers on its port; stop when its process exits first (for example a failed kernel build)
wait_ready() { local pid=$1 port=$2 what=$3 log=$4
  until curl -sf http://127.0.0.1:$port/health >/dev/null 2>&1; do sleep 2
    kill -0 $pid 2>/dev/null || { echo "the $what exited during start-up, see $log" >&2; return 1; }; done; }
one() { local g=$1
  if [ "${STOCK_AR:-0}" = 1 ]; then   # control: plain vLLM, no proposer; RESIDENT_DRAFTER=1 adds an idle drafter engine on the same GPU
    if [ "${RESIDENT_DRAFTER:-0}" = 1 ]; then
      CUDA_VISIBLE_DEVICES=$g vllm serve "${DRAFT_DIR:-$M/Llama-3.2-1B-Instruct}" --served-model-name drafter --port $((8300+g)) --max-model-len 4096 \
        --gpu-memory-utilization ${DRAFTER_MEM:-0.12} --max-num-seqs 256 --enable-prefix-caching > "$DIR/drafter_gpu$g.log" 2>&1 &
      local dp=$!; echo $dp >> "$DIR/pids"; wait_ready $dp $((8300+g)) "drafter on gpu $g" "$DIR/drafter_gpu$g.log" || return 1
    fi
    CUDA_VISIBLE_DEVICES=$g vllm serve "${TARGET_DIR:-$M/Llama-3.1-8B-Instruct}" --served-model-name llama8b --port $((8400+g)) --max-model-len 4096 \
      --gpu-memory-utilization ${VERIFIER_MEM:-0.9} --max-num-seqs 128 > "$DIR/verifier_gpu$g.log" 2>&1 &
    local sp=$!; echo $sp >> "$DIR/pids"
    wait_ready $sp $((8400+g)) "engine on gpu $g" "$DIR/verifier_gpu$g.log" || return 1; echo "gpu $g ready (stock AR)"; return
  fi
  echo '[]' > "$DIR/drafters_gpu$g"; rm -f "$DIR/disable_gpu$g" "$DIR/counters_gpu$g"
  if [ "${NO_DRAFTER:-0}" != 1 ]; then
    CUDA_VISIBLE_DEVICES=$g vllm serve "${DRAFT_DIR:-$M/Llama-3.2-1B-Instruct}" --served-model-name drafter --port $((8300+g)) --max-model-len 4096 \
      --gpu-memory-utilization ${DRAFTER_MEM:-0.12} --max-num-seqs 256 --enable-prefix-caching > "$DIR/drafter_gpu$g.log" 2>&1 &
    local dp=$!; echo $dp >> "$DIR/pids"; wait_ready $dp $((8300+g)) "drafter on gpu $g" "$DIR/drafter_gpu$g.log" || return 1
  fi
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH="$ROOT" SPECDEC_DRAFTER_FILE="$DIR/drafters_gpu$g" SPECDEC_DISABLE_FILE="$DIR/disable_gpu$g" \
    SPECDEC_COUNTER_FILE="$DIR/counters_gpu$g" SPECDEC_STATS_FILE="${STATS:+$DIR/proposer_gpu$g.jsonl}" \
    vllm serve "${TARGET_DIR:-$M/Llama-3.1-8B-Instruct}" --served-model-name llama8b --port $((8400+g)) --max-model-len 4096 \
    --gpu-memory-utilization ${VERIFIER_MEM:-0.6} --max-num-seqs 128 \
    --speculative-config '{"method":"custom_class","model":"specdec.overlap_proposer.OverlapDraftProposer","num_speculative_tokens":3}' \
    > "$DIR/verifier_gpu$g.log" 2>&1 &
  local vp=$!; echo $vp >> "$DIR/pids"
  wait_ready $vp $((8400+g)) "verifier on gpu $g" "$DIR/verifier_gpu$g.log" || return 1
  echo "gpu $g ready"; }
PIDS=(); for g in ${GPUS//,/ }; do one $g & PIDS+=($!); done
RC=0; for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
[ $RC = 0 ] || { echo "fleet start failed on $GPUS" >&2; exit 1; }
echo "fleet ready on $GPUS"
