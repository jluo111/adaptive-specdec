#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Start a fleet: on every GPU a resident drafter (1B) and a resident verifier (8B, overlapped proposer).
# Usage: fleet_up.sh <gpus comma-separated> <dir>      (engines only; start the controller separately)
set -uo pipefail
GPUS=$1; DIR=$2
export HF_HUB_OFFLINE=1; mkdir -p "$DIR"; : > "$DIR/pids"
one() { local g=$1
  if [ "${STOCK_AR:-0}" = 1 ]; then   # control: plain vLLM, no proposer; RESIDENT_DRAFTER=1 adds an idle drafter engine on the same GPU
    if [ "${RESIDENT_DRAFTER:-0}" = 1 ]; then
      CUDA_VISIBLE_DEVICES=$g vllm serve "${DRAFT_DIR:-$M/Llama-3.2-1B-Instruct}" --served-model-name drafter --port $((8300+g)) --max-model-len 4096 \
        --gpu-memory-utilization ${DRAFTER_MEM:-0.12} --max-num-seqs 256 --enable-prefix-caching > "$DIR/drafter_gpu$g.log" 2>&1 &
      echo $! >> "$DIR/pids"; until curl -sf http://127.0.0.1:$((8300+g))/health >/dev/null 2>&1; do sleep 2; done
    fi
    CUDA_VISIBLE_DEVICES=$g vllm serve "${TARGET_DIR:-$M/Llama-3.1-8B-Instruct}" --served-model-name llama8b --port $((8400+g)) --max-model-len 4096 \
      --gpu-memory-utilization ${VERIFIER_MEM:-0.9} --max-num-seqs 128 > "$DIR/verifier_gpu$g.log" 2>&1 &
    echo $! >> "$DIR/pids"
    until curl -sf http://127.0.0.1:$((8400+g))/health >/dev/null 2>&1; do sleep 2; done; echo "gpu $g ready (stock AR)"; return
  fi
  echo '[]' > "$DIR/drafters_gpu$g"; rm -f "$DIR/disable_gpu$g" "$DIR/counters_gpu$g"
  if [ "${NO_DRAFTER:-0}" != 1 ]; then
    CUDA_VISIBLE_DEVICES=$g vllm serve "${DRAFT_DIR:-$M/Llama-3.2-1B-Instruct}" --served-model-name drafter --port $((8300+g)) --max-model-len 4096 \
      --gpu-memory-utilization ${DRAFTER_MEM:-0.12} --max-num-seqs 256 --enable-prefix-caching > "$DIR/drafter_gpu$g.log" 2>&1 &
    echo $! >> "$DIR/pids"
    until curl -sf http://127.0.0.1:$((8300+g))/health >/dev/null 2>&1; do sleep 2; done
  fi
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH="$ROOT" SPECDEC_DRAFTER_FILE="$DIR/drafters_gpu$g" SPECDEC_DISABLE_FILE="$DIR/disable_gpu$g" \
    SPECDEC_COUNTER_FILE="$DIR/counters_gpu$g" ${STATS:+SPECDEC_STATS_FILE="$DIR/proposer_gpu$g.jsonl"} \
    vllm serve "${TARGET_DIR:-$M/Llama-3.1-8B-Instruct}" --served-model-name llama8b --port $((8400+g)) --max-model-len 4096 \
    --gpu-memory-utilization ${VERIFIER_MEM:-0.6} --max-num-seqs 128 \
    --speculative-config '{"method":"custom_class","model":"specdec.overlap_proposer.OverlapDraftProposer","num_speculative_tokens":3}' \
    > "$DIR/verifier_gpu$g.log" 2>&1 &
  echo $! >> "$DIR/pids"
  until curl -sf http://127.0.0.1:$((8400+g))/health >/dev/null 2>&1; do sleep 2; done; echo "gpu $g ready"; }
for g in ${GPUS//,/ }; do one $g & done; wait; echo "fleet ready on $GPUS"
