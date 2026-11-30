#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Start a disaggregated SD deployment: N drafters (1B) + 1 verifier (8B with remote proposer).
# Usage: disagg_up.sh <verifier_gpu> <drafter_gpus comma-separated> [k] [tag]
# Ports: verifier 8400+gpu, drafter 8300+gpu. Prints PIDs; stop with disagg_down.sh <tag>.
set -uo pipefail
VGPU=$1; DGPUS=$2; K=${3:-3}; TAG=${4:-d1}
export HF_HUB_OFFLINE=1
OUT="$ROOT/results/disagg/$TAG"; mkdir -p "$OUT"; : > "$OUT/pids"
URLS=""; PORTS=""; IDX=0
for g in ${DGPUS//,/ }; do
  P=$((8300+g+10*IDX)); IDX=$((IDX+1))   # several drafters may share one GPU
  CUDA_VISIBLE_DEVICES=$g vllm serve "$M/Llama-3.2-1B-Instruct" --served-model-name drafter --port $P \
    --max-model-len 4096 --gpu-memory-utilization ${DRAFTER_MEM:-0.5} --max-num-seqs 256 --enable-prefix-caching \
    > "$OUT/drafter_$P.log" 2>&1 &
  echo $! >> "$OUT/pids"; URLS="${URLS:+$URLS,}http://127.0.0.1:$P"; PORTS="$PORTS $P"
  until curl -sf http://127.0.0.1:$P/health >/dev/null 2>&1; do sleep 2; done   # start one at a time (shared-GPU memory check)
done
echo "drafters ready: $URLS"
VP=$((8400+VGPU)); rm -f "$OUT/proposer_stats.jsonl"
CUDA_VISIBLE_DEVICES=$VGPU PYTHONPATH="$ROOT" SPECDEC_DRAFTER_URLS="$URLS" SPECDEC_STATS_FILE="$OUT/proposer_stats.jsonl" \
  SPECDEC_DISABLE_FILE="$OUT/disable_draft" \
  vllm serve "$M/Llama-3.1-8B-Instruct" --served-model-name llama8b --port $VP --max-model-len 4096 \
  --gpu-memory-utilization ${VERIFIER_MEM:-0.9} --max-num-seqs 128 \
  --speculative-config "{\"method\":\"custom_class\",\"model\":\"${PROPOSER:-specdec.remote_proposer.RemoteDraftProposer}\",\"num_speculative_tokens\":$K}" \
  > "$OUT/verifier_gpu$VGPU.log" 2>&1 &
VPID=$!; echo $VPID >> "$OUT/pids"
until curl -sf http://127.0.0.1:$VP/health >/dev/null 2>&1; do sleep 2; kill -0 $VPID 2>/dev/null || { echo "verifier died, see $OUT/verifier_gpu$VGPU.log"; exit 1; }; done
echo "verifier ready: http://127.0.0.1:$VP"
