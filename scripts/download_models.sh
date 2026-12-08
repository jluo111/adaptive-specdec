#!/usr/bin/env bash
# Download the models used by the experiments from the Hugging Face Hub.
# Folders go to $SPECDEC_MODELS/<repository name> (default: <repo>/models), the layout every script expects.
#
# Usage: HF_TOKEN=<your token> bash scripts/download_models.sh [core|baseline|large|all]
#   core      (about 50 GB)  the two verifier/drafter pairs of the four-GPU experiments
#   baseline  (about 4 GB)   extra models of the single-GPU baseline (EAGLE-3 head, a second Qwen3 drafter)
#   large     (about 120 GB) Qwen3-32B, unquantized and the two official quantized builds
# or name the repositories yourself, for example only the small drafters:
#        HF_TOKEN=<your token> bash scripts/download_models.sh Qwen/Qwen3-0.6B meta-llama/Llama-3.2-1B-Instruct
#
# The Llama models are gated: accept the licence on their Hugging Face pages, then pass your own access token
# in the HF_TOKEN environment variable. The token is read from the environment only and is never written to disk.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -uo pipefail
MODE="${1:-core}"
command -v hf >/dev/null 2>&1 || { echo "the 'hf' command is missing: pip install -U huggingface_hub" >&2; exit 1; }
mkdir -p "$M"; failed=0

CORE=(
  meta-llama/Llama-3.1-8B-Instruct     # verifier, pair 1 (gated)
  meta-llama/Llama-3.2-1B-Instruct     # drafter,  pair 1 (gated)
  Qwen/Qwen3-14B                       # verifier, pair 2
  Qwen/Qwen3-0.6B                      # drafter,  pair 2
)
BASELINE=(
  yuhuili/EAGLE3-LLaMA3.1-Instruct-8B  # EAGLE-3 draft head for the 8B verifier
  Qwen/Qwen3-1.7B                      # alternative drafter for the 14B verifier
)
LARGE=(
  Qwen/Qwen3-32B                       # needs two 48 GB GPUs (tensor parallel)
  Qwen/Qwen3-32B-AWQ                   # 4-bit, fits one GPU
  Qwen/Qwen3-32B-FP8                   # 8-bit, fits one GPU
)

download() {
  local repo=$1 dest="$M/${1##*/}"
  echo "=== $repo -> ${dest#$ROOT/}"
  # EAGLE heads ship .bin weights, so take them whole. For base models skip duplicate checkpoint formats.
  local -a excl=()
  case "$repo" in
    *EAGLE*|*eagle*) ;;
    *) excl=(--exclude "original/*" --exclude "*.pth" --exclude "*.bin" --exclude "*.pt" --exclude "*.msgpack" --exclude "*.h5") ;;
  esac
  hf download "$repo" --local-dir "$dest" ${HF_TOKEN:+--token "$HF_TOKEN"} "${excl[@]}" >/dev/null \
    && echo "    done" || { echo "    FAILED $repo" >&2; failed=$((failed + 1)); }
}

case "$MODE" in
  core)     LIST=("${CORE[@]}") ;;
  baseline) LIST=("${BASELINE[@]}") ;;
  large)    LIST=("${LARGE[@]}") ;;
  all)      LIST=("${CORE[@]}" "${BASELINE[@]}" "${LARGE[@]}") ;;
  */*)      LIST=("$@") ;;                      # explicit repository ids
  *) echo "unknown mode '$MODE' (core | baseline | large | all, or repository ids such as Qwen/Qwen3-0.6B)" >&2; exit 1 ;;
esac
for r in "${LIST[@]}"; do download "$r"; done

echo "models directory: $M"
[ "$failed" = 0 ] && echo "all downloads finished" || { echo "$failed download(s) failed (gated model without HF_TOKEN?)" >&2; exit 1; }
