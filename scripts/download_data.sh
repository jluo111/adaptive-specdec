#!/usr/bin/env bash
# Download the datasets and serving traces used by the experiments.
# Files go to $SPECDEC_DATA (default: <repo>/data). Nothing here needs an account or a token.
#
# Usage: bash scripts/download_data.sh [core|all]
#   core (default, about 0.7 GB): everything the experiments in the README need
#   all  (about 3.5 GB more):     also the Azure code trace, the one-week Azure traces and the other BurstGPT files
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -uo pipefail
MODE="${1:-core}"
mkdir -p "$DS"; failed=0

get() {  # get <url> <destination file>
  local url=$1 dest=$2
  if [ -s "$dest" ]; then echo "have   ${dest#$DS/}"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  echo "fetch  ${dest#$DS/}"
  if curl -sSL -f --retry 3 -o "$dest.part" "$url"; then mv "$dest.part" "$dest"
  else rm -f "$dest.part"; echo "FAILED $url" >&2; failed=$((failed + 1)); fi
}

# Spec-Bench: 480 prompts in six task groups (multi-turn conversation, translation, summarization, QA, math, RAG).
get https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl \
    "$DS/spec_bench/question.jsonl"

# MT-Bench: the 80 original multi-turn questions with their fine-grained categories.
get https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl \
    "$DS/mt_bench/question.jsonl"

# ShareGPT (about 640 MB): user-shared ChatGPT conversations. Used as a request-rate workload
# and as the text pool for the trace replays.
get https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json \
    "$DS/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"

# Azure LLM inference trace, conversation workload (one hour, 2023): arrival time and token counts per request.
get https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv \
    "$DS/azure_llm_trace/AzureLLMInferenceTrace_conv.csv"

# BurstGPT (about 50 MB): 61 days of ChatGPT / GPT-4 requests with arrival time and token counts.
get https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_1.csv \
    "$DS/burstgpt/BurstGPT_without_fails_1.csv"

# HumanEval is read from the Hugging Face cache by name (scripts/bench/run_serve_bench.sh, phase C).
if command -v hf >/dev/null 2>&1; then
  hf download openai/openai_humaneval --repo-type dataset >/dev/null 2>&1 && echo "cached openai/openai_humaneval" \
    || echo "note: could not cache openai/openai_humaneval (only the single-GPU baseline, phase C, needs it)"
else
  echo "note: 'hf' not found; run 'hf download openai/openai_humaneval --repo-type dataset' later for the HumanEval baseline"
fi

if [ "$MODE" = all ]; then
  get https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv \
      "$DS/azure_llm_trace/AzureLLMInferenceTrace_code.csv"
  for f in AzureLLMInferenceTrace_code_1week.csv AzureLLMInferenceTrace_conv_1week.csv; do
    get "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/$f" "$DS/azure_llm_trace/$f"
  done
  for f in BurstGPT_1.csv BurstGPT_2.csv BurstGPT_3.csv BurstGPT_without_fails_2.csv BurstGPT_without_fails_3.csv; do
    get "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/$f" "$DS/burstgpt/$f"
  done
fi

echo "data directory: $DS"
[ "$failed" = 0 ] && echo "all downloads finished" || { echo "$failed download(s) failed" >&2; exit 1; }
