#!/usr/bin/env bash
# Create a Python environment with vLLM and the helper packages.
# Usage: bash scripts/setup_env.sh [environment name, default "specdec"]
# Needs conda. Without conda: python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:-specdec}"
if conda env list | awk '{print $1}' | grep -qx "$NAME"; then   # "conda create -y" would replace it without asking
  echo "a conda environment named '$NAME' already exists: pass another name, or remove it first" >&2; exit 1
fi
conda create -y -n "$NAME" python=3.12
conda run -n "$NAME" pip install --upgrade pip
conda run -n "$NAME" pip install -r "$ROOT/requirements.txt"
conda run -n "$NAME" python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
# vLLM compiles FlashInfer's sampling kernel when the first engine starts. Do it now, so that a CUDA compiler that does
# not match (see requirements.txt) shows up here and not as an engine that never becomes ready. Takes about a minute.
echo "checking that the CUDA kernels compile in this environment (about a minute)"
conda run -n "$NAME" python -c "import flashinfer.sampling as s; s.get_sampling_module(); print('kernel build: ok')" || {
  echo "the kernel build failed: engines would not start in this environment." >&2
  echo "Try: conda run -n $NAME pip install -r $ROOT/requirements.lock.txt   (exact versions of our environment)" >&2; exit 1; }
echo "environment '$NAME' is ready: conda activate $NAME"
