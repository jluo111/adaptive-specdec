#!/usr/bin/env bash
# Create a Python environment with vLLM and the helper packages.
# Usage: bash scripts/setup_env.sh [environment name, default "specdec"]
# Needs conda. Without conda: python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="${1:-specdec}"
conda create -y -n "$NAME" python=3.12
conda run -n "$NAME" pip install --upgrade pip
conda run -n "$NAME" pip install -r "$ROOT/requirements.txt"
conda run -n "$NAME" python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
echo "environment '$NAME' is ready: conda activate $NAME"
