#!/usr/bin/env bash
# Shared settings, sourced by every script in this repository.
#
# All paths are relative to the repository root unless you override them:
#   SPECDEC_MODELS   directory that holds the model folders        (default: <repo>/models)
#   SPECDEC_DATA     directory that holds datasets and traces      (default: <repo>/data)
#   SPECDEC_ENV      optional Python environment prefix; its bin/ is put first on PATH
#                    (vLLM needs `vllm`, `python` and `ninja` from the same environment)
#
# After sourcing: ROOT = repository root, M = models directory, DS = data directory.
# Results are always written under $ROOT/results (ignored by git).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M="${SPECDEC_MODELS:-$ROOT/models}"
DS="${SPECDEC_DATA:-$ROOT/data}"

if [ -n "${SPECDEC_ENV:-}" ]; then export PATH="$SPECDEC_ENV/bin:$PATH"; fi
export SPECDEC_ROOT="$ROOT" SPECDEC_MODELS="$M" SPECDEC_DATA="$DS"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

case "$M$DS" in
  *[[:space:]]*) echo "warning: the models/data paths contain spaces; several scripts pass them unquoted." \
                      "Clone the repository into a path without spaces, or set SPECDEC_MODELS and SPECDEC_DATA." >&2 ;;
esac
