#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# Launch the five stage-timing engines, one per GPU.
# Usage: launch_stage_timing.sh [five GPU ids, default "0,1,2,3,4"]
# With fewer GPUs, run them one after another: python scripts/profile/stage_timing.py --engine <ar8b|ar1b|spec_k1|spec_k3|spec_k5>
export HF_HUB_OFFLINE=1
cd "$ROOT"; mkdir -p results/profiling/stage_timing
IFS=, read -r -a G <<< "${1:-0,1,2,3,4}"; [ "${#G[@]}" -eq 5 ] || { echo "give five GPU ids" >&2; exit 1; }
i=0
for engine in ar8b ar1b spec_k1 spec_k3 spec_k5; do
  CUDA_VISIBLE_DEVICES=${G[$i]} nohup python scripts/profile/stage_timing.py --engine $engine > results/profiling/stage_timing/$engine.log 2>&1 &
  echo "launched $engine on GPU ${G[$i]} pid $!"; i=$((i + 1))
done
