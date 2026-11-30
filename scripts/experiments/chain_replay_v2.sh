#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# wait for the saturated v1 replays to finish, then run v2 (max-in 1024, 0.8x speed) on GPUs 0 and 1
cd "$ROOT"
until [ -f results/profiling/trace_replay/ar/meta.json ] && [ -f results/profiling/trace_replay/draft_k3/meta.json ]; do sleep 10; done
sleep 15
nohup bash scripts/profile/trace_replay.sh ar 0 29 20 0.8 1024 _v2 > results/profiling/trace_replay/launcher_ar_v2.log 2>&1 &
nohup bash scripts/profile/trace_replay.sh draft_k3 1 29 20 0.8 1024 _v2 > results/profiling/trace_replay/launcher_draft_k3_v2.log 2>&1 &
echo "v2 launched at $(date '+%T')"
