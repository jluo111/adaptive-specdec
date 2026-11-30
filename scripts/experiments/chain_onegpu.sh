#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"   # ROOT, M (models), DS (datasets), PYTHONPATH
# One-GPU experiments: verifier + 1 drafter, then verifier + 2 drafters, all on the same GPU (overlapped mode).
cd "$ROOT"; G=${1:-1}
export PROPOSER=specdec.overlap_proposer.OverlapDraftProposer DRAFTER_MEM=0.12 VERIFIER_MEM=0.6 RATES="1 8 32"
for cfg in "ov_same1 $G" "ov_same2 $G,$G"; do set -- $cfg
  bash scripts/disagg_up.sh $G $2 3 $1 || { echo "FAILED up $1"; bash scripts/disagg_down.sh $1; continue; }
  bash scripts/bench/bench_endpoint.sh http://127.0.0.1:$((8400+G)) results/disagg/$1/bench
  bash scripts/disagg_down.sh $1; sleep 8
done
echo "=== CHAIN DONE"
