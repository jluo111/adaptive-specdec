# Experiment queues (archive)

These are the queue scripts that produced the numbers in `docs/results_summary.md`, kept as the exact record of
what was run: model pair, memory split, trace window, replay speed, policy JSON and repetition count.

They are **not** a clean entry point:

- they assume GPUs `0,1,2,3`, and several wait for an earlier queue to finish before starting;
- they log to `results/overnight/master.log` and retry a failed run once with a fresh fleet;
- later queues re-run parts of earlier ones with a changed policy or memory split.

To reproduce a result, read the parameters here and call the building blocks directly
(`scripts/fleet_up.sh`, `scripts/fleet_phased.sh`, `scripts/fleet_trace.sh`, `scripts/fleet_down.sh`);
the main README has one worked command per experiment family.

| Script | What it ran |
|---|---|
| `overnight.sh` ... `overnight4.sh` | first four-GPU comparisons on 8B and 14B: phased test and Azure trace, policies v1, v2, v3 |
| `trace14b.sh`, `trace14b_long.sh` | Azure trace and the generation-heavy workload on 14B |
| `chain_more.sh` | generation-heavy workload on 8B; BurstGPT on 8B and 14B |
| `chain_ovh.sh` | where the overhead against stock vLLM comes from (memory share, proposer path, resident drafter) |
| `chain_mem.sh`, `chain_mem85.sh`, `chain_mem80.sh` | 8B with other verifier/drafter memory splits |
| `chain_rep2.sh` | repeats of the key comparisons |
| `chain_v32.sh`, `chain_v32rep.sh`, `chain_v33.sh`, `chain_v34.sh` | validation of the policy fixes v3.2, v3.3 and v3.4, three runs each where it matters |
| `chain_onegpu.sh`, `chain_replay_v2.sh` | single-GPU profiling runs (drafter and verifier on one GPU; trace replay for the bottleneck study) |
