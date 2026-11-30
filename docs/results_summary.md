# Results summary: disaggregated speculative decoding with an online pool controller

> **Note for readers of this repository.** This file is the working record of the experiments, kept as it was written.
> Paths under `results/` point to raw output that is not published here, and the internal review notes it mentions
> (`docs/policy_review_*.md`) are not included. The README gives the consolidated picture.

AMS 560 Group 19. Written 2026-11-22 after an unattended overnight run. This file is a factual record of what was
built and measured since the midterm report. It is not the final report. Everything below used GPUs 0-3 only
(4 x RTX 6000 Ada 48 GB), vLLM 0.32, greedy decoding.

**All experiment chains finished at 15:07 UTC on 2026-11-22 with no failed or skipped runs.** GPUs 0-3 are released.

---

## 1. What was built (deliverable 3)

| Piece | File | What it does |
|---|---|---|
| Blocking remote drafter | `specdec/remote_proposer.py` | Verifier asks a separate drafter server for k tokens every round and waits. |
| Overlapped remote drafter | `specdec/overlap_proposer.py` | Drafter runs ahead per request ("draft stream"); the verifier never waits. Drafter list can change at run time. |
| Router + controller | `specdec/controller.py` | Routes requests; fast loop turns SD on/off per verifier; slow loop moves GPUs between the verifier pool and the drafter pool. |
| Fleet scripts | `scripts/fleet_up.sh`, `fleet_down.sh`, `fleet_phased.sh`, `fleet_trace.sh`, `fleet_sweep.sh` | Deployment and experiments. `STOCK_AR=1` starts plain vLLM for the control. |
| Tests | `tests/sim_probe.py`, `tests/sim_probe3.py` | Closed-loop simulations of the slow loop (no GPUs). |

Deployment used in all fleet experiments: every GPU hosts a resident verifier and a resident drafter (warm standby).
A GPU has a role: **V** (its verifier serves requests) or **D** (its drafter serves all V GPUs). Changing a role
needs no engine restart. "3V+1D" means three GPUs verify and one drafts; "4V+0D" is plain autoregressive decoding
on our verifiers.

Slow-loop policies:

- **v1 (thresholds):** fixed rules on running requests per verifier and on the share of steps with drafts ready.
- **v2 (probe and revert):** try a neighbouring split, keep it only if fleet-wide tokens per request-second improve
  by more than 3% at comparable load, otherwise revert and remember.
- **v3 / v3.1 (guarded probe with a learned table):** v2 plus: a GPU is given up for drafting only when there is
  visible slack; a losing probe is aborted early; failures are remembered monotonically in load; observed speed per
  (split, batch) is tabulated and used to skip probes. v3.1 fixes two defects found in the first hardware run of v3.

---

## 2. Step 1: does disaggregation work, and what does the link cost? (2 GPUs, 8B + 1B)

Output tok/s on the same workloads as the midterm baseline (single runs):

| Workload | AR | Colocated SD (stock vLLM) | Disaggregated, blocking | Disaggregated, overlapped |
|---|---|---|---|---|
| ShareGPT 8 req/s | 1149 | 1393 | 1113 | 1374 |
| ShareGPT 32 req/s | 1982 | 2348 | 1437 | 2301 |
| MT-Bench, 8 concurrent | 396 | 728 | 397 | 571 |
| Spec-Bench, 64 concurrent | 2108 | 1426 | 1154 | 1815 |

- Blocking: correct (acceptance length 3.08, same as colocated) but each round costs 20-98 ms of drafter round trip
  versus 10-19 ms colocated, so it never beats AR. About 10 ms of that is a fixed per-call cost, not the network (1 ms).
- Overlapped: matches colocated SD on ShareGPT, does not collapse at high concurrency (0.86x AR versus 0.68x for
  colocated), and has lower time to first token than colocated. It is slower than colocated at low concurrency.
- Only 21% of request-steps found drafts ready; 59% were waiting for the single drafter. Drafter latency per call,
  not drafter count, is the limit (see section 6).
- Exactness: outputs differ from AR only where AR's top-2 log-probabilities are 0 or 0.125 apart (bf16 ties). Stock
  colocated SD shows the same on the same prompts (5/8 identical to AR versus 4/8). Report it as "same behaviour as
  stock speculative decoding", not "identical to AR".

---

## 3. The AR baseline problem (read this before any comparison with AR)

Until the overnight review, "AR" meant our verifiers with zero drafters. That is **not** stock vLLM AR:

- attaching any custom proposer disables async scheduling and forces the older model runner in vLLM 0.32;
- our verifiers had 60% (8B) or 80% (14B) of GPU memory and shared the GPU with an idle drafter process.

Measured gap, 4 GPUs, phased test, output tok/s:

| | low load | high load | whole run |
|---|---|---|---|
| 8B stock vLLM AR (90% memory, no proposer) | 1600 | 8438 | 3237 |
| 8B "AR with proposer attached" (least-loaded routing) | 1462 | 6889 | 2852 |
| 14B stock vLLM AR | 896 | 4887 | 1914 |
| 14B "AR with proposer attached" (least-loaded routing) | 846 | 4592 | 1804 |

Single-GPU isolation (8B, 64 concurrent): stock 1877 tok/s; stock with async scheduling off 1699; proposer attached
1781; proposer with a larger scheduled-token budget 1763. So on one GPU the proposer path costs about 5% and is
explained by async scheduling. The rest of the fleet-level gap (8B: 18% at high load) comes from the warm-standby
deployment (reduced verifier memory and/or the resident drafter process) and has **not** been separated further.

Consequence: every statement of the form "adaptive is as fast as AR at high load" below is true only against the
proposer-attached AR. Against stock vLLM AR, all our configurations are about 20% (8B) or 7-10% (14B) slower at
high load.

---

## 4. Phased test: low (32 concurrent) -> high (256) -> low, 4 GPUs

Closed-loop load, Spec-Bench prompts, output capped at 512 tokens. Phases last about 4 min each for 8B and 13 min
for 14B. Slow loop: min interval 60 s, window 30 s (shorter than the 180 s defined in the midterm report, because
the phases are short).

### 4.1 Llama-3.1-8B + 1B drafter (figure: `figs/fleet_phased_8b.png`)

Output tok/s, mean [min-max] over 3 runs unless marked:

| Configuration | low | high | low | whole run |
|---|---|---|---|---|
| Stock vLLM AR (1 run) | 1600 | 8438 | 1634 | 3237 |
| AR with proposer, round-robin | 1454 [1450-1456] | 6607 [6581-6656] | 1454 [1450-1458] | 2811 [2804-2820] |
| AR with proposer, least-loaded (1 run) | 1462 | 6889 | 1464 | 2852 |
| Static 3V+1D | 1842 [1836-1847] | 5429 [5373-5470] | 1836 [1828-1845] | 3115 [3101-3132] |
| Static 2V+2D (1 run) | 1786 | 4090 | 1762 | 2733 |
| Routing-only 3V+1D | 1849 [1841-1859] | 5644 [5585-5692] | 1847 [1841-1855] | 3168 [3151-3180] |
| Adaptive v1 (1 run) | 1841 | 6771 | 1788 | 3319 |
| Adaptive v2 | 1737 [1733-1742] | 6692 [6635-6734] | 1781 [1771-1789] | 3236 [3217-3249] |

Median time per output token (ms), low / high / low: stock AR 18.9 / 28.3 / 18.6; AR with proposer 21.0 / 36.2 /
21.0; static 3V+1D 17.3 / 44.8 / 17.4; adaptive v2 18.5 / 35.8 / 18.0.

- Run-to-run spread is about 1%, so differences of 2-4% between configurations are real.
- Low load: SD with one drafter GPU is 15% faster than stock AR and 27% faster than AR with proposer.
  A second drafter GPU does not help (2V+2D below 3V+1D).
- High load: each fixed SD split loses (3V+1D is 18% below AR with proposer). The adaptive policies return to 4V
  and match AR with proposer; they remain 20% below stock AR.
- Whole run: adaptive v1/v2 are 2-7% above the best static split and 14-18% above AR with proposer, and equal to
  stock AR within 3% (3319 / 3236 versus 3237). The whole-run number depends on the phase mix (about 70% of the
  wall time is low load); it is not a general figure of merit.
- v2 made 6-8 role changes per run. Two of them are failed probes in the first phase (to 2V+2D and to 4V), which
  is why its first low phase is 6% below static 3V+1D.

### 4.2 Qwen3-14B + 0.6B drafter (figure: `figs/fleet_phased_14b.png`), single runs

| Configuration | low | high | low | whole run |
|---|---|---|---|---|
| Stock vLLM AR | 896 | 4887 | 896 | 1914 |
| AR with proposer, round-robin | 842 | 3748 (*) | 841 | 1700 (*) |
| AR with proposer, least-loaded | 846 | 4592 | 843 | 1804 |
| Static 3V+1D | 957 | 3741 | 960 | 1858 |
| Static 2V+2D | 1043 | 2122 | 1043 | 1560 |
| Routing-only 3V+1D | 956 | 3823 | 961 | 1870 |
| Adaptive v2 | 1032 | 4416 | 1016 | 2049 |

(*) This run contains a 130 s stall of all four verifiers (see section 8); without it the high phase is about 4400.

- Single-GPU baseline for this pair (`results/baseline_qwen14`): colocated SD / AR is 1.90x at 8 concurrent,
  1.34x at 32, 0.95x at 64 (8B: 1.84x, 1.15x, 0.68x). A heavier verifier moves the break-even to higher concurrency.
  The 0.6B drafter beats the 1.7B drafter at every load.
- Low load: here the second drafter GPU helps (2V+2D 1043 > 3V+1D 957 > stock AR 896). This is the opposite of 8B.
- Adaptive v2 found 2V+2D by itself in both low phases and went to 4V under queueing (figure
  `figs/fleet_roles_14b_v2.png`). Whole run it is 13.6% above AR with proposer (least-loaded) and 7% above stock AR;
  in the high phase it is 10% below stock AR.

---

## 5. Azure conversation trace replay (open loop, real arrivals), 8B + 1B, 4 GPUs

Arrival times and lengths from the Azure LLM inference trace; prompt text from ShareGPT cut to the trace's input
length (capped at 1024 tokens); output length from the trace. Slow loop with the report's 180 s minimum interval and
a 60 s window. Throughput is equal across configurations (arrival-bound), so latency is the metric. Single runs.
Figure: `figs/fleet_trace_latency.png`.

| Configuration | Light load: mean / P99 end-to-end (s) | Heavy load: mean / P99 end-to-end (s) |
|---|---|---|
| Stock vLLM AR | 3.97 / 11.8 | 7.09 / 18.6 |
| AR with proposer | 4.36 / 13.2 | 7.87 / 21.2 |
| Static 3V+1D | 3.57 / 11.4 | 24.30 / 80.1 |
| Static 2V+2D | 4.52 / 15.6 | not run |
| Routing-only 3V+1D | 3.57 / 11.4 | 22.03 / 67.6 |
| Adaptive v1 (start 3V+1D) | 4.32 / 14.7 (moved to 2V+2D, wrong) | 8.11 / 21.9 |
| Adaptive v2 (start 3V+1D) | 3.53 / 11.2 (never moved) | 8.79 / 28.5 |
| Adaptive v2 (start 4V) | 4.34 / 13.0 (never moved) | |
| Adaptive v3 (first version, start 4V) | invalid: 2 min host stall | 8.10 / 21.3 |
| Adaptive v3.1 (light: start 4V; heavy: start 3V+1D) | 3.71 / 12.5 | 8.45 / 29.5 |

Light = trace minutes 24-49 at 1.25x (about 9 running requests per verifier). Heavy = whole trace at 2.5x (about
26-30 per verifier with four verifiers).

- Light load: static 3V+1D is 10% better than stock AR and 18% better than AR with proposer in mean latency.
- Heavy load: any fixed SD split is about 3x worse than AR (three verifiers cannot keep up). All adaptive versions
  return to four verifiers and land within 3-12% of AR with proposer, and 14-24% behind stock AR.
- v1 is wrong on the light trace (adds a second drafter and stays there).
- v2 does not explore on real traces: its "load is stable" gate is never satisfied, so the result equals whatever
  split it started with (3.53 s from 3V+1D, 4.34 s from 4V). On the heavy trace two failed probes cost it 12%.
- v3 fixed the heavy-trace cost (8.10 s, one aborted probe). On the light trace started from 4V it found 3V+1D after
  3 minutes, but that run was hit by a 2-minute stall of all engines, so its latency numbers are not usable.

---

## 6. What the evidence supports

1. Disaggregated SD with an overlapped drafter works on stock vLLM without patching it, and removes the
   high-concurrency collapse of colocated SD.
2. The best split depends on load, on the model pair **and on the request shape**: with short inputs and long
   outputs, 8B wants 3V+1D at low load and 14B wants 2V+2D; at high load both want 4V; on the Azure trace (long inputs,
   short outputs) 8B still wants 3V+1D at light load but 14B wants 4V throughout (section 9c). No fixed split is best
   across these cases.
3. A controller that moves GPUs between the two pools tracks the best fixed split in each regime in the phased test
   (both model pairs) and avoids the 3x latency blow-up of fixed SD splits on the heavy trace.
4. Low load with generation-heavy requests is where the gain is: 15% (8B) to 16% (14B, 2V+2D) more throughput than
   stock vLLM AR in the phased test; 10% lower mean latency for 8B on the light trace; **none for 14B on the trace**.
5. Warm standby makes a role change cost under a second; with the 60 s interval used in the phased test the v2
   policy made 6-8 changes per 12-minute run without oscillating.

## 7. What the evidence does NOT support (do not claim)

- **Not** "better than AR at high load". Against stock vLLM AR we are about 20% (8B) / 10% (14B) slower there.
  The cause is our deployment (proposer path plus warm standby), not the controller.
- **Not** "adaptive beats AR overall" for 8B: whole-run it equals stock AR within 3%, and that number depends on
  the phase mix. For 14B the whole-run gain over stock AR is 7% in one run.
- **Not** "v2 or v3 beats v1": v1 is best on the 8B phased test and the heavy trace; it fails on the light trace
  and needs per-model thresholds.
- **Not** "the controller found the best split on the light trace" for v2: it did not move.
- **Not** "tuning-free": constants remain (fast-loop thresholds, margins, intervals). v2/v3 only remove the
  per-model drafter cap and batch thresholds of the slow loop.
- **Not** "multiple drafters help" in general: true for 14B at low load, false for 8B.
- Only two model pairs, 4 GPUs, one machine shared with other users. 14B and all trace results are single runs.

## 8. Known problems and open items

- **Unexplained stalls.** Twice in about 20 hours all engines of a run stopped producing tokens together for
  about 2 minutes (14B AR phased run at 02:21 UTC; 8B light-trace v3 run at 11:37 UTC). The second began before any
  controller action. The first involved no drafters. No system activity records were kept. Host and GPU monitors
  were added for the last chain (`results/overnight/host_vmstat_chain4.log`, `gpu_dmon_chain4.log`).
- **Fleet-level AR gap not attributed** beyond the 5% from async scheduling (section 3). Cheapest next step: a
  fleet of proposer-attached verifiers at 90% memory with no resident drafter.
- **Drafter latency.** A drafter call for 8 tokens takes 38 ms for one request and 132 ms for more than 32, because
  each call is a new request to a stock server. A stateful drafter would raise the 21% draft-ready share.
- **Minimum interval.** The phased tests used 60 s. Only the trace runs used the 180 s from the midterm report.
- Not done: 32B / 70B targets; EAGLE-style drafters; cold-restart reconfiguration (only warm standby is implemented).

## 9. Last chain: hardware validation of v3.1 (single runs)

v3.1 = v3 with two defects fixed after its first hardware run: a start-up ramp is no longer treated as pressure
(the first v3 run took a GPU back 25 s into the phased test and then locked itself at 4V for the whole run, i.e.
it degenerated to AR: 2862 tok/s whole-run), and a queue-triggered move is remembered only briefly. A model-free
congestion hint was also added (requests more than 25% slower than at lighter batches of the same split).
The simulation suite passes on 7 of 8 random seeds; in one heavy-trace seed it reaches four verifiers late.

| Experiment | v3.1 | For comparison |
|---|---|---|
| 8B phased, tok/s low / high / low, whole run | 1737 / 6823 / 1788, 3259 | v2 3236, v1 3319, static 3V+1D 3115, stock AR 3237 |
| 14B phased, tok/s low / high / low, whole run | 1048 / 4412 / 1040, 2077 | v2 2049, static 3V+1D 1858, static 2V+2D 1560, stock AR 1914 |
| 8B heavy trace, mean / P99 end-to-end (s) | 8.45 / 29.5 | stock AR 7.09, AR with proposer 7.87, v1 8.11, v2 8.79, first v3 8.10 |
| 8B light trace started from 4V, mean / P99 (s) | 3.71 / 12.5 | static 3V+1D 3.57, stock AR 3.97, AR with proposer 4.36, v2 from 4V 4.34 |

Behaviour:

- 8B phased: 6 role changes. Two failed probes in the first phase (to 2V+2D and to 4V), 4V in the high phase,
  back to 3V+1D in the last phase directly from the learned table (no probe).
- 14B phased: found 2V+2D within 2 minutes, went to 4V through the queue rule 25-50 s after the load step, one
  aborted probe at high load (40 s), then 4V -> 3V+1D -> 2V+2D from the table and one aborted probe to 1V+3D.
  Whole run 8.5% above stock AR; high phase 10% below stock AR.
- Heavy trace: one role change (queue rule at 145 s), no probes toward fewer verifiers afterwards. It is 7% behind
  AR with proposer because of the first 2.4 minutes spent at 3V+1D; v1 and the first v3 reacted faster (84 s, 50 s).
- Light trace from 4V: moved to 3V+1D at 3 minutes (the first moment the 180 s interval allows), tried 2V+2D once
  and aborted it after 25 s, then stayed at 3V+1D for 83% of the run. This is the first policy that finds the right
  split on a real trace when it does not start there. It ends 4% behind static 3V+1D and 7% ahead of stock AR.
- No stall occurred in this chain (monitors: `results/overnight/host_vmstat_chain4.log`, `gpu_dmon_chain4.log`).

Assessment: v3.1 is the only version without a failed scenario in these four tests, but it has one run per
scenario, the first v3 run failed outright, and it was fixed after seeing the results. Treat it as a candidate,
not a validated result. Remaining weaknesses: slow first reaction when starting in the wrong split under heavy
load (it waits for a queue or for the minimum interval), and the unavoidable cost of failed probes (6% in the
first phase of the 8B phased test).

## 9b. Does a larger verifier help? Qwen3-32B, unquantized on two GPUs and quantized on one (2026-11-22)

Stock colocated SD with the 0.6B drafter, k=3, same workloads as the 8B and 14B single-GPU baselines, single runs.
Unquantized 32B needs two GPUs per verifier (tensor parallel); `results/baseline_qwen32tp2`. The two official
quantized versions fit on one GPU; `results/baseline_qwen32q`.

SD / AR output throughput:

| Verifier | 8 concurrent | 32 concurrent | 64 concurrent | AR ms per token at 8 / 64 concurrent (ratio) |
|---|---|---|---|---|
| Llama-3.1-8B bf16, 1 GPU (+1B) | 1.84 | 1.15 | 0.68 | 18.4 / 25.7 (1.40x) |
| Qwen3-14B bf16, 1 GPU (+0.6B) | 1.90 | 1.34 | 0.95 | 34.2 / 52.7 (1.54x) |
| Qwen3-32B bf16, 2 GPUs (+0.6B) | 1.73 | 1.43 | 1.06 | 41.5 / 67.8 (1.63x) |
| Qwen3-32B AWQ 4-bit, 1 GPU (+0.6B) | 1.54 | 0.85 | 0.75 | 23.5 / 68.8 (2.93x) |
| Qwen3-32B FP8, 1 GPU (+0.6B) | 1.86 | 0.90 | 0.69 | 40.9 / 78.2 (1.91x) |

- With unquantized models the break-even moves to higher concurrency as the verifier grows: at 32 concurrent
  1.15 -> 1.34 -> 1.43, at 64 concurrent 0.68 -> 0.95 -> 1.06. On ShareGPT, 32B SD is +23% at 4 req/s and +10% at
  8 req/s, where 14B SD was already level with AR.
- The low-concurrency gain does not grow (1.73 for 32B): the 0.6B drafter is accepted less often
  (about 2.5 tokens per round, versus 2.6 on 14B and 3.1 for the 8B pair).
- The quantized 32B models do not follow the trend. Their AR step slows down much faster with concurrency
  (last column), so they are compute-bound early, which is where verifying extra tokens hurts. The FP8 model also
  leaves only 18k tokens of KV cache next to a drafter (time to first token 25-43 s at 32+ concurrent). So the
  break-even depends on the per-step cost structure, not on parameter count.
- Caveats: the 32B bf16 pair runs with tensor parallelism and with NCCL peer-to-peer disabled (see below), so its
  absolute speed is lower than it would be on a healthy two-GPU link, and it is not strictly comparable with the
  single-GPU rows. This is colocated SD only; the disaggregated system and the controller were not run on 32B.

**Multi-GPU start-up on this machine.** Any tensor-parallel vLLM engine hangs at start-up with default settings
(first attempt: 2.5 h with no progress). A two-process PyTorch NCCL test reproduces it. Working settings:
`NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce` (both needed; ready in 45 s for a small model). Use
`TP=2 NCCL_P2P_DISABLE=1 VLLM_EXTRA="--disable-custom-all-reduce" scripts/bench/run_coloc_generic.sh ...`.

## 9c. Azure trace replay on Qwen3-14B + 0.6B, 4 GPUs (2026-11-22 evening, single runs)

Replay speed halved relative to the 8B runs so that the load per verifier is comparable: light = trace minutes
24-36.5 at 0.625x (about 7 running requests per verifier with four verifiers), heavy = minutes 0-30 at 1.25x
(about 23 per verifier). Slow loop v3.1 with the 180 s minimum interval. Data: `results/fleet/q14t_stock`, `q14t`.

| Configuration | Light: mean / P99 end-to-end (s) | Heavy: mean / P99 end-to-end (s) |
|---|---|---|
| Stock vLLM AR | 6.41 / 22.3 | 13.53 / 33.6 |
| Static 3V+1D | 6.86 / 26.1 | 45.59 / 115.0 |
| Static 2V+2D | 24.28 / 126.5 | 452 / 825 (queue runs away) |
| Adaptive v3.1 (start 3V+1D) | 6.81 / 24.0 | 14.95 / 38.3 |

Median time per output token, light: stock AR 42.3 ms, static 3V+1D 46.7 ms, adaptive 45.1 ms.

- On this workload SD gives **no benefit** for 14B: stock AR is the best configuration at both load levels. This is
  the opposite of the phased test, where 2V+2D beat stock AR by 16% at low load.
- The difference is the request shape. The phased test uses Spec-Bench prompts (short input, outputs run to the
  512-token cap). The Azure conversation trace has long inputs (median about 1000 tokens) and short outputs (median
  about 130). SD only accelerates generation; giving up verifiers slows prompt processing, which dominates here.
- For 8B on the light trace SD did win (static 3V+1D 3.57 s versus stock AR 3.97 s). So whether SD pays depends on
  load, on the model pair, and on the input/output length mix.
- The controller did the right thing in both runs: it moved to four verifiers at about 3 minutes and stayed there
  (one probe toward 3V+1D in the heavy run, aborted after 42 s). It ends 6% (light) and 10% (heavy) behind stock AR,
  which is the fixed cost of our deployment (section 3).
- Correction to section 4.2 and section 6 item 2: "14B wants 2V+2D at low load" holds only for short-input,
  long-output requests. On the Azure trace the best split for 14B is 4V at every load level.

## 9d. Long-output workload on Qwen3-14B + 0.6B, 4 GPUs (2026-11-23, single runs)

Azure arrival times, but with a generation-heavy request shape: input capped at 256 tokens, output = 4x the trace's
output length clipped to 64-1024 tokens. This is a real arrival pattern with a chosen request shape, not a verbatim
trace. Replay speed lowered so that the load per verifier matches the earlier runs: light = 1,488 requests at
1.24 req/s (output mean 494 tokens, about 5 running per verifier); heavy = 2,441 requests at 1.70 req/s (output mean
724, about 11 per verifier with four verifiers). v3.1 with the 180 s minimum interval. Data: `results/fleet/q14L_stock`, `q14L`.

| Configuration | Light: mean / P99 end-to-end (s), median ms per token | Heavy: mean / P99 end-to-end (s), median ms per token |
|---|---|---|
| Stock vLLM AR | 17.23 / 36.0, 34.7 | 26.22 / 38.1, 36.0 |
| Static 3V+1D | 11.27 / 31.3, 24.2 | 29.08 / 43.7, 40.9 |
| Static 2V+2D | 11.40 / 31.1, 24.5 | not run |
| Adaptive v3.1 (start 3V+1D) | 14.02 / 38.3, 28.5 | 27.94 / 42.6, 38.6 |

- Light load: SD with one drafter GPU cuts mean latency by 35% against **stock** vLLM AR (1.43x faster per token).
  This is the largest gain over stock AR in the project. 2V+2D is level with 3V+1D at this load.
- Same model, same arrivals, opposite outcome from section 9c (static 3V+1D was 7% slower than stock AR there):
  whether SD pays depends on how much of a request is generation.
- Heavy load: stock AR is best; static 3V+1D is 11% slower.
- The controller captured only part of the light-load gain (19% better than stock AR, 24% worse than static 3V+1D).
  At 3 min it probed taking the drafter GPU back; with few requests in flight the arrival noise changed the load by
  46% during the probe, so the result was judged "not comparable" and the move was kept. It stayed at four verifiers
  for 7.5 minutes until the learned table moved it back. 37% of the run was spent at the wrong split. A later probe to
  2V+2D was aborted for the same reason. **Weakness of v3.1: at sparse load, arrival noise defeats the probe comparison.**
  In the heavy run it made 5 changes and ended 6.5% behind stock AR, ahead of static 3V+1D.

## 9e. Long-output workload on Llama-3.1-8B + 1B, 4 GPUs (2026-11-23, single runs)

Same construction as 9d (Azure arrivals, input <= 256, output = 4x trace clipped to 64-1024), replayed twice as fast
because 8B is about twice as fast: light = 3,173 requests at 2.65 req/s (about 5.5 running per verifier), heavier =
5,039 requests at 3.52 req/s (about 12 per verifier). Data: `results/fleet/f8L_stock`, `f8L`.

| Configuration | Light: mean end-to-end (s), vs stock AR | Heavier: mean end-to-end (s), vs stock AR |
|---|---|---|
| Stock vLLM AR | 8.74 | 14.10 |
| Static 3V+1D | 6.16, -29% | 10.64, -25% |
| Static 2V+2D | 5.88, -33% | not run |
| Adaptive v3.1 (start 3V+1D) | 7.59, -13% | 12.57, -11% |

- The generation-heavy gain reproduces on the second model (14B: -35%). The "heavier" level is still below the SD
  break-even for 8B (12 running per verifier), so SD wins at both levels here.
- The controller repeats the 9d mistake: at 3 min it probes taking the drafter GPU back, arrival noise makes the
  comparison invalid, and it stays at four verifiers for 7 minutes (36% of the run). It captures about 40% of the gain.

## 9f. BurstGPT conversation log, real arrivals and real lengths, 8B and 14B, 4 GPUs (2026-11-23, single runs)

BurstGPT (ChatGPT and GPT-4 conversation logs on Azure). Nothing about the request lengths is modified: input median
about 550 tokens, output median about 250, 24% of requests have output longer than input (inputs capped at 2500 and
outputs at 1024 to fit the context window; under 1% of requests affected). The log is sparse (0.03 req/s over 61 days),
so the densest 3000-request daytime windows (12-14 h each, about 4.6x variation in arrival rate) are each compressed
to 20 minutes, and higher load is obtained by superposing non-overlapping windows: 14B light 1 window (2.5 req/s),
14B heavy 2 (5 req/s), 8B light 2 (5 req/s), 8B heavy 4 (10 req/s). Data: `results/fleet/q14B*`, `f8B*`.

Mean end-to-end latency (s) and change versus stock AR:

| Configuration | 14B light | 14B heavy | 8B light | 8B heavy |
|---|---|---|---|---|
| Stock vLLM AR | 11.15 | 15.31 | 6.11 | 7.75 |
| Static 3V+1D | 11.83, +6% | 30.15, +97% | 5.89, -4% | 14.10, +82% |
| Static 2V+2D | 14.42, +29% | not run | 9.71, +59% | not run |
| Adaptive v3.1 (start 3V+1D) | 11.84, +6% | 17.33, +13% | 5.86, -4% | 9.27, +20% |

- On this real conversation traffic SD gives at most a 4% gain (8B, light) and is otherwise level or worse.
  A second drafter GPU is always worse. Fixed SD splits roughly double latency at heavy load.
- Controller: under heavy load it returns to four verifiers within 2-3 minutes in both models and avoids the
  doubling, but ends 13-20% behind stock AR. In the 8B heavy run it twice moved a GPU to drafting on a wrong
  prediction from the learned table (entries recorded at a different load level) and reverted; that run is its worst
  heavy-load result. Under light load it stays at or returns to the best fixed split (within 1%).

## 9g. All trace-style experiments together

Change in mean end-to-end latency of the best fixed SD split versus stock vLLM AR at light load, and the best
configuration at heavy load:

| Request shape (input / output median tokens) | Model | Light load: best SD split vs stock AR | Heavy load: best |
|---|---|---|---|
| Azure conversation as recorded (about 1000 / 130) | 8B | 3V+1D, -10% | AR (fixed SD about 3x worse) |
| Azure conversation as recorded | 14B | +7% (AR is best) | AR (3.4x worse) |
| BurstGPT conversation as recorded (about 550 / 250) | 8B | 3V+1D, -4% | AR (+82%) |
| BurstGPT conversation as recorded | 14B | +6% (AR is best) | AR (+97%) |
| Generation-heavy, constructed (256 / about 370-1000) | 8B | 2V+2D, -33% | SD still -25% (load below break-even) |
| Generation-heavy, constructed | 14B | 3V+1D, -35% | AR (+11%) |

- The gain from SD is set by how much of a request is generation. Both real conversation traces are input-heavy and
  give between -10% and +7%. Only the generation-heavy shape gives 30% or more, and that shape was chosen by us.
- At heavy load stock AR is best in every case where the load actually exceeds the break-even.
- A second drafter GPU helps only with generation-heavy requests.
- Controller across these runs: it always avoids the worst case at heavy load (within 6-20% of stock AR, versus
  +82% to 3.4x for a fixed SD split); at light load on real traces it matches the best fixed split within 6%; on the
  generation-heavy shape it captures about 40-55% of the available gain because of the sparse-load probing defect.

## 9h. Where the AR deployment overhead comes from, and a fix (2026-11-23)

8B, 4 GPUs, phased test, all four GPUs verifying (no SD), least-loaded routing, one factor changed at a time.
Data: `results/fleet/ovh_*`. Output tok/s:

| # | Deployment | low | high | high vs #1 | low vs #1 |
|---|---|---|---|---|---|
| 1 | stock vLLM, 90% memory, no drafter | 1601 | 8454 | | |
| 2 | stock vLLM, 60% memory, no drafter | 1589 | 7262 | -14.1% | -1.7% |
| 3 | stock vLLM, 60% memory, idle resident drafter | 1589 | 7253 | -14.2% | -1.5% |
| 4 | proposer attached, 90% memory, no drafter | 1469 | 7876 | -6.8% | -8.5% |
| 5 | proposer attached, 60% memory, no drafter | 1453 | 6864 | -18.8% | -9.8% |
| 6 | proposer attached, 60% memory, idle resident drafter (the deployment used so far) | 1463 | 6883 | -18.6% | -9.5% |

Rows 1 and 6 reproduce the earlier runs (8438 and 6889). Attribution: the verifier memory share (90% -> 60%) costs
13-14% at high load and 1-2% at low load; the proposer path (async scheduling disabled, older model runner) costs
about 7% at high load and 8-9% at low load; an idle resident drafter process costs nothing. The two factors multiply
to the observed 18.6%. Why a smaller memory budget slows decoding without any queueing (KV cache 104k tokens, about
half used) was not identified.

**Fix by configuration.** Verifier 85% + drafter 8% of GPU memory (`VERIFIER_MEM=0.85 DRAFTER_MEM=0.08`, fleet
`results/fleet/mem85`; verifier KV 197k tokens, drafter KV 27k tokens), single runs:

| Configuration at 85% + 8% | low | high | low | whole run | high load vs the 60% deployment |
|---|---|---|---|---|---|
| AR with proposer (4V) | 1472 | 7733 | 1488 | 2962 | +12% |
| Static 3V+1D | 1861 | 6359 | 1880 | 3324 | +18% |
| Routing-only 3V+1D | 1893 | 6533 | 1885 | 3371 | +17% |
| Stock vLLM AR (reference) | 1601 | 8454 | 1634 | 3233 | |

- At high load AR with proposer is now 8.5% behind stock AR (was 19%).
- The low-load SD gain is intact (16-17% over stock AR); the smaller drafter budget is sufficient.
- Whole run, static 3V+1D and routing-only now exceed stock AR (+2.8%, +4.3%); at 60% they were below it.
- **All earlier 8B fleet results (sections 4.1, 5, 9, 9e, 9f) used the 60% deployment**, so their high-load and
  whole-run comparisons against stock AR are pessimistic by roughly 13 points. Low-load results are unaffected.
  The adaptive policy has not been run at 85% yet. 14B runs used 80% (weights alone are 27.5 GiB, 57% of the 48 GiB card).

## 9i. Repeats of the v3.1 policy (2026-11-23): three runs per scenario

| Scenario | Run 1 | Run 2 | Run 3 | Mean [min-max] | Reference |
|---|---|---|---|---|---|
| 8B phased, whole-run tok/s | 3259 | 3248 | 3230 | 3246 [3230-3259] | static 3V+1D 3115, stock AR 3235, v2 3236 |
| 8B heavy Azure trace, mean latency (s) | 8.45 | 8.44 | 8.46 | 8.45 | stock AR 7.09, AR with proposer 7.87, static 3V+1D 24.30 |
| 8B light Azure trace from 4V, mean latency (s) | 3.71 | 3.75 | 3.79 | 3.75 | static 3V+1D 3.57, stock AR 3.97 |
| 14B phased, whole-run tok/s | 2077 | 2060 | 2057 | 2065 [2057-2077] | stock AR 1914, static 3V+1D 1858, static 2V+2D 1560 |

The controller's decisions are the same in every run (8B phased: 6 role changes; heavy trace: one move at 2.3-2.4
min; light trace: to 3V+1D at 3.0 min, one aborted probe to 2V+2D at 6.0 min; 14B phased: 10-11 changes at the same
times). Spread is 1-2%. No stalls, no request errors. v3.1 can now be described as reproducible on these four
scenarios; its two known defects (sections 9d/9e and 9f) were not changed for these repeats.

## 9j. Rerun of the key 8B comparisons with verifier 85% + drafter 8% memory (2026-11-23/24)

Fleet `results/fleet/m85` (plus `mem85`), v3.1 unchanged. 14 runs, no request errors, no stalls.

Phased test, output tok/s:

| Configuration | low | high | low | whole run [range] |
|---|---|---|---|---|
| Adaptive v3.1 at 85% (3 runs) | 1751 | 7641 | 1811 | 3392 [3377-3405] |
| Static 3V+1D at 85% (3 runs) | 1866 | 6339 | 1875 | 3320 [3312-3325] |
| Routing-only 3V+1D at 85% (1 run) | 1893 | 6533 | 1885 | 3371 |
| AR with proposer at 85% (1 run) | 1472 | 7733 | 1488 | 2962 |
| Stock vLLM AR (2 runs) | 1601 | 8446 | 1634 | 3235 |
| Adaptive v3.1 at 60% (3 runs, section 9i) | 1724 | 6840 | 1778 | 3246 |

With the larger verifier share the adaptive policy is 4.9% above stock AR whole-run (it was level at 60%) and 9.5%
below it in the high phase (was 19%). Six role changes in each run.

Trace replays, mean end-to-end latency versus stock vLLM AR:

| Trace | Configuration | at 60% + 12% | at 85% + 8% |
|---|---|---|---|
| Azure heavy | AR with proposer | +11% | +11% |
| Azure heavy | Static 3V+1D | +242% | +187% |
| Azure heavy | Adaptive v3.1 | +19% | +21% |
| Azure light | Static 3V+1D | **-10%** | **+18%** |
| Azure light | Adaptive v3.1 from 4V | -6% | +10% |
| BurstGPT heavy | Static 3V+1D | +82% | +87% |
| BurstGPT heavy | Adaptive v3.1 | +20% | +20% |
| BurstGPT light | Static 3V+1D | **-4%** | **+15%** |
| BurstGPT light | Adaptive v3.1 | -4% | +13% |

- **The 85% + 8% split is not a general fix.** On the light traces SD goes from a small gain to a clear loss. Cause:
  the drafter's KV cache shrinks from 88.8k to 26.7k tokens; with long inputs (about 1000 tokens) one drafter must
  hold the contexts of all requests on three verifiers, which no longer fits, so drafts stop being ready. The phased
  test has short inputs and does not show this. The statement in section 9h that the low-load SD gain is intact
  holds only for short inputs.
- The verifier memory share does not help the heavy traces (about 20-26 running requests per verifier); it matters
  only at the 64 per verifier of the phased high phase. The expectation in section 9h that earlier heavy-trace
  results were pessimistic by about 13 points was wrong: **the 60% trace results stand as they are.** Only the
  phased high phase was pessimistic.
- With the unfavourable split the adaptive policy stayed at four verifiers on both light traces (95% and 83% of the
  time) and beat static 3V+1D there: it detected that SD did not pay under this deployment.
- The memory split is a real trade-off: verifier cache matters at high concurrency, drafter cache matters with long
  inputs. A middle split (verifier 80%, drafter 12%) is being tested (section 9k).

## 9k. Middle memory split for 8B: verifier 80% + drafter 12% (2026-11-24, single runs)

Fleet `results/fleet/m80` (verifier KV 177k tokens, drafter KV 88.8k tokens, the same drafter cache as the 60% deployment).

Phased test, output tok/s low / high / low / whole run:

| Configuration | 60% + 12% | 80% + 12% | 85% + 8% |
|---|---|---|---|
| AR with proposer | 1463 / 6883 / 1464 / 2858 | 1472 / 7557 / 1493 / 2949 | 1472 / 7733 / 1488 / 2962 |
| Static 3V+1D | 1844 / 5373 / 1828 / 3101 | 1881 / 6100 / 1877 / 3285 | 1861 / 6359 / 1880 / 3324 |
| Adaptive v3.1 | 1737 / 6823 / 1788 / 3259 | 1767 / 7476 / 1799 / 3372 | 1725 / 7691 / 1809 / 3377 |

Stock vLLM AR: 1601 / 8454 / 1634 / 3233.

Light traces, mean end-to-end latency versus stock vLLM AR:

| Scenario | 60% + 12% | 80% + 12% | 85% + 8% |
|---|---|---|---|
| Azure light, static 3V+1D | -10% | -10% | +18% |
| Azure light, adaptive v3.1 from 4V | -6% | -7% | +10% |
| BurstGPT light, static 3V+1D | -4% | -2% | +15% |

- 80% + 12% keeps both sides: almost all of the high-concurrency recovery (adaptive whole-run 3372, +4.3% over stock AR;
  high phase 11.6% below stock AR versus 19% at 60%) and the full long-input SD gain (drafter cache unchanged).
- The 60% verifier share used originally was simply too conservative; 85% + 8% over-corrected by starving the drafter.
- **Which 8B numbers to use:** phased test -> the 80% + 12% runs (one run each so far); heavy traces -> the original
  60% runs remain valid (memory share has no measurable effect there); light traces -> the original 60% runs remain
  valid (80% + 12% reproduces them within 2 points).
- Controller behaviour at 80% + 12% is the same as before: 6 role changes in the phased test; on the light trace it
  moves from 4V to 3V+1D at 3.0 min, aborts one probe to 2V+2D, and stays at 3V+1D for 83% of the run.

Adaptive v3.1 versus stock vLLM AR for 8B, with the appropriate deployment for each row: phased whole run +4.3%
throughput (low phases +10%, high phase -12%); Azure light -6 to -7% latency; BurstGPT light -4%; Azure heavy +19%;
BurstGPT heavy +20%; long-output light -13% (static 3V+1D: -29%). Of the heavy-load gap, about 11 points are the
fixed cost of the proposer path (AR with proposer is itself 11% behind stock AR on the heavy Azure trace).

## 9l. Repeats at the final deployments (2026-11-24/25)

**8B phased, verifier 80% + drafter 12%, three runs each** (`results/fleet/m80`, `m80b`). Output tok/s:

| Configuration | low | high | low | whole run [range] |
|---|---|---|---|---|
| Adaptive v3.1 | 1748 | 7469 | 1796 | 3355 [3333-3372] |
| Static 3V+1D | 1872 | 6087 | 1867 | 3273 [3259-3285] |
| Stock vLLM AR (2 runs) | 1601 | 8446 | 1634 | 3235 |

These are the 8B phased numbers to report: adaptive +3.7% over stock AR and +2.5% over static 3V+1D whole-run; six
role changes in every run.

**14B long-output and BurstGPT sets, second run** (`q14L2*`, `q14B2*`). Mean end-to-end latency versus stock AR,
run 1 / run 2:

| Scenario | Static 3V+1D | Static 2V+2D | Adaptive v3.1 |
|---|---|---|---|
| Long-output, light | -35% / -35% | -34% / -34% | -19% / -19% |
| Long-output, heavy | +11% / +11% | | +7% / +6% |
| BurstGPT, light | +6% / +5% | +29% / +29% | +6% / +7% |
| BurstGPT, heavy | +97% / +95% | | +13% / +13% |

Stock AR itself differs by under 0.1% between the two runs. The adaptive policy's moves happen at the same times in
both runs, including the wrong probe at 3.0 min in the long-output light scenario (back at 10.5 min both times), so
that defect is systematic.

## 9m. v3.2: letting the learned table override short memories (2026-11-25, single runs)

Cause of the defect in 9d/9e: after a probe whose result is not comparable (or after a queue), v3.1 writes a short
memory that forbids giving up a verifier for 2 x min_interval, even when the speed table already shows that the
other split is clearly faster. v3.2 (`"table_override": true`, default off) lets a table prediction of more than
3 x margin (15%) override such short memories; memories from measured failed probes are never overridden.
`tests/test_override.py`; simulations pass with the option off and on (7 seeds each).

Mean end-to-end latency versus stock vLLM AR (`results/fleet/q14v32`, `f8v32`):

| Scenario | Static 3V+1D | v3.1 | v3.2 |
|---|---|---|---|
| 14B long-output, light | -35% | -19% | -27% |
| 8B long-output, light | -29% | -13% | -23% |
| 8B long-output, heavier | -25% | -11% | -18% |
| 14B long-output, heavy | +11% | +7% | +6% |
| 14B BurstGPT, light | +6% | +6% | +6% |
| 8B Azure, heavy | +187% to +242% | +19% | +20% |
| 8B Azure, light, start at 4V | -10% | -7% | -6% |

Phased whole-run tok/s: 14B 2063 (v3.1: 2065, 3 runs); 8B at 80% + 12% 3343 (v3.1: 3355, 3 runs).

- In the three generation-heavy scenarios v3.2 captures roughly 70-80% of the available gain instead of 45-55%;
  time spent at the wrong split drops from 37% to 15%. Elsewhere it is within one point of v3.1.
- It does not prevent the wrong probe at 3 minutes; it shortens the recovery from 7.5 to 3 minutes (the remaining
  wait is the minimum interval). The gap to static 3V+1D is still 6-8 points.
- One run per scenario. The 8B long-output references were measured at the 60% deployment and v3.2 at 80% + 12%
  (the memory split does not matter at light load, section 9k).
- The slow-loop policy has now been revised four times after seeing results (v1 -> v2 -> v3 -> v3.1 -> v3.2).
  This history should be stated in the report.

## 9n. v3.2 repeated three times: not robust (2026-11-25)

Runs 2 and 3 of every v3.2 scenario (`results/fleet/q14v32b`, `f8v32b`; run 1 is section 9m). Mean end-to-end
latency versus stock vLLM AR per run; phased rows are whole-run tok/s.

| Scenario | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| 14B long-output, light | -27% | -28% | **-2%** |
| 14B long-output, heavy | +6% | +7% | +6% |
| 14B BurstGPT, light | +6% | +6% | +6% |
| 14B phased (stock AR 1914) | 2063 | 2054 | 2059 |
| 8B long-output, light | -23% | -22% | -22% |
| 8B long-output, heavier | -18% | -18% | -19% |
| 8B Azure, heavy | +20% | +20% | +21% |
| 8B Azure, light, start at 4V | -6% | **+9%** | -6% |
| 8B phased at 80% + 12% (stock AR 3235) | 3343 | 3353 | **3143** |

No request errors in the trace runs; one failed request in 14B phased run 3. Six scenarios repeat within one or
two points. Three scenarios each have one bad run out of three, so the single-run table in 9m was too favourable.

All three bad runs come from one flaw: a probe is judged by comparing speed before and after the move although
the in-flight load is not the same before and after.

1. 14B long-output light, run 3: 3V+1D was 54% faster (27.5 -> 42.3 tok/s per request); because requests finished
   sooner, in-flight load fell 32%, which crossed the 30% "not comparable" tolerance, and the move was reverted.
   In run 2 the load fell 28% and the same move was kept.
2. 8B phased, run 3: the return to 3V+1D in the last phase was 61% faster, but the new phase raised in-flight load
   from 24 to 31 (> 1.3x), so the early abort fired. The run then stayed at 4V (last phase 1515 instead of ~1810).
3. 8B Azure light, run 2: an arrival burst right after the switch (load 37 -> 47) put the speed at 35.4 against an
   abort line of 35.7 (0.9 x 39.6). Runs 1 and 3 saw the same burst and stayed just above the line. The abort was
   then remembered for 15 minutes on 30 seconds of evidence.

Fixes, both off by default and tested by replaying the logged numbers (`tests/test_equal_load.py`,
`tests/test_abort.py`; simulations pass with the options off and on, 7 seeds):

- v3.3 `judge_equal_load`: when load shifted by more than the tolerance, compare the new speed with the learned
  speed of the previous split at the new load; without table data, "fewer in flight and clearly faster" is a keep.
- v3.4 `abort_equal_load`: the early abort also compares at equal load when the table has data, never fires on a
  probe that is clearly faster, and is remembered in proportion to its evidence (floor 2 x min_interval).

Hardware validation of v3.3 (14B only) and v3.4 (both models, the three failing scenarios three times each) is
in `results/fleet/q14v33`, `f8v34`, `q14v34`; results are in the next section once the runs finish.

## 9o. Hardware validation of v3.3 and v3.4 (2026-11-25/26)

Mean end-to-end latency versus stock vLLM AR per run; phased rows are whole-run tok/s. v3.3 = v3.2 +
`judge_equal_load` (14B only, `results/fleet/q14v33`); v3.4 = v3.3 + `abort_equal_load` (`f8v34`, `q14v34`).
No request errors in any v3.4 run.

| Scenario | v3.2 (3 runs) | v3.3 | v3.4 | Static 3V+1D |
|---|---|---|---|---|
| 14B long-output, light | -27%, -28%, -2% | -31%, -31%, -31% | -31%, -29%, -32% | -35% |
| 14B long-output, heavy | +6%, +7%, +6% | +6% | +7% | +11% |
| 14B BurstGPT, light | +6%, +6%, +6% | +4% | +3% | +6% |
| 14B phased (stock AR 1914) | 2063, 2054, 2059 | **1912** | 2051 | 1858 |
| 8B long-output, light | -23%, -22%, -22% | | -27% | -29% |
| 8B long-output, heavier | -18%, -18%, -19% | | -17% | -25% |
| 8B Azure, heavy | +20%, +20%, +21% | | +21% | +187% or worse |
| 8B Azure, light, start at 4V | -6%, +9%, -6% | | -6%, **+8%**, -5% | -10% |
| 8B phased at 80% + 12% (stock AR 3235) | 3343, 3353, 3143 | | 3333, 3385, 3356 | 3273 |

- Fixed: 14B long-output light (six runs in a row at -29% to -32%; the wrong first probe is now undone after
  90 s) and 8B phased (three good runs, mean 3358).
- v3.3 alone failed the 14B phased run in the way v3.4 addresses (a 46% faster return to 3V+1D was aborted
  because the phase change raised load from 20 to 32). The single v3.4 run of that scenario was fine.
- **Not fixed: 8B Azure light from 4V still fails one run in three.** In run 2 the first probe was aborted at
  30 s with speed 39 -> 39 and load 37 -> 34: the table entry for the all-verifier split at that load, learned
  during the start-up ramp, was higher than the speed actually measured before the probe, so the equal-load rule
  aborted a probe that was not slower. 3V+1D was not retried until 17.9 min (it was then kept, 38 -> 50).
- Other scenarios are within one to three points of v3.2. Single-run cells stay single runs.
- Policy work stops here by decision of the project owner; the remaining failure is reported as is. The general
  lesson is that online before/after probing is fragile when load moves during the probe, in both directions,
  and each rule that corrects for it (tolerance, table lookup) has its own failure case.

## 10. Where things are

- Results: `results/fleet/` (f1-f8 = 8B fleets, q14* = 14B fleets; `bench_*` phased/sweep runs, `trace_*` trace
  replays, `events.jsonl` = controller log), `results/disagg/` (step 1), `results/baseline_qwen14/`,
  `results/ar_gap/` (single-GPU isolation), `results/overnight/master.log` (what ran when).
- Review material: `docs/policy_review_brief.md`, `docs/policy_review_notes.md`.
- Tables: `scripts/bench/compare_fleet.py`, `analyze_fleet_trace.py`; figures: `scripts/bench/make_summary_figs.py`.
