# Deliverable (2): Bottleneck profiling of colocated speculative decoding

> **Note for readers of this repository.** This file is the working record of the experiments, kept as it was written.
> Paths under `results/` point to raw output that is not published here, and the internal review notes it mentions
> (`docs/policy_review_*.md`) are not included. The README gives the consolidated picture.

Group 19, AMS 560. Data collected 2026-10-24 on one RTX 6000 Ada (48 GB), vLLM 0.32, Llama-3.1-8B-Instruct (target)
with Llama-3.2-1B-Instruct as standalone drafter. All runs greedy. Raw data under `results/profiling/`, scripts under
`scripts/profile/`. Baseline numbers referenced here come from `results/baseline/summary.csv` (deliverable 1).

## 1. Question

Deliverable (1) showed that speculative decoding (SD) gives 1.8-2x lower per-token latency at low load but falls to
0.65x of autoregressive (AR) throughput at concurrency 64, while acceptance length stays constant (3.07-3.08 on
ShareGPT at every request rate). The loss is therefore a system effect, not an algorithm effect. This document
measures where the time goes (4a), converts it to useful output (4b), shows how the bottleneck moves under a real
arrival trace (4c), and measures what it costs to move capacity between drafter and verifier (4d), which gives a
definition for the minimum interval between pool changes (4e).

## 2. Method for the stage cost model (4a)

Offline vLLM engines, batch held constant for 128 decode steps (`ignore_eos`), prompts cut from ShareGPT text to
exactly L tokens. Three engines are timed directly: AR 8B (one token per step), AR 1B (the drafter alone), and SD
with k in {1, 3, 5}. Per-step time = (decode wall time - prefill wall time) / number of steps; for SD the number of
steps is the number of speculative rounds reported by `vllm:spec_decode_num_drafts`. The decomposition is

    t_round(B, L, k) = k * t_1B(B, L)  +  [ t_verify(B, L, k+1) + overhead ]

so the bracketed verify-plus-overhead term is obtained by subtraction. It contains the target forward over k+1
tokens per sequence, rejection sampling, and scheduler work; these cannot be separated without kernel attribution,
which is left for later. Grid: B in {1, 4, 16, 64}, L in {128, 1024, 3072}, (64, 3072) skipped (KV cache).

## 3. Stage cost model results (4a)

| B | L | AR 8B step (ms) | 1B step (ms) | k=3 round (ms) | of which draft 3 x 1B | of which verify + ovh | draft share | tokens / round | SD k=3 vs AR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 128 | 17.7 | 3.2 | 28.0 | 9.6 | 18.3 | 0.34 | 2.91 | 1.84x |
| 1 | 1024 | 17.9 | 3.2 | 29.7 | 9.7 | 20.0 | 0.33 | 2.98 | 1.80x |
| 1 | 3072 | 18.2 | 3.3 | 33.7 | 10.0 | 23.6 | 0.30 | 3.20 | 1.73x |
| 4 | 128 | 18.1 | 3.4 | 31.9 | 10.1 | 21.8 | 0.32 | 2.88 | 1.63x |
| 4 | 1024 | 18.5 | 3.7 | 34.8 | 11.2 | 23.7 | 0.32 | 2.99 | 1.60x |
| 4 | 3072 | 19.7 | 4.0 | 39.2 | 12.0 | 27.1 | 0.31 | 3.32 | 1.67x |
| 16 | 128 | 18.6 | 3.6 | 38.5 | 10.8 | 27.7 | 0.28 | 3.03 | 1.46x |
| 16 | 1024 | 20.8 | 4.2 | 41.8 | 12.5 | 29.3 | 0.30 | 3.09 | 1.53x |
| 16 | 3072 | 25.8 | 5.5 | 57.3 | 16.4 | 40.9 | 0.29 | 3.12 | 1.41x |
| 64 | 128 | 21.7 | 4.1 | 77.7 | 12.3 | 65.4 | 0.16 | 3.04 | 0.85x |
| 64 | 1024 | 30.9 | 6.5 | 105.0 | 19.4 | 85.6 | 0.18 | 3.02 | 0.89x |

k=5 rounds cost 34-149 ms with 3.5-4.6 tokens per round; k=1 rounds cost 21-69 ms with 1.8 tokens per round.
Full table: `results/profiling/stage_timing/stage_cost_model.csv`. Figures: `results/profiling/figs/figA_step_time_vs_batch.png`,
`figB_round_decomposition.png`.

Findings:

1. **Verification is the stage that stops scaling.** From B=1 to B=64 (L=1024) the AR step grows 1.7x (17.9 to 30.9 ms)
   and the draft stage grows 2.0x, but verify-plus-overhead grows 4.3x (20.0 to 85.6 ms). Verifying 4 tokens per
   sequence for 64 sequences is 256 tokens per forward, which is compute-bound on this GPU, whereas AR decode at
   B=64 is still memory-bound.
2. **Tokens per round do not depend on load** (2.9-3.3 for k=3 at every B), confirming the deliverable (1) observation.
   The crossover to a loss happens purely because the round gets more expensive than ~3 AR steps.
3. **Longer contexts shift cost toward verification** (B=16: verify share 0.72 at L=128, 0.71 at L=3072 but 1.5x the
   absolute time) because attention over the KV cache is paid once per draft token in the verify pass.
4. **The drafter's share of a round is small and shrinks with load**: 0.34 at B=1, 0.16-0.18 at B=64. In a
   disaggregated deployment this is the fraction of time a drafter GPU would be busy if paired 1:1 with a verifier GPU.

## 4. Useful output model (4b)

Raw token throughput over-counts rejected drafts. Useful output per GPU-second is
tokens_committed_per_round / t_round, which the cost model gives directly (last two columns above, and `k3_tok_per_s`
in the csv). Two consequences visible in the data:

- Increasing k raises tokens per round (k=5: 3.8-4.6) but raises round time faster at high batch (k=5 at B=64,
  L=1024: 149 ms for 3.81 tokens = 25.6 tok/s per sequence, versus AR 32.4 tok/s per sequence). The best k is
  load-dependent: k=5 wins at B=1 (2.06x), k=3 at B=4-16, nothing at B=64.
- Deliverable (1) on ShareGPT matches the model: at 32 req/s the engine runs at B~60-128, where the model predicts
  SD k=3 ~0.85-0.9x of AR per step; the measured +18% throughput at that rate comes from the fact that SD finishes
  requests faster at lower batch early in each burst, not from steady-state efficiency, and P99 TPOT is 1.8x worse.

## 5. Bottleneck migration under a real arrival trace (4c)

Replay of the Azure LLM inference conversation trace (2023 release), minutes 29-49, against AR and SD k=3 servers,
prompts from ShareGPT cut to the trace's context length, output length from the trace (`ignore_eos`).

Run 1 (2x time compression, contexts up to 3500 tokens) saturated the single GPU: the waiting queue grew to ~4,900
requests and both servers delivered only 400-900 output tok/s, limited by prefill. Completed-request rate at
saturation was 3.9 req/s for AR, which is below the trace's own 3.7-8.4 req/s. This run is kept as the overload
data point (`results/profiling/trace_replay/{ar,draft_k3}`).

Run 2 (0.8x speed, contexts capped at 1024 tokens, the trace median): section 5.1, data in
`results/profiling/trace_replay/windows.csv` and `figs/figC_trace_replay.png`, `figD_gain_and_draft_share.png`.

### 5.1 Run 2 results

7,397 requests over 25 min, offered load 3.0-7.1 req/s (per-30 s window), prompt length p50 946, output p50 109.
Both servers kept up with arrivals (output ~870 tok/s for both, i.e. throughput is arrival-bound), so the comparison
is in latency and queueing. Running batch ranged 12-124 (median 53), which is exactly the region of the cost model
where verification dominates and the drafter's share of a round is 0.18-0.30.

| Window set | arrivals | AR TTFT p50 / p99 (ms) | SD TTFT p50 / p99 (ms) | AR TPOT p50 / p99 (ms) | SD TPOT p50 / p99 (ms) | AR E2E p50 / p99 (s) | SD E2E p50 / p99 (s) |
|---|---|---|---|---|---|---|---|
| low-load third | 3.8 req/s | 226 / 781 | 494 / 3,884 | 42.9 / 81.5 | 39.9 / 126.5 | 6.5 / 26.3 | 7.4 / 29.7 |
| high-load third | 6.1 req/s | 338 / 1,628 | 904 / 9,468 | 61.2 / 181.3 | 80.3 / 162.7 | 7.0 / 61.0 | 10.2 / 59.2 |
| all | 4.9 req/s | 283 / 1,465 | 704 / 9,400 | 53.0 / 169.1 | 60.9 / 156.5 | 7.2 / 51.2 | 9.4 / 56.8 |

Per-window figures: `figs/figC_trace_replay.png` (arrivals, throughput, P99 TTFT, running batch over time) and
`figs/figD_gain_and_draft_share.png` (SD/AR throughput ratio and cost-model drafter share over time).

Findings:

1. **Under a real arrival pattern the colocated SD engine is never better on throughput and is worse on tail
   latency.** SD/AR throughput per window is 0.76-1.33 (median 1.00; both are arrival-bound). P99 TTFT is 1.9x AR
   in the median window and reaches 10 s during the burst at minutes 2-6 (AR: 1.9 s). SD had a non-empty waiting
   queue in 27 of 50 windows, AR in 11. The extra prefill of the draft model and the longer step time delay admission
   of new requests.
2. **The only SD benefit appears in the lightest third of the trace**: TPOT p50 39.9 vs 42.9 ms. In the heaviest
   third SD TPOT p50 is 80 vs 61 ms, consistent with the cost model (round time at B~60 exceeds 3 AR steps).
3. **The operating point moves within minutes.** Running batch swings from 12 to 124 inside a 25-minute window,
   i.e. the system crosses the SD break-even (B~16-64 from section 3) several times. The cost-model drafter share
   over the trace is 0.18-0.30, so a drafter GPU in a static 1:1 split would be idle 70-82% of the time throughout.
4. **Acceptance length stays 3.04-3.26 across all windows**, confirming again that the swings are system-side.

Implication for the controller: with colocation there is no setting of k that wins across this trace; the
decision "draft or not" and "how much drafter capacity" must follow the running batch, which changes on a
minute scale. This is the quantity the fast (routing) and slow (resizing) controllers will act on.

## 6. Reconfiguration cost (4d) - addresses proposal feedback item 2

Three cold starts of each engine (page cache warm since the weights had been read earlier; a true cold-disk start
adds the read of 15 GB at disk speed), plus a warm-standby test. Data: `results/profiling/reconfig_run2/reconfig_cost.csv`.

| Engine | launch to healthy (s) | weight load (s) | CUDA graph capture (s) | first request (s) | teardown (s) | GPU memory (GiB) |
|---|---|---|---|---|---|---|
| 1B AR (drafter alone) | 35.1 +/- 6.4 | 2.9 | 4.0 | 0.13 | 0.9 | 2.3 |
| 8B AR (verifier alone) | 38.7 +/- 1.1 | 4.8 | 9.0 | 0.59 | 0.9 | 15.0 |
| 8B + 1B colocated SD k=3 | 51.1 +/- 17.3 | 5.0 | 9.7 | 0.50 | 0.9 | 17.3 |

Warm standby: an SD engine idle for 120 s then hit with 8 req/s shows TTFT 633 / 540 / 466 / 298 / 169 ms for the
first five requests and ~150-170 ms afterwards (steady P99 446 ms). The switch cost is one 0.5 s spike over 4-5 requests.

Definitions used from here on:

- **reconfiguration_cost (cold)**: time during which a GPU being re-purposed delivers no committed tokens. Measured
  ~40 s for either model, dominated by fixed engine start-up (process, compile, memory profiling, graph capture),
  not by weight size. Add teardown (~1 s) and in-flight request drain (bounded by max output length, up to seconds).
- **reconfiguration_cost (warm standby)**: ~0.5 s of elevated TTFT, at the price of a resident standby engine
  (2.3 GiB for a drafter, 15 GiB for a verifier) that reduces KV capacity on that GPU.

## 7. Minimum interval between pool changes (4e) - addresses proposal feedback item 2

Two bounds, the controller must respect the larger:

1. **Overhead bound.** If the pool-change downtime is to cost at most a fraction f of capacity, the interval must be
   at least reconfiguration_cost / f. With f = 5%: >= 800 s (~13 min) for cold rebuild, >= 10 s for warm standby.
2. **Observability bound.** The decision needs a load estimate that is not noise. In the Azure trace the per-minute
   arrival rate changes by up to 30% minute to minute but the 5-minute mean is stable; the acceptance length is
   stable at any window length. A window of 2-5 min is therefore needed to decide.

Proposed values to validate in deliverable (3): cold-rebuild mode min_interval = 15 min; warm-standby mode
min_interval = 3 min, with hysteresis (only switch when the predicted gain exceeds the switch cost over the next
interval). The slow controller resizes on this cadence; the fast controller only routes between existing workers.

## 8. What this implies for deliverable (3)

- The verifier pool is the bottleneck at every operating point above B~16; the drafter needs only 0.16-0.34 of a
  verifier's time. A static 1:1 drafter:verifier split idles the drafter 66-84% of the time; the right ratio is
  roughly 1:2 at light load and 1:4-1:5 at heavy load, which is exactly the quantity an online controller should set.
- Because cold reconfiguration costs ~40 s regardless of model size, the cheap lever is keeping a small drafter
  resident on verifier GPUs (2.3 GiB) and switching roles warm, rather than rebuilding engines.
- The remaining unknown is the cost of the drafter-verifier link once they are on separate GPUs (token round trip
  per round), which SPECTRE and SpecActor report as acceptable; it will be measured on the prototype.
