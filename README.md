# Adaptive drafter/verifier balancing for speculative-decoding serving

Speculative decoding (SD) speeds up LLM generation, but in a serving system its benefit depends on the load.
This repository contains a small serving layer on top of unmodified [vLLM](https://github.com/vllm-project/vllm)
that puts drafters and verifiers on separate GPUs and **changes, at run time, how many GPUs draft and how many
verify**. It also contains everything used to measure it: baselines, profiling tools, trace replayers, analysis
scripts and the full record of results.

It was built as a course project (AMS 560, Group 19) on four RTX 6000 Ada GPUs.

**New to the project?** Read [docs/project_guide.pdf](docs/project_guide.pdf): a 26-page guide that starts from
zero (what speculative decoding is, why serving changes the picture) and goes through the system, the code, every
experiment and its numbers, the limits, and the questions we expect to be asked.

**In one picture.** Under a load that goes low, high, low, every fixed configuration loses somewhere.
The adaptive controller is the only one that ends above plain autoregressive serving over the whole run.

![Throughput of each configuration relative to stock vLLM autoregressive serving](docs/figs/phased_14b_vs_ar.png)

*Qwen3-14B verifier, Qwen3-0.6B drafter, 4 GPUs for every configuration, Spec-Bench prompts. Bars show output
tokens/s relative to stock vLLM autoregressive (AR) serving. "3V+1D" means three GPUs verify and one drafts.*

## Contents

1. [The problem](#1-the-problem)
2. [What is in this repository](#2-what-is-in-this-repository)
3. [Results](#3-results)
4. [How the controller decides](#4-how-the-controller-decides)
5. [Repository layout](#5-repository-layout)
6. [Installation](#6-installation)
7. [Models and data](#7-models-and-data)
8. [Quick start](#8-quick-start)
9. [Running a fleet yourself](#9-running-a-fleet-yourself)
10. [Reproducing the experiments](#10-reproducing-the-experiments)
11. [Workloads](#11-workloads)
12. [Tests](#12-tests)
13. [Limitations](#13-limitations)
14. [Related work](#14-related-work)

---

## 1. The problem

**Speculative decoding.** A small *drafter* model proposes the next few tokens. The large *verifier* model (the
model you actually want to serve) checks all of them in one forward pass and keeps the correct prefix. The
output is the verifier's own; only the speed changes.

**The gain depends on load.** Checking k drafted tokens costs the verifier extra computation. When the GPU has
spare capacity this is free; when it is busy it competes with other requests. On one GPU we measured:

| Verifier (drafter) | SD/AR throughput at 8 concurrent requests | at 32 | at 64 |
|---|---|---|---|
| Llama-3.1-8B (Llama-3.2-1B) | 1.84x | 1.15x | 0.68x |
| Qwen3-14B (Qwen3-0.6B) | 1.90x | 1.34x | 0.95x |
| Qwen3-32B, two GPUs (Qwen3-0.6B) | 1.73x | 1.43x | 1.06x |

The cause is the verification step. From 1 to 64 concurrent requests the verifier's step grows 4.3x, while a plain
AR step grows 1.7x ([bottleneck analysis](docs/bottleneck_analysis.md)).

![Where the time of one SD round goes, and SD speed-up versus batch size](docs/figs/figB_round_decomposition.png)

**The gap.** Recent systems place drafters and verifiers on separate GPUs (SPECTRE, SpecActor), which removes the
one-drafter-per-GPU coupling. But they choose the number of drafter and verifier GPUs at launch. With a fixed GPU
budget, no fixed split is right for every load: a split with drafters is slow under heavy load, and a split
without drafters wastes the SD gain under light load.

**Objective.** Under a fixed GPU budget, move GPUs between the drafter pool and the verifier pool online, as the
load changes, and compare at equal GPU count against three baselines: plain AR serving, the best static split,
and routing-only adaptation.

## 2. What is in this repository

```mermaid
flowchart LR
    C[clients] -->|OpenAI-compatible API, port 8500| R[Router + controller]
    R -->|requests| V0[GPU 0: verifier]
    R -->|requests| V1[GPU 1: verifier]
    R -->|requests| V2[GPU 2: verifier]
    D3[GPU 3: drafter] -.->|draft tokens| V0
    D3 -.->|draft tokens| V1
    D3 -.->|draft tokens| V2
    R -.->|role files| V0 & V1 & V2 & D3
```

Every GPU hosts **both** a verifier engine and a drafter engine, permanently loaded. Each GPU has a role:

- **V**: its verifier receives requests.
- **D**: its drafter serves draft tokens to all V GPUs; its verifier gets no new requests.

Changing a role does not restart anything. The controller rewrites a small file that the verifiers watch and
changes its routing table; the switch takes effect in under one second (a cold engine restart takes about 40 s).

| Component | File | What it does |
|---|---|---|
| Remote drafter, non-blocking | `specdec/overlap_proposer.py` | A vLLM proposer plug-in. Keeps a "draft stream" per request that runs ahead of the verifier through background calls to a drafter server. The verifier never waits: if drafts are ready it takes them, otherwise it does a normal AR step. |
| Remote drafter, blocking | `specdec/remote_proposer.py` | The simpler variant: ask the drafter every round and wait. Correct but never faster than AR; kept as a reference. |
| Router + controller | `specdec/controller.py` | Routes requests to verifier GPUs, turns SD on or off per verifier (fast loop), and moves GPUs between the two pools (slow loop). |
| Drafter and verifier engines | stock `vllm serve` | Unmodified. Verifiers load the plug-in through vLLM's `custom_class` speculative method. |

The system code is about 750 lines. vLLM itself is not patched.

## 3. Results

All comparisons are against **stock vLLM AR** (four independent, unmodified vLLM servers, no plug-in), which is
the strictest baseline, and all configurations use the same four GPUs. Full tables, run-to-run ranges and the
history of every experiment are in [docs/results_summary.md](docs/results_summary.md).

### 3.1 Changing load (low, high, low)

Closed-loop test with Spec-Bench prompts: 32 concurrent requests, then 256, then 32. Output tokens per second.

| Model pair | Configuration | low | high | low | whole run |
|---|---|---|---|---|---|
| 8B + 1B | Stock AR | 1601 | 8446 | 1634 | 3235 |
| 8B + 1B | Static 3V+1D | 1872 | 6087 | 1867 | 3273 |
| 8B + 1B | **Adaptive** (3 runs) | 1732 | 7474 | 1812 | **3358** (+3.8% vs AR) |
| 14B + 0.6B | Stock AR | 896 | 4887 | 896 | 1914 |
| 14B + 0.6B | Static 3V+1D | 957 | 3741 | 960 | 1858 |
| 14B + 0.6B | Static 2V+2D | 1043 | 2122 | 1043 | 1560 |
| 14B + 0.6B | Routing-only 3V+1D | 956 | 3823 | 961 | 1870 |
| 14B + 0.6B | **Adaptive** (3 runs) | 1032 | 4433 | 1027 | **2059** (+7.6% vs AR) |

The controller uses drafters in the low phases and returns all GPUs to verification in the high phase.
The plot below shows its decisions in one 14B run.

![Number of GPUs used as drafters over time](docs/figs/fleet_roles_14b_v31.png)

The whole-run number depends on the phase mix: about 70% of the wall time in this test is low load. In the high
phase alone the adaptive system is 9-12% below stock AR.

### 3.2 Light load: the gain depends on the request shape

Mean end-to-end latency relative to stock AR (negative is better).

| Workload | Model | Best static split | Adaptive |
|---|---|---|---|
| Generation-heavy (constructed) | 14B | -35% | -29% to -32% (6 runs) |
| Generation-heavy (constructed) | 8B | -29% to -33% | -27% (1 run) |
| Azure conversation trace | 8B | -10% | -5% to -6%, one run in three +8% |
| BurstGPT conversation trace | 8B | -4% | -4% |
| BurstGPT conversation trace | 14B | +6% (AR is best) | +3% to +6% |

SD accelerates generation only. The two production traces are input-heavy (long prompts, short answers), so
the gain there is a few percent in either direction. The generation-heavy workload is one we constructed to
show the favourable case; it is not a production trace.

### 3.3 Heavy load: a fixed SD split fails, the controller avoids it

Mean end-to-end latency relative to stock AR.

| Workload | Model | Static 3V+1D | Adaptive |
|---|---|---|---|
| Azure conversation trace | 8B | 3.4x | +20% |
| Azure conversation trace | 14B | 3.4x | +10% to +13% |
| BurstGPT conversation trace | 8B | +82% | +20% |
| BurstGPT conversation trace | 14B | +97% | +13% |
| Generation-heavy (constructed) | 14B | +11% | +6% to +7% |

Under sustained heavy load stock AR is the best configuration. The controller moves all GPUs back to
verification within about three minutes and stays 6-20% behind stock AR. Most of that gap is a fixed cost:
attaching any custom proposer makes vLLM 0.32 disable asynchronous scheduling, which costs about 7% even when
no drafts are used.

### 3.4 What these results say

- No single configuration is best everywhere. AR wins under heavy load, a static SD split wins under light load
  with long outputs, and the adaptive controller is never the worst and never far from the best.
- The benefit of SD in serving is set by three things: the load, the size of the verifier, and how much of a
  request is generation.
- The controller is not finished. It decides by probing (try a split, measure, keep or revert), and the load
  moves while it measures. After seven revisions one scenario still shows a wrong decision in one run out of
  three. See [section 13](#13-limitations).

## 4. How the controller decides

The controller scrapes each verifier's `/metrics` every 5 seconds (running requests, queued requests, generated
tokens) and runs two loops.

**Fast loop: SD on or off per verifier.** If a verifier has more than 48 running requests, its SD is switched
off; below 32 it is switched on again. This handles short congestion without changing any role.

**Slow loop: which GPUs draft.** Every tick it asks three questions in order and acts on the first "yes":

1. **Is there a queue?** (requests waiting on two consecutive ticks, and at least one drafter GPU) Return one
   drafter GPU to verification immediately. No measurement.
2. **Is a probe running?** A probe is a role change whose effect has not been judged yet. Wait a settle time,
   then compare the *speed* (tokens per second per in-flight request) after the change with the speed before.
   Keep the change if it is more than 5% faster, otherwise revert it. A probe that gives up a verifier is
   aborted early if it is clearly slower. When the load changed by more than 30% during the probe, the comparison
   is made against the learned speed of the previous split at the new load.
3. **Otherwise, pick the next move.** Candidates are "give up one verifier GPU for drafting" and "take one
   back". The controller looks up an online table of measured speed per (split, requests per verifier). If the
   table predicts less than 5% gain, it does nothing; if the table has no data, it probes, but only when safe.
   Giving up a verifier requires 180 s since the last change, no queue in the window, and a steady load.
   Taking one back is allowed after 15 s.

Results of probes are remembered (which move failed at which load, for how long), so the same mistake is not
repeated every few minutes.

Main parameters (class `Policy` in `specdec/controller.py`; override with `--policy '<json>'`):

| Parameter | Default | Meaning |
|---|---|---|
| `sd_off` / `sd_on` | 48 / 32 | fast loop thresholds, running requests per verifier |
| `min_interval` | 180 s | minimum time before a verifier GPU may be given up |
| `min_interval_up` | 15 s | minimum time before a GPU may be returned to verification |
| `window` | 60 s | history used to compute speed and load |
| `settle` | 10 s | time ignored after a role change (we used 15-30 s) |
| `margin` | 0.03 | a change must be this much faster to be kept (we used 0.05) |
| `load_tol` | 0.30 | load change beyond which before/after speeds are not compared directly |
| `slow` | `probe` | slow-loop policy: `rules` (thresholds, v1), `probe` (v2), `probe3` (guarded probe with the speed table) |
| `table_override`, `judge_equal_load`, `abort_equal_load` | off | the three fixes of v3.2 to v3.4; switch all three on for the final policy |

The policy used for the reported adaptive results:

```json
{"slow": "probe3", "settle": 20, "margin": 0.05,
 "table_override": true, "judge_equal_load": true, "abort_equal_load": true}
```

## 5. Repository layout

```
specdec/                    the system
  controller.py             router, fast loop, slow loop (all policy versions)
  overlap_proposer.py       non-blocking remote drafter plug-in for vLLM
  remote_proposer.py        blocking remote drafter plug-in (reference)
scripts/
  common.sh                 paths; sourced by every script
  setup_env.sh              create the Python environment
  download_models.sh        fetch models from the Hugging Face Hub
  download_data.sh          fetch datasets and traces
  quickstart.sh             smallest end-to-end run
  fleet_up.sh / fleet_down.sh      start / stop the engines of a fleet
  fleet_phased.sh           low -> high -> low test through the router
  fleet_trace.sh            trace replay through the router
  fleet_sweep.sh            fixed-rate comparison through the router
  disagg_up.sh / disagg_down.sh    one verifier with N remote drafters (first prototype)
  bench/                    single-GPU baselines, comparison tables, figures
  profile/                  stage cost model, reconfiguration cost, trace replayer
  experiments/              the exact queues that produced the reported numbers (archive)
tests/                      policy simulations and unit tests, no GPU needed
docs/
  project_guide.pdf         the whole project explained from the beginning (start here)
  guide/                    LaTeX source of the guide
  results_summary.md        every experiment, with numbers and caveats
  bottleneck_analysis.md    the single-GPU profiling study
  figs/                     figures
```

Not in the repository: models, datasets and raw experiment output (`models/`, `data/`, `results/`). The first
two are downloaded by scripts; the raw output of our runs is about 1 GB and is not published.

## 6. Installation

Hardware we used: 4 x NVIDIA RTX 6000 Ada (48 GB each), one node. Two GPUs are enough to try the system.

Software: Linux, Python 3.12, **vLLM 0.32.0** (PyTorch 2.13). The plug-ins use vLLM's custom proposer interface,
which changes between releases, so keep this version.

```bash
git clone <this repository> adaptive-specdec && cd adaptive-specdec
bash scripts/setup_env.sh specdec        # conda env with vLLM; or: pip install -r requirements.txt
conda activate specdec
```

Clone into a path **without spaces**.

All scripts find the repository root by themselves. Three optional environment variables change where things live:

| Variable | Default | Meaning |
|---|---|---|
| `SPECDEC_MODELS` | `<repo>/models` | directory with one folder per model |
| `SPECDEC_DATA` | `<repo>/data` | directory with datasets and traces |
| `SPECDEC_ENV` | unset | a Python environment prefix; its `bin/` is put first on `PATH` |

## 7. Models and data

```bash
HF_TOKEN=<your token> bash scripts/download_models.sh core   # about 50 GB
bash scripts/download_data.sh core                           # about 0.7 GB
```

The Llama models are gated: accept the licence on their Hugging Face pages and pass your own token in `HF_TOKEN`.
The token is read from the environment only.

| Download set | Models | Size |
|---|---|---|
| `core` | Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct, Qwen3-14B, Qwen3-0.6B | about 50 GB |
| `baseline` | EAGLE-3 head for the 8B model, Qwen3-1.7B | about 4 GB |
| `large` | Qwen3-32B, Qwen3-32B-AWQ, Qwen3-32B-FP8 | about 120 GB |

| Data | Source | Size | Used for |
|---|---|---|---|
| Spec-Bench | [hemingkx/Spec-Bench](https://github.com/hemingkx/Spec-Bench) | 0.7 MB | prompts of the low/high/low test and the baseline |
| MT-Bench questions | [lm-sys/FastChat](https://github.com/lm-sys/FastChat) | 50 KB | per-category baseline |
| ShareGPT | [anon8231489123/ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) | 640 MB | fixed-rate workload; text pool for trace replays |
| Azure LLM inference trace (conversation, 2023) | [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) | 0.7 MB | real arrival times and request lengths |
| BurstGPT | [HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT) | 50 MB | real arrival times and request lengths |
| HumanEval | `openai/openai_humaneval` on the Hub | 0.1 MB | code baseline |

## 8. Quick start

With two free GPUs, the core models and the core data:

```bash
bash scripts/quickstart.sh 0,1        # GPU ids; add a second argument for the replay length in minutes
```

This starts a verifier and a drafter on each GPU (one GPU verifies, the other drafts), starts the controller in
adaptive mode, replays four minutes of the Azure trace through it, prints latency and throughput, the role
changes the controller made, and the share of decode steps that found drafts ready, then stops everything.

Use `bash scripts/quickstart.sh 0,1,2,3` for the four-GPU setting of our experiments (three verifier GPUs, one
drafter GPU at start).

## 9. Running a fleet yourself

**Start the engines** (a resident verifier and a resident drafter on every listed GPU):

```bash
VERIFIER_MEM=0.80 DRAFTER_MEM=0.12 bash scripts/fleet_up.sh 0,1,2,3 results/fleet/demo
```

| Variable for `fleet_up.sh` | Default | Meaning |
|---|---|---|
| `TARGET_DIR`, `DRAFT_DIR` | Llama-3.1-8B, Llama-3.2-1B | verifier and drafter model folders |
| `VERIFIER_MEM`, `DRAFTER_MEM` | 0.60, 0.12 | share of GPU memory per engine. We recommend 0.80 + 0.12 for 8B and 0.80 + 0.08 for 14B |
| `STOCK_AR=1` | off | start plain vLLM without the plug-in (the AR control) |
| `STATS=1` | off | write per-step proposer statistics |

Ports: verifiers listen on `8400 + gpu id`, drafters on `8300 + gpu id`. The served model name is `llama8b`
whatever model is loaded.

**Start the router and controller:**

```bash
PYTHONPATH=. python -m specdec.controller --gpus 0,1,2,3 --roles V,V,V,D --mode adaptive \
    --dir results/fleet/demo --port 8500 \
    --policy '{"slow":"probe3","settle":20,"margin":0.05,"table_override":true,"judge_equal_load":true,"abort_equal_load":true}'
```

| `--mode` | Routing | Fast loop | Slow loop | Baseline it implements |
|---|---|---|---|---|
| `static` | round robin | off | off | static split (`--roles V,V,V,V` is AR with the plug-in attached) |
| `routing` | least loaded | on | off | routing-only |
| `adaptive` | least loaded | on | on | our controller |

**Send requests** to port 8500 exactly as to a vLLM server:

```bash
curl http://127.0.0.1:8500/v1/completions -H 'Content-Type: application/json' \
     -d '{"model": "llama8b", "prompt": "The capital of France is", "max_tokens": 32, "temperature": 0}'
curl http://127.0.0.1:8500/state        # roles, in-flight requests and SD state per GPU
```

Every decision is logged to `<dir>/events.jsonl` (one `tick` line every 5 s, plus `roles`, `sd` and
`probe_result` events).

**Stop:** kill the controller, then `bash scripts/fleet_down.sh results/fleet/demo`.

## 10. Reproducing the experiments

Each family below gives one worked command. The exact parameters of every reported run (windows, speeds,
repetitions, policy JSON) are in `scripts/experiments/`, and the numbers in `docs/results_summary.md`.

In the commands, `P` is the policy JSON from section 4.

**Single-GPU baseline** (stock colocated SD in vLLM; ShareGPT rate sweep, Spec-Bench, HumanEval):

```bash
for cfg in ar draft_k3 draft_k5 eagle3_k3; do bash scripts/bench/run_serve_bench.sh $cfg 0; done
python scripts/bench/summarize_baseline.py
# any other pair, for example 14B with the 0.6B drafter:
bash scripts/bench/run_coloc_generic.sh qwen14_draft06 0 models/Qwen3-14B models/Qwen3-0.6B 3
```

**Profiling** (stage cost model, reconfiguration cost, trace replay on one GPU):

```bash
bash scripts/profile/launch_stage_timing.sh 0,1,2,3,4      # five engines, one GPU each; wait until they exit
python scripts/profile/summarize_stage_timing.py
bash scripts/profile/reconfig_cost.sh 0 && python scripts/profile/summarize_reconfig.py
bash scripts/profile/trace_replay.sh ar 0 29 20 0.8 1024 _v2      # trace minutes 29-49 at 0.8x, inputs capped at 1024
bash scripts/profile/trace_replay.sh draft_k3 1 29 20 0.8 1024 _v2
python scripts/profile/analyze_trace_replay.py _v2
```

**Drafter on another GPU** (one verifier on GPU 0, drafters on GPUs 1 and 2):

```bash
bash scripts/disagg_up.sh 0 1,2 3 d1
bash scripts/bench/bench_endpoint.sh http://127.0.0.1:8400 results/disagg/d1/bench
bash scripts/disagg_down.sh d1
```

**Changing load on four GPUs** (section 3.1):

```bash
# our fleet: static split, routing-only and adaptive on the same engines
VERIFIER_MEM=0.80 DRAFTER_MEM=0.12 bash scripts/fleet_up.sh 0,1,2,3 results/fleet/f8
PH='{"slow":"probe3","min_interval":60,"window":30,"settle":15,"margin":0.05,"table_override":true,"judge_equal_load":true,"abort_equal_load":true}'
bash scripts/fleet_phased.sh results/fleet/f8 0,1,2,3 \
     "static_3v1d|static|V,V,V,D" "routing_3v1d|routing|V,V,V,D" "adaptive|adaptive|V,V,V,D|$PH"
bash scripts/fleet_down.sh results/fleet/f8

# the stock vLLM AR control
STOCK_AR=1 bash scripts/fleet_up.sh 0,1,2,3 results/fleet/f8_stock
bash scripts/fleet_phased.sh results/fleet/f8_stock 0,1,2,3 "stock_ar|routing|V,V,V,V"
bash scripts/fleet_down.sh results/fleet/f8_stock

python scripts/bench/compare_fleet.py results/fleet/f8
```

The phases are short (3-4 minutes for 8B), so this test uses a 60 s minimum interval and a 30 s window.
For the 14B pair set `TARGET_DIR=models/Qwen3-14B DRAFT_DIR=models/Qwen3-0.6B TOK=models/Qwen3-14B
VERIFIER_MEM=0.80 DRAFTER_MEM=0.08` before `fleet_up.sh`, use `NLOW=1600 NHIGH=6000` and `"settle":30`.

**Trace replays on four GPUs** (sections 3.2 and 3.3). Start the fleet as above, then:

| Workload | Level | Settings for `fleet_trace.sh` (8B) |
|---|---|---|
| Azure | light | `START=24 WIN=25 SPD=1.25` |
| Azure | heavy | `START=0 WIN=58.4 SPD=2.5` |
| Generation-heavy | light | `MAXIN=256 OUTMULT=4 MINOUT=64 MAXOUT=1024 START=24 WIN=7.2 SPD=0.36` |
| Generation-heavy | heavier | `MAXIN=256 OUTMULT=4 MINOUT=64 MAXOUT=1024 START=0 WIN=17.2 SPD=0.72` |
| BurstGPT | light | `MAXIN=2500 MAXOUT=1024 REPLAY_EXTRA="--format burstgpt --trace data/burstgpt/BurstGPT_without_fails_1.csv --bg-n 3000 --bg-k 2 --bg-duration 1200"` |
| BurstGPT | heavy | the same with `--bg-k 4` |

```bash
START=24 WIN=25 SPD=1.25 bash scripts/fleet_trace.sh results/fleet/f8 0,1,2,3 \
     "lt_static_3v1d|static|V,V,V,D" "lt_adaptive|adaptive|V,V,V,D|$P"
python scripts/bench/analyze_fleet_trace.py results/fleet/f8
```

`START` and `WIN` select a window of the trace in minutes; `SPD` is the replay speed (2 means twice as fast).
The 14B runs use half the arrival rate of the 8B runs; see `scripts/experiments/trace14b.sh`,
`trace14b_long.sh` and `chain_more.sh`.

## 11. Workloads

A workload has three parts: the request text, the arrival times, and the lengths. They often come from
different sources.

| Workload | Request text | Arrival times | Lengths |
|---|---|---|---|
| Low/high/low test | Spec-Bench prompts | synthetic: 32, 256, 32 concurrent requests | prompt as is; output up to 512 tokens |
| ShareGPT rate sweep | first message of ShareGPT conversations | synthetic: Poisson arrivals at a fixed rate | from the same conversation |
| Azure trace | slices of ShareGPT text | real (Azure, 2023) | real, input capped at 1024 tokens |
| BurstGPT trace | slices of ShareGPT text | real, the densest windows compressed to 20 minutes | real |
| Generation-heavy | slices of ShareGPT text | real (Azure), slowed down | constructed: input capped at 256, output multiplied by 4 |

The public traces contain no request text, only time stamps and token counts. The replayer
(`scripts/profile/replay_trace.py`) therefore cuts ShareGPT text to the recorded input length and forces the
recorded output length (`ignore_eos`). The model continues a piece of text; it does not answer a question.

## 12. Tests

No GPU is needed:

```bash
for t in tests/*.py; do python "$t"; done
```

| Test | What it checks |
|---|---|
| `sim_probe.py`, `sim_probe3.py` | closed-loop simulations of the slow loop on four scenarios: it must find the best split in each phase, return to all-verifier under heavy load, and not oscillate |
| `test_override.py` | a clear table prediction may override a short-lived memory (v3.2) |
| `test_equal_load.py` | a probe that makes requests faster is kept although the load falls as a result (v3.3); replays numbers from a failed hardware run |
| `test_abort.py` | the early abort does not fire on a faster probe, and a weakly supported abort is retried soon (v3.4) |

## 13. Limitations

- **Heavy load.** Stock AR is the best configuration under sustained heavy load. The controller returns to
  all-verifier but stays 6-20% behind, mainly because attaching the plug-in disables asynchronous scheduling in
  vLLM 0.32.
- **Real traces.** On the two production traces the gain is small (-6% to +6%). The large gains are on a
  workload we constructed.
- **The probing policy is fragile when the load moves during a probe.** The policy went through seven revisions,
  each made after a failure seen on hardware. With the final one, the 8B Azure light scenario still goes wrong
  in one run out of three: the speed table learned during the start-up ramp makes the controller abort a good
  move, and it does not retry for about 15 minutes.
- **Scale.** Four GPUs and four verifiers, so only a handful of splits exist. The 32B verifier needs two GPUs
  each and was measured only as a single-node baseline.
- **Synthetic parts of the workloads.** See section 11: trace text is borrowed, about half of the Azure inputs
  are truncated to 1024 tokens, and BurstGPT time is compressed 35x.
- **Not compared by measurement with SPECTRE or SpecActor.** Their code lives in unmerged forks of another
  serving engine; the comparison is by design, not by benchmark.
- **Repetitions.** The key scenarios were run three times (spread 1-2%); several others once.
- **Memory.** Keeping both engines loaded on every GPU reduces the KV cache. The verifier/drafter memory split
  matters: 60% + 12% costs 13% throughput at high load, 85% + 8% starves the drafter on long prompts.

## 14. Related work

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, 2023; Chen et al., *Accelerating
  Large Language Model Decoding with Speculative Sampling*, 2023.
- Li et al., *EAGLE-3*, 2025 (draft heads; used as a single-GPU reference).
- Xia et al., *Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative
  Decoding* (Spec-Bench), 2024.
- SPECTRE (arXiv 2605.08151) and SpecActor (arXiv 2511.16193): disaggregated SD serving with a split fixed at
  launch. The non-blocking draft stream in `overlap_proposer.py` follows the same idea as SPECTRE's overlapped
  mode.
- Azure LLM inference traces (Azure Public Dataset) and BurstGPT (Wang et al., 2024) for arrival patterns.
