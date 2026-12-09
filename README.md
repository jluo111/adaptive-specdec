# Online rebalancing of drafter and verifier GPUs for speculative-decoding serving

Code of the AMS 560 course project of Group 19, and of its final report with the same title.

Speculative decoding (SD) lets a small *drafter* model propose tokens that a large *verifier* model checks in one
pass. In a serving system the benefit depends on the load: it is large when the GPUs have spare capacity and
negative when they are busy. This repository contains a serving layer of 750 lines on top of unmodified
[vLLM](https://github.com/vllm-project/vllm). It puts drafters and verifiers on separate GPUs and **changes, while
it serves, how many GPUs draft and how many verify**. It also contains everything used to measure the system.

![Throughput of each configuration relative to stock vLLM autoregressive serving](docs/figs/phased_14b.png)

*Qwen3-14B verifier, Qwen3-0.6B drafter, four GPUs for every configuration. The load goes low, high, low. Bars show
output tokens per second relative to stock vLLM autoregressive (AR) serving. "3V+1D" means three GPUs verify and
one drafts.*

| Situation (four GPUs, equal GPU count for every configuration) | Result of the adaptive controller |
|---|---|
| Load changes: low, high, low | +7.6% (14B verifier) and +3.8% (8B verifier) throughput over stock AR |
| Light load, long outputs | 27% to 31% lower mean latency than stock AR |
| Heavy load, two production traces | 1.5 to 3 times lower latency than a fixed SD split; 10% to 21% behind stock AR |
| Light load, two production traces | within -4% to +6% of stock AR |

This README follows the five items that the course requires:

1. [Repository and frozen version](#1-repository-and-frozen-version)
2. [Architecture and execution path](#2-architecture-and-execution-path)
3. [Environment and dependencies](#3-environment-and-dependencies)
4. [Reproduction procedure](#4-reproduction-procedure)
5. [Verification and ownership](#5-verification-and-ownership)

Two appendices give the [results in brief](#appendix-a-results-in-brief) and the
[workloads](#appendix-b-workloads).

---

## 1. Repository and frozen version

| | |
|---|---|
| Repository | <https://github.com/jluo111/adaptive-specdec> |
| Frozen version | git tag **`final-report`** |
| Engine | vLLM 0.32.0, unmodified, installed from PyPI (pinned in `requirements.txt`) |
| System code | `specdec/`, 750 lines of Python |
| Final controller policy | the JSON in [section 2.8](#28-parameters-and-the-final-policy) |

The final report describes the code at the tag `final-report`. To get exactly that version:

```bash
git clone https://github.com/jluo111/adaptive-specdec.git
cd adaptive-specdec
git checkout final-report
```

**What "frozen" covers.**

- `specdec/` is byte-for-byte the code that ran every reported four-GPU experiment.
- The scripts are the ones that ran the experiments, with one change made for publication: they find the
  repository root by themselves (`scripts/common.sh`) instead of using the absolute paths of our machine.
- `scripts/fleet_up.sh` received two fixes while we tested the published copy. The option `STATS=1`, which no
  reported run used, did not work and now does. The script now stops with an error when an engine dies during
  start-up; before, it waited forever.
- `requirements.txt` now pins five CUDA compiler packages, `requirements.lock.txt` lists the exact versions of our
  environment, and `scripts/setup_env.sh` checks at the end that the CUDA kernels compile (section 3 explains why).
  `scripts/download_models.sh` also accepts repository names.
- `scripts/profile/reconfig_cost.sh` and `scripts/profile/stage_timing.py` now create their output folders. On our
  machine these folders already existed.
- A few scripts were added after the experiments. They only read results or measure one extra number:
  `scripts/bench/final_tables.py`, `scripts/bench/make_report_figs.py`, `scripts/bench/summarize_coloc.py`, and
  `scripts/profile/role_switch_latency.sh` with `summarize_role_switch.py`.

**What is not in the repository.** Models, datasets and raw experiment output (`models/`, `data/`, `results/`;
see `.gitignore`). Models and data are fetched by scripts (section 3). The raw output of our runs is about 1 GB;
every number taken from it is recorded in [docs/results_summary.md](docs/results_summary.md).

**Layout.**

```
specdec/                      the system
  controller.py               router, fast loop, slow loop                      466 lines
  overlap_proposer.py         non-blocking remote drafter, a vLLM plug-in       200 lines
  remote_proposer.py          blocking remote drafter, kept as a reference       84 lines
scripts/
  common.sh                   paths; sourced by every script
  setup_env.sh                create the Python environment
  download_models.sh          fetch models from the Hugging Face Hub
  download_data.sh            fetch datasets and traces
  quickstart.sh               smallest end-to-end run (two GPUs, about six minutes)
  fleet_up.sh, fleet_down.sh  start and stop the engines of a fleet
  fleet_phased.sh             low, high, low test through the router
  fleet_trace.sh              trace replay through the router
  fleet_sweep.sh              fixed-rate comparison through the router
  disagg_up.sh, disagg_down.sh  one verifier with remote drafters (first prototype)
  bench/                      single-engine baselines, tables, figures
  profile/                    stage timing, cost of a role change, trace replayer
  experiments/                the queues that ran the reported experiments (archive)
tests/                        policy simulations and unit tests; no GPU needed
docs/
  results_summary.md          the working record of all experiments, with numbers
  bottleneck_analysis.md      the single-GPU profiling study
  figs/                       figures
requirements.txt              vLLM 0.32.0 and the pinned CUDA compiler packages
requirements.lock.txt         every package of the environment we measured with
```

---

## 2. Architecture and execution path

### 2.1 Processes

A fleet of N GPUs consists of 2N + 1 processes.

| Process | How many | Port | Started as | Our code in it |
|---|---|---|---|---|
| Router and controller | 1 | 8500 | `python -m specdec.controller` | all of it (`specdec/controller.py`) |
| Verifier engine | one per GPU | 8400 + GPU id | `vllm serve <verifier model> --speculative-config '{"method":"custom_class", ...}'` | the plug-in `specdec/overlap_proposer.py`, loaded by vLLM |
| Drafter engine | one per GPU | 8300 + GPU id | `vllm serve <drafter model> --enable-prefix-caching` | none |

vLLM is not patched. The plug-in enters through vLLM's `custom_class` speculative method: vLLM creates an
`OverlapDraftProposer` object inside the verifier engine and calls it at every decoding step.

```mermaid
flowchart LR
    C[clients] -->|OpenAI-compatible API, port 8500| R[Router + controller]
    R -->|requests| V0[GPU 0: verifier]
    R -->|requests| V1[GPU 1: verifier]
    R -->|requests| V2[GPU 2: verifier]
    D3[GPU 3: drafter] -.->|draft tokens| V0
    D3 -.->|draft tokens| V1
    D3 -.->|draft tokens| V2
    R -.->|control files| V0 & V1 & V2
```

### 2.2 Roles

Every GPU keeps **both** engines loaded all the time. Each GPU has a role:

- **V**: its verifier receives requests from the router.
- **D**: its drafter serves draft tokens to all V GPUs. Its verifier gets no new requests.

We write a split as "3V+1D". "4V+0D" is plain autoregressive serving through our fleet. Changing a role restarts
nothing. Starting an engine takes 35 to 51 seconds; a role change is a file write (section 2.7).

### 2.3 Control files

The controller and the plug-ins are different processes. They talk through small files in the fleet directory
(the `--dir` of the controller), one set per GPU.

| File | Written by | Read by | Content |
|---|---|---|---|
| `drafters_gpu<N>` | controller, `Fleet.apply_roles()` | plug-in of GPU N, at most every 0.5 s | JSON list of drafter URLs. An empty list means "no drafting": every step is a plain AR step. Written to a temporary file and renamed, so a reader never sees half a file. |
| `disable_gpu<N>` | controller, `Fleet.set_sd()` | plug-in of GPU N, at every step | The file exists: SD is off on this verifier. |
| `counters_gpu<N>` | plug-in of GPU N, about once per second | controller, `Fleet.scrape()` | Running totals of steps with drafts ready (`hit`), streams restarted (`miss`) and drafts not ready (`pend`). |
| `events.jsonl` | controller | analysis scripts | The log: one `tick` line every 5 s, and `roles`, `sd`, `probe_result` events. |

The plug-in learns the three file names from the environment variables `SPECDEC_DRAFTER_FILE`,
`SPECDEC_DISABLE_FILE` and `SPECDEC_COUNTER_FILE`, which `scripts/fleet_up.sh` sets.

### 2.4 Execution path of one request

1. The client sends `POST /v1/completions` (or `/v1/chat/completions`) to port 8500.
2. `Fleet.proxy()` calls `Fleet.pick()`. Among the GPUs with role V it takes the one with the fewest requests in
   flight (round robin in `static` mode). It forwards the request to that verifier engine and streams the answer
   back as it arrives.
3. The verifier engine batches the request with the others (continuous batching, vLLM's own code). Before each
   decoding step vLLM calls
   `OverlapDraftProposer.propose(sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings)`
   once for the whole batch.
4. `propose()` returns, for every request, either up to k = 3 draft tokens or nothing (section 2.5). It never
   waits for a drafter.
5. `_submit()` hands the drafter calls of this step to a pool of 32 threads, spread over the drafter URLs in turn.
   `_job()` sends one HTTP call per drafter: `POST /v1/completions` with the token ids of all requests assigned to
   that drafter, 8 new tokens each, temperature 0. The answer extends the draft streams.
6. vLLM verifies the drafts in the same forward pass and commits the longest prefix that equals the verifier's own
   choice, plus one more token. This is vLLM's code; the output is the verifier's.
7. The tokens stream back to the client through the router.

### 2.5 The draft stream (`specdec/overlap_proposer.py`)

For every running request the plug-in keeps a **draft stream**: the drafter's own continuation of that request,
produced ahead of the verifier by background calls. At each step, for each request:

| Case | Condition | What `propose()` does |
|---|---|---|
| hit | the committed tokens agree with the stream, and the stream has tokens left | returns the next 3 stream tokens |
| pending | they agree, but the drafter has not answered yet | returns nothing; the verifier does a plain AR step |
| miss | they disagree, or the stream has ended and no call is under way | returns nothing; restarts the stream from the real tokens |

After that, if fewer than 8 tokens are left in a stream and no call is under way, a call for 8 more tokens is
queued. A stream is tied to a row of the batch. The plug-in keeps the last 8 tokens before the stream start as a
fingerprint, so it notices when vLLM gives the row to a new request.

A slow drafter therefore costs drafts, not time. The first version of the plug-in (`remote_proposer.py`) asked the
drafter at every step and waited; it was at best as fast as AR.

### 2.6 Execution path of the controller

`Fleet.loop()` is one asynchronous task in the router process. Every 5 seconds (`--tick`):

1. `scrape()` reads `vllm:num_requests_running`, `vllm:num_requests_waiting` and `vllm:generation_tokens_total`
   from the `/metrics` page of every verifier, and the counters file.
2. `window_stats()` averages the last 60 seconds per verifier. The fleet totals are appended to the history, and
   a `tick` event is logged.
3. **Fast loop** (modes `routing` and `adaptive`). For each V GPU: more than 48 running requests, `set_sd()`
   switches SD off on that verifier; fewer than 32, it switches SD on again.
4. **Slow loop** (mode `adaptive`). `slow_probe3()` decides whether a GPU changes role (section 2.7). The earlier
   policies stay selectable: `slow_probe()` (plain probe and revert) and `decide()` (thresholds).

The slow loop measures two quantities with `fleet_window()`:

- **speed**: generated tokens divided by request-seconds in flight, queued requests included. This is tokens
  per second as one request sees it.
- **load**: the mean number of requests in flight.

### 2.7 The slow loop and a role change

A **probe** is a role change that has not been judged yet. The controller stores the speed and load measured
just before it. Every tick `slow_probe3()` first updates the speed table (`learn()`), then asks three questions
and acts on the first that applies.

**A. Is there a queue?** Requests are waiting on two ticks in a row, at least one GPU drafts, and the last
change is 15 s old. Then one drafter GPU returns to verification at once. The controller remembers for 2 x 180 s
not to give up a verifier at this load.

**B. Is a probe running?**

- It waits for the settle time.
- *Early abort.* A probe that gave up a verifier is undone as soon as three samples show a speed below 0.9 times
  the reference. Without table data for the reference, it is also undone when the load stays above 1.3 times its
  value before the probe for two ticks.
- *Verdict.* After settle time plus one window, the probe is kept if the speed is more than 5% above the
  reference. Otherwise it is undone.
- *Reference.* If the load changed by at most 30% during the probe, the reference is the speed before the
  probe. If it changed more, before and after cannot be compared directly: a faster split lowers the load by
  itself. The reference is then the speed that the table holds for the previous split at the new load.
- The outcome goes to the memory (`remember()`): a move undone after a full window is not tried again for at
  least 15 minutes, longer when the evidence was strong, and twice as long after a repeated failure. An early
  abort rests on less evidence and is remembered for a shorter time, from 2 x 180 s.

**C. Otherwise, is there a move worth trying?** The candidates are "give up one verifier" (V to D) and "take one
back" (D to V). For each, `forecast()` looks up the speed table, which holds the measured speed per split and
per number of requests per verifier.

- The move is skipped if the memory blocks it (`blockers3()`), or if the table predicts a gain below 5%.
- V to D needs 180 s since the last change, no queued request in the window, and a steady load that is not
  rising.
- D to V needs only the settle time when the table supports the move, and 180 s otherwise.

**What a role change does** (`Fleet.move()`, then `Fleet.apply_roles()`):

1. `move()` picks the GPU. For V to D it is the V GPU with the fewest requests in flight.
2. It flips the role in memory. From the next request on, `pick()` routes by the new roles.
3. `apply_roles()` rewrites `drafters_gpu<N>` for every GPU. V GPUs get the URLs of all D GPUs. D GPUs get an
   empty list, so requests still running on a GPU that became D finish as plain AR.
4. Each plug-in checks its list at most every 0.5 s and picks up the change at its next check.
5. A `roles` event with the reason is written to `events.jsonl`.

**How long it takes.** We measured steps 3 and 4 on two GPUs under a steady load of 16 requests, ten switches in
each direction (`bash scripts/profile/role_switch_latency.sh 0,1`):

| Event | Median | Maximum |
|---|---|---|
| drafter removed: last decoding step that still used the drafting path | 0.09 s | 0.46 s |
| drafter added: first decoding step that sees the new list | 0.41 s | 0.55 s |
| drafter added: first decoding step that uses drafts | 0.63 s | 0.70 s |

### 2.8 Parameters and the final policy

The three configurations compared in the report are the three run modes of the same program.

| `--mode` | Routing | Fast loop | Slow loop | Used as |
|---|---|---|---|---|
| `static` | round robin | off | off | static split |
| `routing` | least loaded | on | off | routing-only baseline; with stock engines, the AR baseline |
| `adaptive` | least loaded | on | on | our controller |

Parameters are fields of the class `Policy` in `specdec/controller.py`. `--policy '<json>'` overrides them.

| Field | Default | In the experiments | Meaning |
|---|---|---|---|
| `sd_off`, `sd_on` | 48, 32 | same | fast loop thresholds, running requests per verifier |
| `min_interval` | 180 s | 180 s (60 s in the low, high, low test) | minimum time before a verifier is given up |
| `min_interval_up` | 15 s | same | minimum time before a GPU returns to verification |
| `window` | 60 s | 60 s (30 s in the low, high, low test) | history used for speed and load |
| `settle` | 10 s | 15 to 30 s | time ignored after a role change |
| `margin` | 0.03 | 0.05 | gain a move must show to be kept |
| `load_tol` | 0.30 | same | load change beyond which the table is used as reference |
| `slow` | `probe` | `probe3` | slow-loop policy: `rules`, `probe` or `probe3` |
| `table_override`, `judge_equal_load`, `abort_equal_load` | off | on | the three later rule fixes of `probe3` |

The final policy, used for the trace replays:

```json
{"slow": "probe3", "settle": 20, "margin": 0.05,
 "table_override": true, "judge_equal_load": true, "abort_equal_load": true}
```

The low, high, low test has short phases and adds `"min_interval": 60, "window": 30`, with `"settle": 15` for the
8B pair and `"settle": 30` for the 14B pair.

---

## 3. Environment and dependencies

**Hardware.** We used four NVIDIA RTX 6000 Ada GPUs (48 GB each) of one node. Two GPUs are enough to try the
system. We did not test smaller GPUs.

**Software.** These are the versions that were installed when we measured.

| Component | Version |
|---|---|
| Operating system | Ubuntu 24.04, Linux 6.8 |
| NVIDIA driver, CUDA | 620.85, CUDA 13.0 |
| Python | 3.12 |
| vLLM | 0.32.0 |
| PyTorch | 2.13.0 |
| Transformers | 5.19.0 |
| aiohttp, httpx | 3.14.5, 0.28.1 |
| numpy, pandas, matplotlib | 2.3.5, 3.1.0, 3.11.2 |
| huggingface_hub | 2.3.0 |

`requirements.txt` pins vLLM, and vLLM pins PyTorch and Transformers. Keep vLLM at 0.32.0: the plug-ins use vLLM's
interface for custom draft methods, which changes between releases.

**Pinned CUDA compiler.** vLLM compiles a few CUDA kernels (FlashInfer) the first time an engine starts, with the
compiler that pip installs (`nvidia-cuda-nvcc`). vLLM does not pin that compiler. On 2026-12-08 a fresh install
pulled version 13.5.79, which does not match the headers of FlashInfer 0.7.0.post1: the compilation failed with
"CUDA compiler and CUDA toolkit headers are incompatible" and no engine started. `requirements.txt` therefore pins
the five packages involved to the versions we measured with (13.4.92), and `requirements.lock.txt` is the complete
`pip freeze` of our environment for an exact copy.

**Install.**

```bash
bash scripts/setup_env.sh specdec        # new conda environment with vLLM; refuses a name that already exists
conda activate specdec
# without conda: python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
# exact copy of our environment instead: pip install -r requirements.lock.txt
```

`setup_env.sh` ends by compiling the kernels once (about a minute) and prints `kernel build: ok`. If an engine
later fails to start, its log (`verifier_gpu<N>.log` or `drafter_gpu<N>.log` in the fleet directory) names the
cause; `fleet_up.sh` stops and points to that log.

Clone into a path **without spaces**. All scripts find the repository root by themselves. Three optional
environment variables change where things live:

| Variable | Default | Meaning |
|---|---|---|
| `SPECDEC_MODELS` | `<repo>/models` | directory with one folder per model |
| `SPECDEC_DATA` | `<repo>/data` | directory with datasets and traces |
| `SPECDEC_ENV` | unset | a Python environment prefix; its `bin/` is put first on `PATH` |

**Models** (Hugging Face Hub).

```bash
HF_TOKEN=<your token> bash scripts/download_models.sh core      # about 50 GB
```

| Set | Models | Size |
|---|---|---|
| `core` | `meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-3.2-1B-Instruct`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-0.6B` | about 50 GB |
| `baseline` | `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`, `Qwen/Qwen3-1.7B` | about 4 GB |
| `large` | `Qwen/Qwen3-32B`, `Qwen/Qwen3-32B-AWQ`, `Qwen/Qwen3-32B-FP8` | about 120 GB |

The Llama models are gated. Accept the licence on their Hugging Face pages and pass your own token in `HF_TOKEN`.
The token is read from the environment only and is never written to disk. Without a token the script reports the
gated model as failed and exits with an error.

To fetch only some models, name them:
`bash scripts/download_models.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B`.

**Data.**

```bash
bash scripts/download_data.sh core                              # about 0.7 GB, no account needed
```

| Data | Source | Size | Used for |
|---|---|---|---|
| Spec-Bench | [hemingkx/Spec-Bench](https://github.com/hemingkx/Spec-Bench) | 0.7 MB | prompts of the low, high, low test and of the baseline |
| MT-Bench questions | [lm-sys/FastChat](https://github.com/lm-sys/FastChat) | 50 KB | baseline at 8 concurrent requests |
| ShareGPT | [anon8231489123/ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) | 640 MB | fixed-rate workload; text for the trace replays |
| Azure LLM inference trace (conversation, 2023) | [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) | 0.7 MB | arrival times and request lengths |
| BurstGPT | [HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT) | 50 MB | arrival times and request lengths |
| HumanEval | `openai/openai_humaneval` on the Hub | 0.1 MB | code prompts of the baseline |

**Things to know.**

- Ports 8300 to 8307, 8400 to 8407 and 8500 must be free.
- vLLM needs `ninja` on `PATH` from the same environment (`requirements.txt` installs it).
- The shell scripts use `curl`; `scripts/profile/reconfig_cost.sh` also uses `bc`.
- Engines run offline: the scripts set `HF_HUB_OFFLINE=1` and load models from `SPECDEC_MODELS`.
- Only for the 32B baseline: tensor-parallel engines hung at start-up on our machine until we set
  `NCCL_P2P_DISABLE=1` and passed `--disable-custom-all-reduce`.

---

## 4. Reproduction procedure

### 4.1 Install and download

```bash
git clone https://github.com/jluo111/adaptive-specdec.git && cd adaptive-specdec && git checkout final-report
bash scripts/setup_env.sh specdec && conda activate specdec
HF_TOKEN=<your token> bash scripts/download_models.sh core
bash scripts/download_data.sh core
```

### 4.2 Smoke test (two GPUs, about six minutes)

```bash
bash scripts/quickstart.sh 0,1          # GPU ids; a second argument sets the replay length in minutes
```

It starts a verifier and a drafter on each GPU, starts the controller in adaptive mode with GPU 0 verifying and
GPU 1 drafting, replays four minutes of the Azure trace through the router, prints a summary, and stops
everything. Section 5.2 shows the output of our own run. `bash scripts/quickstart.sh 0,1,2,3` uses the four-GPU
setting of the experiments.

### 4.3 Run a fleet by hand

```bash
# engines: a resident verifier and a resident drafter on every listed GPU
VERIFIER_MEM=0.80 DRAFTER_MEM=0.12 bash scripts/fleet_up.sh 0,1,2,3 results/fleet/demo

# router and controller
python -m specdec.controller --gpus 0,1,2,3 --roles V,V,V,D --mode adaptive \
    --dir results/fleet/demo --port 8500 \
    --policy '{"slow":"probe3","settle":20,"margin":0.05,"table_override":true,"judge_equal_load":true,"abort_equal_load":true}'

# requests go to port 8500 exactly as to a vLLM server
curl http://127.0.0.1:8500/v1/completions -H 'Content-Type: application/json' \
     -d '{"model": "llama8b", "prompt": "The capital of France is", "max_tokens": 32, "temperature": 0}'
curl http://127.0.0.1:8500/state        # roles, requests in flight and SD state per GPU

# stop: kill the controller, then
bash scripts/fleet_down.sh results/fleet/demo
```

Run the controller from the repository root, or set `PYTHONPATH` to it.

| Variable for `fleet_up.sh` | Default | Meaning |
|---|---|---|
| `TARGET_DIR`, `DRAFT_DIR` | Llama-3.1-8B, Llama-3.2-1B | verifier and drafter model folders |
| `VERIFIER_MEM`, `DRAFTER_MEM` | 0.60, 0.12 | share of GPU memory per engine. We used 0.80 + 0.12 for 8B and 0.80 + 0.08 for 14B |
| `STOCK_AR=1` | off | start plain vLLM without the plug-in, with 90% of the memory: the AR baseline |
| `STATS=1` | off | make the plug-in log every decoding step |

The served model name is `llama8b` whatever model is loaded.

### 4.4 Reproduce the tables and figures of the report

| Report item | Run | GPUs, time | Summarize |
|---|---|---|---|
| Table 2: SD against AR on one engine | section 4.5 | 1 GPU (2 for 32B) | `scripts/bench/summarize_baseline.py`, `summarize_coloc.py` |
| Stage times and role-change cost (report sections 2 and 4) | section 4.5 | 1 GPU each | `scripts/profile/summarize_stage_timing.py`, `summarize_reconfig.py` |
| Table 8, Figure 2, Figure 3: low, high, low | section 4.6 | 4 GPUs, 11 min (8B) or 37 min (14B) per configuration | `scripts/bench/final_tables.py`, `make_report_figs.py` |
| Table 9: trace replays | section 4.7 | 4 GPUs, 20 to 24 min per configuration | `scripts/bench/final_tables.py` |
| Table 10 (a), (e) | the runs of the two rows above | | `scripts/bench/final_tables.py` |
| Table 10 (b): drafter link | section 4.5 | 2 GPUs | `scripts/bench/compare_disagg.py` |
| Table 10 (c), (d): memory split, overhead | `scripts/experiments/chain_mem.sh`, `chain_mem80.sh`, `chain_mem85.sh`, `chain_ovh.sh` | 4 GPUs | `scripts/bench/compare_fleet.py <fleet dir>` |
| Latency of a role change (report section 8.3) | `bash scripts/profile/role_switch_latency.sh 0,1` | 2 GPUs, 7 min | printed by the script |

Every run writes below `results/`. `scripts/experiments/` holds the queue scripts that ran the reported four-GPU
experiments, with every window, speed, repetition and policy; see its own README. The three earliest fleets and
the two-GPU runs were started by hand with the commands below.

### 4.5 Single-engine baselines and profiling

```bash
# 8B pair: stock AR and stock colocated SD (ShareGPT rate sweep, Spec-Bench at three concurrency levels)
for cfg in ar draft_k3; do bash scripts/bench/run_serve_bench.sh $cfg 0; done
python scripts/bench/summarize_baseline.py

# 14B pair
bash scripts/bench/run_coloc_generic.sh ar 0 models/Qwen3-14B
bash scripts/bench/run_coloc_generic.sh draft06_k3 0 models/Qwen3-14B models/Qwen3-0.6B 3
python scripts/bench/summarize_coloc.py qwen14

# 32B on two GPUs
export SUITE=qwen32tp2 TP=2 NCCL_P2P_DISABLE=1 VLLM_EXTRA="--disable-custom-all-reduce"
bash scripts/bench/run_coloc_generic.sh ar 0,1 models/Qwen3-32B
bash scripts/bench/run_coloc_generic.sh draft06_k3 0,1 models/Qwen3-32B models/Qwen3-0.6B 3
python scripts/bench/summarize_coloc.py qwen32tp2
unset SUITE TP NCCL_P2P_DISABLE VLLM_EXTRA

# stage times of an SD round, and the cost of starting an engine
bash scripts/profile/launch_stage_timing.sh 0,1,2,3,4      # five engines, one GPU each; wait until they exit
# with fewer GPUs, run the five engines one after another instead:
#   for e in ar8b ar1b spec_k1 spec_k3 spec_k5; do CUDA_VISIBLE_DEVICES=0 python scripts/profile/stage_timing.py --engine $e; done
python scripts/profile/summarize_stage_timing.py
bash scripts/profile/reconfig_cost.sh 0 && python scripts/profile/summarize_reconfig.py

# trace replay on one GPU (the bottleneck study in docs/bottleneck_analysis.md): trace minutes 29-49 at 0.8x
bash scripts/profile/trace_replay.sh ar 0 29 20 0.8 1024 _v2
bash scripts/profile/trace_replay.sh draft_k3 1 29 20 0.8 1024 _v2
python scripts/profile/analyze_trace_replay.py _v2          # needs the stage cost model written by summarize_stage_timing.py

# drafter on another GPU: one verifier on GPU 0, one drafter on GPU 1 (arguments: verifier GPU, drafter GPUs, k, tag)
bash scripts/disagg_up.sh 0 1 3 d1                                   # blocking plug-in
bash scripts/bench/bench_endpoint.sh http://127.0.0.1:8400 results/disagg/d1/bench
bash scripts/disagg_down.sh d1
PROPOSER=specdec.overlap_proposer.OverlapDraftProposer bash scripts/disagg_up.sh 0 1 3 ov1    # non-blocking plug-in
bash scripts/bench/bench_endpoint.sh http://127.0.0.1:8400 results/disagg/ov1/bench
bash scripts/disagg_down.sh ov1
python scripts/bench/compare_disagg.py d1 ov1                        # next to the 8B AR and colocated SD runs above
```

### 4.6 Low, high, low test on four GPUs

Closed loop with Spec-Bench prompts: 32 requests in flight, then 256, then 32.

```bash
# 8B pair. Our fleet: static split, routing-only and adaptive on the same engines
VERIFIER_MEM=0.80 DRAFTER_MEM=0.12 bash scripts/fleet_up.sh 0,1,2,3 results/fleet/f8
PH='{"slow":"probe3","min_interval":60,"window":30,"settle":15,"margin":0.05,"table_override":true,"judge_equal_load":true,"abort_equal_load":true}'
bash scripts/fleet_phased.sh results/fleet/f8 0,1,2,3 \
     "ph_static_3v1d|static|V,V,V,D" "ph_routing_3v1d|routing|V,V,V,D" "ph_adaptive|adaptive|V,V,V,D|$PH"
bash scripts/fleet_down.sh results/fleet/f8

# the stock vLLM AR baseline: four plain engines behind the same router
STOCK_AR=1 bash scripts/fleet_up.sh 0,1,2,3 results/fleet/f8_stock
bash scripts/fleet_phased.sh results/fleet/f8_stock 0,1,2,3 "ph_stock_ar|routing|V,V,V,V"
bash scripts/fleet_down.sh results/fleet/f8_stock

python scripts/bench/compare_fleet.py results/fleet/f8        # table for one fleet directory
```

For the 14B pair, set these before `fleet_up.sh` and `fleet_phased.sh`, and use `"settle":30` in the policy:

```bash
export TARGET_DIR=models/Qwen3-14B DRAFT_DIR=models/Qwen3-0.6B TOK=models/Qwen3-14B \
       VERIFIER_MEM=0.80 DRAFTER_MEM=0.08 NLOW=1600 NHIGH=6000
```

### 4.7 Trace replays on four GPUs

Start a fleet as in 4.6, then give `fleet_trace.sh` one entry per configuration:

```bash
P='{"slow":"probe3","settle":20,"margin":0.05,"table_override":true,"judge_equal_load":true,"abort_equal_load":true}'
START=24 WIN=25 SPD=1.25 bash scripts/fleet_trace.sh results/fleet/f8 0,1,2,3 \
     "lt_static_3v1d|static|V,V,V,D" "lt_adaptive|adaptive|V,V,V,D|$P"
python scripts/bench/analyze_fleet_trace.py results/fleet/f8
```

`START` and `WIN` select a window of the trace in minutes. `SPD` is the replay speed: 2 means twice as fast as
recorded. The settings of every load level:

| Workload | Level | 8B pair | 14B pair |
|---|---|---|---|
| Azure | light | `START=24 WIN=25 SPD=1.25` | `START=24 WIN=12.5 SPD=0.625` |
| Azure | heavy | `START=0 WIN=58.4 SPD=2.5` | `START=0 WIN=30 SPD=1.25` |
| Generation-heavy | light | `START=24 WIN=7.2 SPD=0.36` | `START=24 WIN=3.6 SPD=0.18` |
| Generation-heavy | heavy | `START=0 WIN=17.2 SPD=0.72` | `START=0 WIN=8.6 SPD=0.36` |
| BurstGPT | light | `--bg-k 2` | `--bg-k 1` |
| BurstGPT | heavy | `--bg-k 4` | `--bg-k 2` |

- For the 14B pair keep the `export` line of section 4.6.
- Azure: `MAXIN=1024` (the default of `fleet_trace.sh`).
- Generation-heavy: add `MAXIN=256 OUTMULT=4 MINOUT=64 MAXOUT=1024`.
- BurstGPT: `MAXIN=2500 MAXOUT=1024` and
  `REPLAY_EXTRA="--format burstgpt --trace data/burstgpt/BurstGPT_without_fails_1.csv --bg-n 3000 --bg-k <k> --bg-duration 1200"`.
  `--bg-k` is the number of 3000-request windows that are compressed to 20 minutes and laid over each other.

### 4.8 Recompute the tables and figures

```bash
python scripts/bench/final_tables.py        # the low, high, low table, the trace table, role changes, undone probes
python scripts/bench/make_report_figs.py docs/figs results/fleet/q14v34/bench_ph_adaptive_v34
```

`final_tables.py` reads our directory names. The list at the bottom of the script names every run that enters
the report, as (fleet directory, run name). The archived queues in `scripts/experiments/` write exactly these
names; the table says which queue produced which directory.

| Fleet directories under `results/fleet/` | Content | Queue |
|---|---|---|
| `f6_stock`, `q14_stock` | stock AR: low, high, low and Azure (8B), low, high, low (14B) | `overnight3.sh` |
| `ovh_stock_m90`, `ovh_*` | second 8B stock AR run; overhead ablation | `chain_ovh.sh` |
| `m80`, `m80b`, `m85`, `mem85` | 8B at other memory splits; static split repeated three times | `chain_mem80.sh`, `chain_rep2.sh`, `chain_mem85.sh`, `chain_mem.sh` |
| `f8v34`, `q14v34` | final policy, 8B and 14B | `chain_v34.sh` |
| `q14v32`, `q14v32b` | 14B low, high, low, three runs | `chain_v32.sh`, `chain_v32rep.sh` |
| `q14`, `q14b`, `q14d`, `q14e` | 14B static and routing-only baselines; earlier policy versions | `overnight.sh`, `overnight2.sh`, `overnight4.sh`, `chain_ovh.sh` |
| `q14t`, `q14t_stock` | 14B Azure | `trace14b.sh` |
| `q14L`, `q14L2` and `_stock` | 14B generation-heavy | `trace14b_long.sh`, `chain_rep2.sh` |
| `f8L`, `f8B`, `q14B`, `q14B2` and `_stock` | 8B generation-heavy; BurstGPT for both pairs | `chain_more.sh`, `chain_rep2.sh` |
| `f8`, `f9` | 8B Azure with the earlier policy version | `overnight4.sh`, `chain_ovh.sh` |
| `f2`, `f3` | the earliest 8B fleets: static split on the Azure trace at 60% + 12% memory | by hand, with the commands of 4.7 |

### 4.9 What to expect when repeating a run

- Decoding is greedy. The benchmark client uses seed 42. The replayer shuffles ShareGPT with seed 0 and assigns
  text with seed 1. Every configuration of a scenario therefore receives the same requests at the same times.
- Timing still varies. Scenarios that we ran three times differ by 1% to 2% in most cases; the ranges are in the
  report tables.
- Our machine was shared with other users, on other GPUs of the same node.

---

## 5. Verification and ownership

### 5.1 Tests without a GPU

```bash
for t in tests/*.py; do python "$t"; done
```

Each test ends with a line that says it passed. This is the end of the output of each one at the tag
`final-report`:

```
probe3 simulation tests passed
simulation tests passed
early-abort tests passed
equal-load judgement tests passed
override tests passed
```

| Test | What it checks |
|---|---|
| `sim_probe.py` | a simulated fleet around the plain probe policy (`slow_probe()`): it must find the best split in each phase of a low, high, low load, and must not oscillate, also with 2% measurement noise |
| `sim_probe3.py` | the same for the guarded probe (`slow_probe3()`), plus two trace-like loads: under heavy load it must reach all-verifier, under light load it must settle at 3V+1D |
| `test_override.py` | a clear table prediction overrides a short-lived memory, but never a measured failure |
| `test_equal_load.py` | a probe that makes requests faster is kept although the load falls as a result; replays numbers from a hardware run |
| `test_abort.py` | the early abort does not fire on a faster probe, and a weakly supported abort is retried soon; replays numbers from a hardware run |

### 5.2 Smoke test with GPUs

`bash scripts/quickstart.sh 0,1` (section 4.2). Our run of the published copy printed:

```
[1/4] starting a resident verifier and a resident drafter on each of GPUs 0,1 (about a minute)
gpu 1 ready
gpu 0 ready
fleet ready on 0,1
[2/4] replaying the Azure trace through the router for 4 minutes (roles at start: V,D)
replaying 482 requests over 239s (avg 2.01 req/s), in p50=1024 out p50=95
[3/4] summary
metric                         quickstart
requests ok / errors              482 / 0
output tok/s (whole run)              326
TTFT P50 ms                           144
TTFT P99 ms                           304
TPOT P50 ms                          20.2
TPOT P99 ms                          28.7
E2E mean s                           3.13
E2E P50 s                            2.02
E2E P99 s                           11.00
...
role changes: 2
  probe D->V speed0=61.17 load=5
  revert D->V speed 61.17->46.74 load 5->7
decode steps that found drafts ready: 36% (10819 of 29907)
[4/4] stopping the fleet; raw results are in results/fleet/quickstart
```

The request count is the same on every machine, because the replay is deterministic. Latency and throughput
depend on the GPUs, and the number of role changes varies: we saw one and two in two runs. With one verifier
GPU and light load, the controller tries a second verifier (`probe D->V`), finds it slower and goes back
(`revert`). The first start takes a few minutes while the model files are read from disk.

A run is healthy when no request failed (`requests ok / errors` ends in `/ 0`), the share of decode steps that
found drafts ready is well above zero, and `results/fleet/quickstart/trace_quickstart/events.jsonl` contains `tick` lines every 5 seconds.

### 5.3 Checks on any experiment run

- **No failed requests.** `final_tables.py` prints `err` for trace replays and `failed` for the low, high, low
  test. Both are 0 in every reported trace run. In the 14B low, high, low test, three runs had one failed request
  each, out of 9200.
- **The controller acted.** `events.jsonl` lists every role change with its reason, for example
  `table V->D speed0=26.53 load=32 predicted=29.45` or `abort V->D speed 33.91->27.36 load 32->32`.
- **Drafts were used.** `counters_gpu<N>` holds the totals of `hit`, `miss` and `pend`.
- **The output is the verifier's.** vLLM verifies every draft, so a wrong draft can only cost speed. A few tokens
  can still differ from a plain AR run where two candidates have almost the same score, because of 16-bit
  arithmetic. vLLM's own SD shows the same effect.

### 5.4 From a number in the report to the raw data

Example: "+7.6% over stock AR" for the 14B pair.

1. Report, low, high, low table: adaptive 2059 tokens/s, stock AR 1914 tokens/s, whole run.
2. `python scripts/bench/final_tables.py` prints the block `## 14B phased (80%+8%)`. The line `adaptive v3.2`
   shows the mean of three runs and their range, 2054 to 2063.
3. The script names the runs: `q14v32/bench_ph_adaptive_v32`, `q14v32b/bench_ph_adaptive_v32_r2` and `_r3`,
   and `q14_stock/bench_ph_stock_ar`.
4. Each run directory holds one result file per phase, written by `vllm bench serve`, and `events.jsonl`.
5. The queues `scripts/experiments/chain_v32.sh`, `chain_v32rep.sh` and `overnight3.sh` produced these
   directories.

The working record [docs/results_summary.md](docs/results_summary.md) lists the numbers of every experiment in
the order in which they were run, including the earlier versions of the controller.

### 5.5 What we verified on this published copy

- `specdec/` is identical to the code that ran the experiments (compared file by file).
- The five tests pass (section 5.1).
- Every launcher and summary script named in section 4 was run from this copy on 2026-12-08, with short settings
  (two to four GPUs, a few hundred requests each), and completed without a failed request:
  - `quickstart.sh`; `fleet_up.sh` (our system and `STOCK_AR=1`), `fleet_phased.sh` in the three modes,
    `fleet_sweep.sh`, `fleet_trace.sh` with the Azure, BurstGPT and generation-heavy settings, `fleet_down.sh`;
  - both model pairs (8B and 14B);
  - `disagg_up.sh` with both plug-ins and `bench/bench_endpoint.sh`;
  - `bench/run_coloc_generic.sh`, and `bench/run_serve_bench.sh` in its four configurations at full length;
  - `profile/stage_timing.py` for the five engines, `profile/reconfig_cost.sh`, `profile/trace_replay.sh`,
    `profile/role_switch_latency.sh`;
  - the summary scripts `compare_fleet.py`, `compare_disagg.py`, `analyze_fleet_trace.py`, `summarize_coloc.py`,
    `summarize_baseline.py`, `summarize_stage_timing.py`, `summarize_reconfig.py`, `analyze_trace_replay.py`.
- These runs reproduced the single-engine picture for the 8B pair: SD at 1.81x, 1.19x and 0.67x of AR at 8, 32 and
  64 concurrent requests (report: 1.84x, 1.15x, 0.68x).
- `scripts/bench/final_tables.py` reproduces the two result tables of the report from our raw logs.
- `scripts/download_data.sh core` produces the same files that the experiments used.

- A new user's path was run end to end on 2026-12-08: `setup_env.sh` built a fresh environment from
  `requirements.txt`; `download_models.sh` fetched the `baseline` set and two named models, one of them gated
  (the weight files have the same SHA-256 as the copies we measured with); `quickstart.sh` then passed in the fresh
  environment, once with the freshly downloaded models (Qwen3-1.7B verifier, Qwen3-0.6B drafter; 241 requests, no
  error) and once with the 8B pair (482 requests, no error, the same throughput and latency as in our own
  environment).

Not run from this copy: the full `core` and `large` model downloads (those weights were already on disk),
`download_data.sh all`, `launch_stage_timing.sh` (it needs five GPUs; we ran its five engines one after another),
the 32B baseline, the archived queues in `scripts/experiments/`, and the long four-GPU experiments themselves.

### 5.6 Ownership

**Written for this project.** Everything in `specdec/`, `scripts/`, `tests/` and `docs/`. No file is copied from
another repository.

| Part | Files |
|---|---|
| Remote drafter plug-ins | `specdec/overlap_proposer.py`, `specdec/remote_proposer.py` |
| Router and controller | `specdec/controller.py` |
| Fleet deployment and experiment drivers | `scripts/fleet_*.sh`, `scripts/disagg_*.sh`, `scripts/experiments/` |
| Baselines, profiling, trace replayer | `scripts/bench/`, `scripts/profile/` |
| Tables and figures | `scripts/bench/final_tables.py`, `make_report_figs.py`, `make_summary_figs.py`, `compare_*.py` |
| Policy simulations and tests | `tests/` |

**Used, not ours.**

| Component | Use | Changed by us |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) 0.32.0 (Apache-2.0) | serving engine of every verifier and drafter; `vllm bench serve` as load generator | no |
| Llama 3.1 / 3.2 (Meta), Qwen3 (Alibaba) | verifier and drafter models, downloaded from the Hub | no |
| Spec-Bench, MT-Bench, ShareGPT, HumanEval | prompts and request text | no |
| Azure LLM inference trace, BurstGPT | arrival times and request lengths | windows selected and time rescaled by `scripts/profile/replay_trace.py` |

**Team.** AMS 560, Group 19. The final report states the same division of work.

| Part of the project | Members | Main files |
|---|---|---|
| Profiling of the original system and bottleneck analysis | Jian | `scripts/profile/`, `docs/bottleneck_analysis.md` |
| Design and implementation of the adaptive system | Jian, Hazem | `specdec/` |
| Benchmarks and comparison with the baselines | Rishabh | `scripts/bench/`, `scripts/fleet_*.sh` |
| Benchmarks and analysis of latency and throughput | Alexander | `scripts/bench/`, `docs/results_summary.md` |

---

## Appendix A. Results in brief

All comparisons are against **stock vLLM AR**: four unmodified vLLM servers with 90% of the GPU memory, behind
the same router. Our own fleet with zero drafters would be a weaker baseline, because attaching any custom draft
plug-in makes vLLM 0.32 switch off asynchronous scheduling, which costs about 7%.

**SD against AR on one engine** (stock colocated SD, k = 3; SD throughput divided by AR throughput).

| Verifier (drafter) | 8 concurrent | 32 | 64 |
|---|---|---|---|
| Llama-3.1-8B (Llama-3.2-1B) | 1.84 | 1.15 | 0.68 |
| Qwen3-14B (Qwen3-0.6B) | 1.90 | 1.34 | 0.95 |
| Qwen3-32B on two GPUs (Qwen3-0.6B) | 1.73 | 1.43 | 1.06 |

The cause is the verification step: from 1 to 64 concurrent requests it grows 4.3 times, while a plain AR step
grows 1.7 times ([bottleneck analysis](docs/bottleneck_analysis.md)).

![Where the time of one SD round goes, and SD speed-up against batch size](docs/figs/figB_round_decomposition.png)

**Low, high, low test** (output tokens per second).

| Pair | Configuration | low | high | low | whole run |
|---|---|---|---|---|---|
| 8B | Stock AR (2 runs) | 1601 | 8446 | 1634 | 3235 |
| 8B | Static 3V+1D (3 runs) | 1872 | 6087 | 1867 | 3273 |
| 8B | **Adaptive** (3 runs) | 1732 | 7474 | 1812 | **3358** |
| 14B | Stock AR | 896 | 4887 | 896 | 1914 |
| 14B | Static 3V+1D | 957 | 3741 | 960 | 1858 |
| 14B | Static 2V+2D | 1043 | 2122 | 1043 | 1560 |
| 14B | Routing-only 3V+1D | 956 | 3823 | 961 | 1870 |
| 14B | **Adaptive** (3 runs) | 1032 | 4433 | 1027 | **2059** |

The controller uses drafters in the low phases and returns all GPUs to verification in the high phase:

![Requests in flight and number of drafting GPUs over one 14B run](docs/figs/roles_14b.png)

The whole-run number depends on the phase mix; about 70% of this test is low load. For the 8B pair, routing-only
was run only at two other memory splits and was 0.6% and 2.4% below adaptive there.

**Trace replays** (mean end-to-end latency relative to stock AR; negative is better).

| Workload | Pair | Load | Static 3V+1D | Adaptive |
|---|---|---|---|---|
| Generation-heavy | 8B | light | -29.5% | -27.0% |
| Generation-heavy | 8B | heavier | -24.5% | -17.0% |
| Generation-heavy | 14B | light | -34.7% | -30.8% (three runs: -32% to -29%) |
| Generation-heavy | 14B | heavy | +10.8% | +6.8% |
| Azure | 8B | light | -10.2% | -1.0% (three runs: -6% to +8%) |
| Azure | 8B | heavy | +187% and +242% (two memory splits) | +20.7% |
| Azure | 14B | light | +6.9% | +6.1% † |
| Azure | 14B | heavy | +237% | +10.5% † |
| BurstGPT | 8B | light | -3.7% | -4.1% † |
| BurstGPT | 8B | heavy | +81.9% | +19.6% † |
| BurstGPT | 14B | light | +5.6% | +2.9% |
| BurstGPT | 14B | heavy | +95.9% | +13.0% † |

† run with the controller before its three later rule fixes.

**Negative results**, as labeled in the report:

- Under sustained heavy load, stock AR is the best configuration. The controller returns to all-verifier and
  stays 7% to 21% behind. The heavy settings of the two production traces are stress tests: the Azure trace
  replayed faster than recorded, BurstGPT windows compressed and laid over each other.
- On the two production traces at light load, SD brings little. These requests are dominated by input, and SD
  accelerates only generation. The 30% gain is on a workload that we constructed.
- The controller planned at the midterm, which derived the split from a cost model, was not built. The slow loop
  measures instead.

## Appendix B. Workloads

A workload has three parts: the request text, the arrival times, and the lengths.

| Workload | Request text | Arrival times | Lengths |
|---|---|---|---|
| Low, high, low | Spec-Bench prompts | synthetic: 32, 256, 32 requests in flight | prompt as is; output up to 512 tokens |
| Azure | ShareGPT text | Azure LLM inference trace (conversation, 2023), replayed at a chosen speed | from the trace; input cut at 1024 tokens, output at 512 |
| BurstGPT | ShareGPT text | BurstGPT log; the densest 3000-request windows, each compressed to 20 minutes | from the log; input cut at 2500 tokens, output at 1024 |
| Generation-heavy | ShareGPT text | Azure trace, slowed down | constructed: input cut at 256 tokens, output multiplied by 4 (64 to 1024) |
| ShareGPT rate sweep (single-engine baseline) | first message of ShareGPT conversations | synthetic: Poisson arrivals at a fixed rate | from the conversation |

The public traces contain time stamps and token counts, but no text. The replayer
(`scripts/profile/replay_trace.py`) therefore cuts ShareGPT text to the recorded input length and forces the
recorded output length. The model continues a piece of text; it does not answer a question.

## References

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023.
- Xia et al. *Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative
  Decoding.* ACL Findings 2024 (Spec-Bench).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023 (vLLM).
- Xie et al. *SPECTRE: Hybrid Ordinary-Parallel Speculative Serving for Resource-Efficient LLM Inference.*
  arXiv 2605.08151. It reuses idle small-model services as remote drafters. Our non-blocking draft stream follows
  its idea that the verifier should not wait for the drafter.
- Cheng et al. *Fast LLM Post-training via Decoupled and Fastest-of-N Speculation* (SpecActor). arXiv 2511.16193.
  It places drafters and verifiers on separate GPUs to speed up the rollout phase of post-training.
- Patel et al. *Splitwise.* ISCA 2024 (source of the Azure trace). Wang et al. *BurstGPT.* arXiv 2401.17644.
