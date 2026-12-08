#!/usr/bin/env python
"""Stage cost model (deliverable 2, 4a): per-step decode time vs batch size B, prompt length L, draft length k.

engine: ar8b | ar1b | spec_k1 | spec_k3 | spec_k5
For every (B, L): prefill-only run (max_tokens=1) and a decode run (max_tokens=T, ignore_eos) so batch stays
constant for all T steps. Per-step time = (decode_wall - prefill_wall) / num_steps, where num_steps = T for AR
and = number of speculative rounds (vllm:spec_decode_num_drafts) for spec engines.
"""
import argparse, json, os, time, random
from transformers import AutoTokenizer
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"

M = MODELS_DIR
TARGET, DRAFT = f"{M}/Llama-3.1-8B-Instruct", f"{M}/Llama-3.2-1B-Instruct"
OUT = f"{REPO}/results/profiling/stage_timing"
GRID_B, GRID_L, T = [1, 4, 16, 64], [128, 1024, 3072], 128

def build_prompts(tok, n, L, seed=0):
    """n distinct prompts of exactly L tokens, cut from ShareGPT text."""
    data = json.load(open(f"{DATA_DIR}/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"))
    rng = random.Random(seed); rng.shuffle(data)
    prompts, buf = [], []
    for conv in data:
        text = " ".join(m["value"] for m in conv.get("conversations", []))
        buf.extend(tok(text, add_special_tokens=False).input_ids)
        while len(buf) >= L and len(prompts) < n:
            prompts.append(buf[:L]); buf = buf[L:]
        if len(prompts) >= n: break
    return [{"prompt_token_ids": p} for p in prompts]

def spec_rounds(llm):
    from vllm.v1.metrics.reader import Counter
    for m in llm.get_metrics():
        if m.name == "vllm:spec_decode_num_drafts" and isinstance(m, Counter): return m.value
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--engine", required=True); ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)   # also when the script is started directly, not through launch_stage_timing.sh
    from vllm import LLM, SamplingParams
    kw = dict(max_model_len=4096, gpu_memory_utilization=0.9, max_num_seqs=128, enable_prefix_caching=False, seed=0, disable_log_stats=False)
    if a.engine == "ar8b": llm = LLM(TARGET, **kw)
    elif a.engine == "ar1b": llm = LLM(DRAFT, **kw)
    else:
        k = int(a.engine.split("_k")[1])
        llm = LLM(TARGET, speculative_config={"method": "draft_model", "model": DRAFT, "num_speculative_tokens": k}, **kw)
    tok = AutoTokenizer.from_pretrained(TARGET)  # same tokenizer family for 1B
    sp_prefill = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    sp_decode = SamplingParams(temperature=0, max_tokens=T, ignore_eos=True)
    # warmup
    llm.generate(build_prompts(tok, 4, 128, seed=99), sp_decode, use_tqdm=False)
    rows = []
    for L in GRID_L:
        for B in GRID_B:
            if B * (L + T) > 150_000: continue  # would not fit KV cache without queuing
            prompts = build_prompts(tok, B, L, seed=L * 7 + B)
            best = None
            for r in range(a.repeats):
                t0 = time.perf_counter(); llm.generate(prompts, sp_prefill, use_tqdm=False); t_pre = time.perf_counter() - t0
                r0 = spec_rounds(llm)
                t0 = time.perf_counter(); outs = llm.generate(prompts, sp_decode, use_tqdm=False); t_dec = time.perf_counter() - t0
                r1 = spec_rounds(llm)
                out_tok = sum(len(o.outputs[0].token_ids) for o in outs)
                steps = (r1 - r0) / B if (r0 is not None and r1 is not None and r1 > r0) else T  # rounds per sequence
                row = dict(engine=a.engine, B=B, L=L, T=T, prefill_s=t_pre, decode_s=t_dec - t_pre, steps_per_seq=steps,
                           step_ms=(t_dec - t_pre) / steps * 1000, out_tokens=out_tok, out_tok_per_s=out_tok / (t_dec - t_pre),
                           tokens_per_step_per_seq=out_tok / B / steps)
                if best is None or row["decode_s"] < best["decode_s"]: best = row
            rows.append(best); print(json.dumps(best), flush=True)
    json.dump(rows, open(f"{OUT}/{a.engine}.json", "w"), indent=1)
    print("=== DONE", a.engine)

if __name__ == "__main__": main()
