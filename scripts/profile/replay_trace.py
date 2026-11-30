#!/usr/bin/env python
"""4c: replay an Azure LLM inference trace window against a vLLM server, sampling server metrics every few seconds.
Prompts are real ShareGPT text cut to the trace's ContextTokens; max_tokens = GeneratedTokens (ignore_eos so load follows the trace).
Outputs: <out>/requests.jsonl (per request) and <out>/metrics.jsonl (server counters every --sample-s seconds)."""
import argparse, asyncio, json, random, re, time, os
import aiohttp, pandas as pd
from transformers import AutoTokenizer
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"

def build_prompt_pool(tok, max_len, n_chunks=4000, seed=0):
    data = json.load(open(f"{DATA_DIR}/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json"))
    rng = random.Random(seed); rng.shuffle(data); pool, buf = [], []
    for conv in data:
        buf.extend(tok(" ".join(m["value"] for m in conv.get("conversations", [])), add_special_tokens=False).input_ids)
        while len(buf) >= max_len and len(pool) < n_chunks: pool.append(buf[:max_len]); buf = buf[max_len:]
        if len(pool) >= n_chunks: break
    return pool

async def one_request(session, url, model, ids, max_tokens, rid, t_sched, out):
    payload = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); ttft = None; ntok = 0
    try:
        async with session.post(url + "/v1/completions", json=payload) as r:
            async for line in r.content:
                if not line.startswith(b"data:"): continue
                if ttft is None: ttft = time.perf_counter() - t0
                body = line[5:].strip()
                if body == b"[DONE]": break
                try: d = json.loads(body)
                except Exception: continue
                if d.get("usage"): ntok = d["usage"].get("completion_tokens", ntok)
        out.write(json.dumps({"rid": rid, "t_sched": t_sched, "t_send": t0, "ttft": ttft, "latency": time.perf_counter() - t0, "in_tok": len(ids), "out_tok": ntok, "max_tokens": max_tokens}) + "\n"); out.flush()
    except Exception as e:
        out.write(json.dumps({"rid": rid, "t_sched": t_sched, "t_send": t0, "error": str(e)[:200]}) + "\n"); out.flush()

async def sampler(session, url, path, every, stop):
    pat = re.compile(r'^(vllm:(?:spec_decode_num_drafts_total|spec_decode_num_draft_tokens_total|spec_decode_num_accepted_tokens_total|num_requests_running|num_requests_waiting|generation_tokens_total|prompt_tokens_total|request_success_total))(\{[^}]*\})? ([\d.e+]+)', re.M)
    with open(path, "w") as f:
        while not stop.is_set():
            t = time.perf_counter()
            try:
                async with session.get(url + "/metrics") as r: txt = await r.text()
                agg = {}
                for m in pat.finditer(txt): agg[m.group(1)] = agg.get(m.group(1), 0) + float(m.group(3))
                f.write(json.dumps({"t": t, **agg}) + "\n"); f.flush()
            except Exception as e: f.write(json.dumps({"t": t, "error": str(e)[:100]}) + "\n")
            await asyncio.sleep(every)

async def main(a):
    if a.format == "burstgpt":
        # BurstGPT conversation log: real arrival times and real request/response lengths. Traffic is sparse, so the
        # k densest non-overlapping windows of n requests are each compressed to `bg_duration` seconds and superposed.
        b = pd.read_csv(a.trace); b = b[b["Log Type"].str.contains(a.bg_log)].sort_values("Timestamp").reset_index(drop=True)
        t = b["Timestamp"].values.astype(float); n = a.bg_n; span = t[n - 1:] - t[:len(t) - n + 1]; order = span.argsort(); picked = []
        for i in order:
            if all(abs(int(i) - j) >= n for j in picked): picked.append(int(i))
            if len(picked) >= a.bg_k: break
        parts = []
        for i in picked:
            w = b.iloc[i:i + n]; tt = w["Timestamp"].values.astype(float)
            parts.append(pd.DataFrame({"t": (tt - tt[0]) / (tt[-1] - tt[0]) * a.bg_duration, "ContextTokens": w["Request tokens"].values, "GeneratedTokens": w["Response tokens"].values}))
            print(f"burstgpt window at row {i}: {n} requests over {(tt[-1]-tt[0])/3600:.1f} h -> {a.bg_duration:.0f} s", flush=True)
        df = pd.concat(parts).sort_values("t").reset_index(drop=True)
    else:
        df = pd.read_csv(a.trace); ts = pd.to_datetime(df["TIMESTAMP"]); df["t"] = (ts - ts.min()).dt.total_seconds()
        df = df[(df.t >= a.start_min * 60) & (df.t < (a.start_min + a.window_min) * 60)].copy(); df["t"] = (df.t - df.t.min()) / a.speedup
    df["in_len"] = df.ContextTokens.clip(8, a.max_in); df["out_len"] = (df.GeneratedTokens * a.out_mult).round().clip(a.min_out, a.max_out)
    tok = AutoTokenizer.from_pretrained(a.tokenizer); pool = build_prompt_pool(tok, a.max_in)
    print(f"replaying {len(df)} requests over {df.t.max():.0f}s (avg {len(df)/df.t.max():.2f} req/s), in p50={int(df.in_len.median())} out p50={int(df.out_len.median())}", flush=True)
    os.makedirs(a.out, exist_ok=True); stop = asyncio.Event()
    conn = aiohttp.TCPConnector(limit=0); timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        samp = asyncio.create_task(sampler(session, a.url, f"{a.out}/metrics.jsonl", a.sample_s, stop))
        tasks = []; t_start = time.perf_counter(); rng = random.Random(1)
        with open(f"{a.out}/requests.jsonl", "w") as out:
            for i, row in enumerate(df.itertuples()):
                delay = t_start + row.t - time.perf_counter()
                if delay > 0: await asyncio.sleep(delay)
                ids = pool[rng.randrange(len(pool))][: int(row.in_len)]
                tasks.append(asyncio.create_task(one_request(session, a.url, a.model, ids, int(row.out_len), i, row.t, out)))
            await asyncio.gather(*tasks)
        stop.set(); await samp
    json.dump({"n": len(df), "window_s": float(df.t.max()), "speedup": a.speedup, "start_min": a.start_min, "t_start": t_start}, open(f"{a.out}/meta.json", "w"))
    print("=== REPLAY DONE", a.out, flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", default="llama8b"); ap.add_argument("--tokenizer", default=f"{MODELS_DIR}/Llama-3.1-8B-Instruct")
    ap.add_argument("--trace", default=f"{DATA_DIR}/azure_llm_trace/AzureLLMInferenceTrace_conv.csv")
    ap.add_argument("--start-min", type=float, default=0); ap.add_argument("--window-min", type=float, default=20); ap.add_argument("--speedup", type=float, default=2.0)
    ap.add_argument("--max-in", type=int, default=3500); ap.add_argument("--max-out", type=int, default=512); ap.add_argument("--out-mult", type=float, default=1.0); ap.add_argument("--format", default="azure", choices=["azure", "burstgpt"])
    ap.add_argument("--bg-log", default="Conversation"); ap.add_argument("--bg-n", type=int, default=3000); ap.add_argument("--bg-k", type=int, default=1); ap.add_argument("--bg-duration", type=float, default=1200.0); ap.add_argument("--min-out", type=int, default=1); ap.add_argument("--sample-s", type=float, default=5); ap.add_argument("--out", required=True)
    asyncio.run(main(ap.parse_args()))
