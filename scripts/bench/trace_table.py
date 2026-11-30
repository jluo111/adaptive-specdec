#!/usr/bin/env python
"""Latency table for trace-style fleet runs. Usage: trace_table.py "<title>|<stock dir>|<fleet dir>" ..."""
import json, os, sys, numpy as np
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
R = f"{REPO}/results/fleet"
def T(d, c):
    p = f"{R}/{d}/trace_{c}/requests.jsonl"
    if not os.path.exists(p): return None
    rq = [json.loads(l) for l in open(p)]; err = sum("error" in x for x in rq); rq = [x for x in rq if "error" not in x and x.get("ttft") is not None]
    tt = np.array([x["ttft"] for x in rq]) * 1e3; e = np.array([x["latency"] for x in rq]); o = np.array([x["out_tok"] for x in rq]); i = np.array([x["in_tok"] for x in rq])
    m = o > 1; tp = (e[m] - tt[m] / 1e3) / (o[m] - 1) * 1e3
    ev = [json.loads(l) for l in open(f"{R}/{d}/trace_{c}/events.jsonl")]; tk = [x for x in ev if x["event"] == "tick"]
    nch = sum(1 for x in ev if x["event"] == "roles" and x["why"] != "init"); stall = 0
    runv = np.mean([np.mean([g["running"] for g in x["gpus"].values() if g["role"] == "V"]) for x in tk])
    for a, b in zip(tk, tk[1:]):
        g = sum(v["gen"] for v in b["gpus"].values()) - sum(v["gen"] for v in a["gpus"].values()); run = sum(v["running"] for v in b["gpus"].values()); stall += (run > 20 and g / (b["t"] - a["t"]) < 50)
    nd = [sum(v["role"] == "D" for v in x["gpus"].values()) for x in tk]
    return dict(n=len(rq), err=err, em=e.mean(), e50=np.median(e), e99=np.percentile(e, 99), tt50=np.median(tt), tt99=np.percentile(tt, 99), tp50=np.median(tp), tp99=np.percentile(tp, 99),
                ch=nch, runv=runv, stall=stall, nd=[round(nd.count(k) / len(nd), 2) for k in (0, 1, 2)], i50=np.median(i), o50=np.median(o), om=o.mean(), dur=max(x["t_sched"] for x in rq))
for spec in sys.argv[1:]:
    title, ds, df = spec.split("|")
    for load in ("lt", "hv"):
        rows = [("stock vLLM AR", ds, f"{load}_stock_ar"), ("static 3V+1D", df, f"{load}_static_3v1d"), ("static 2V+2D", df, f"{load}_static_2v2d"), ("adaptive v3.1", df, f"{load}_adaptive_v31")]
        r0 = T(ds, f"{load}_stock_ar")
        if not r0: continue
        print(f"\n{title} {'LIGHT' if load=='lt' else 'HEAVY'}: {r0['n']} req, {r0['n']/r0['dur']:.2f} req/s, input p50 {r0['i50']:.0f}, output p50 {r0['o50']:.0f} mean {r0['om']:.0f}")
        print(f"{'config':16}{'E2E mean':>9}{'vs AR':>7}{'p50':>7}{'p99':>7}{'TTFT50':>8}{'TTFT99':>8}{'TPOT50':>8}{'TPOT99':>8}{'run/V':>7}{'moves':>6}{'stall':>6}{'err':>5}  time at n_d=0/1/2")
        for n, d, c in rows:
            r = T(d, c)
            if r: print(f"{n:16}{r['em']:9.2f}{(r['em']/r0['em']-1)*100:+6.0f}%{r['e50']:7.2f}{r['e99']:7.1f}{r['tt50']:8.0f}{r['tt99']:8.0f}{r['tp50']:8.1f}{r['tp99']:8.1f}{r['runv']:7.1f}{r['ch']:6d}{r['stall']:6d}{r['err']:5d}  {r['nd']}")
        p = f"{R}/{df}/trace_{load}_adaptive_v31/events.jsonl"
        if os.path.exists(p):
            ev = [json.loads(l) for l in open(p)]; t0 = ev[0]["t"]
            print("   adaptive moves: " + "; ".join(f"{(x['t']-t0)/60:.1f}m {''.join(x['roles'].values())} ({x['why'].split(' speed')[0].split(' load')[0]})" for x in ev if x["event"] == "roles" and x["why"] != "init"))
