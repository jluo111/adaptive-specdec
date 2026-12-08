#!/usr/bin/env python
"""Numbers for the final report, recomputed from the raw run logs under results/fleet.
Prints, per scenario and configuration: mean and P99 end-to-end latency, P99 time to first token, median and P99 time per
output token, request errors, role changes, and the time spent in probes that were later undone."""
import json, os, sys, glob
import numpy as np
R = (os.environ.get("SPECDEC_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + "/results/fleet"
PH = ["phase1_low_c32", "phase2_high_c256", "phase3_low_c32"]

def events(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

def control(ev):
    """role changes, seconds spent in probes that ended in revert/abort/overload, share of time by number of drafter GPUs"""
    if not ev: return dict(moves=0, undone_s=0.0, nd={})
    moves = [e for e in ev if e["event"] == "roles" and e.get("why") != "init"]
    undone = 0.0; start = None
    for e in ev:
        if e["event"] == "roles" and e.get("why", "").split(" ")[0] in ("probe", "table"): start = e["t"]
        elif e["event"] == "probe_result" and start is not None:
            if e["outcome"] in ("revert", "abort", "overload"): undone += e["t"] - start
            start = None
    tk = [e for e in ev if e["event"] == "tick"]; nd = [sum(g["role"] == "D" for g in e["gpus"].values()) for e in tk]
    return dict(moves=len(moves), undone_s=undone, nd={k: nd.count(k) / max(len(nd), 1) for k in sorted(set(nd))})

def trace(d, c):
    p = f"{R}/{d}/trace_{c}/requests.jsonl"
    if not os.path.exists(p): return None
    rq = [json.loads(l) for l in open(p)]; err = sum("error" in x for x in rq); ok = [x for x in rq if "error" not in x and x.get("ttft") is not None]
    e2e = np.array([x["latency"] for x in ok]); ttft = np.array([x["ttft"] for x in ok]); out = np.array([x["out_tok"] for x in ok]); m = out > 1
    tpot = (e2e[m] - ttft[m]) / (out[m] - 1) * 1e3
    return dict(n=len(rq), err=err, mean=e2e.mean(), p99=np.percentile(e2e, 99), ttft99=np.percentile(ttft, 99), ttft50=np.median(ttft),
                tpot50=np.median(tpot), tpot99=np.percentile(tpot, 99), **control(events(f"{R}/{d}/trace_{c}/events.jsonl")))

def phased(d, c):
    if not os.path.exists(f"{R}/{d}/bench_{c}/{PH[2]}.json"): return None
    J = [json.load(open(f"{R}/{d}/bench_{c}/{p}.json")) for p in PH]
    return dict(tput=[j["output_throughput"] for j in J], whole=sum(j["total_output_tokens"] for j in J) / sum(j["duration"] for j in J),
                ttft99=[j["p99_ttft_ms"] for j in J], tpot99=[j["p99_tpot_ms"] for j in J], tpot50=[j["median_tpot_ms"] for j in J],
                failed=sum(j.get("failed", 0) for j in J), dur=sum(j["duration"] for j in J), **control(events(f"{R}/{d}/bench_{c}/events.jsonl")))

def show_trace(title, stock, rows):
    s = [trace(*x) for x in stock]; s = [x for x in s if x]; s0 = np.mean([x["mean"] for x in s])
    print(f"\n## {title}   stock AR: mean {s0:.2f}s p99 {np.mean([x['p99'] for x in s]):.1f}s  ttft99 {np.mean([x['ttft99'] for x in s]):.2f}s  tpot50 {np.mean([x['tpot50'] for x in s]):.1f}ms tpot99 {np.mean([x['tpot99'] for x in s]):.0f}ms  (runs {len(s)}, n={s[0]['n']}, err {sum(x['err'] for x in s)})")
    for name, runs in rows:
        r = [trace(*x) for x in runs]; r = [x for x in r if x]
        if not r: print(f"   {name:34s} MISSING"); continue
        ms = [x["mean"] for x in r]; rel = [(m / s0 - 1) * 100 for m in ms]
        print(f"   {name:34s} mean {np.mean(ms):6.2f}s ({np.mean(rel):+5.1f}%; runs {['%+.0f%%' % v for v in rel]}) p99 {np.mean([x['p99'] for x in r]):6.1f}s ttft99 {np.mean([x['ttft99'] for x in r]):6.2f}s tpot50 {np.mean([x['tpot50'] for x in r]):5.1f}ms tpot99 {np.mean([x['tpot99'] for x in r]):5.0f}ms | err {sum(x['err'] for x in r)} moves {[x['moves'] for x in r]} undone_s {[round(x['undone_s']) for x in r]}")

def show_phased(title, stock, rows):
    s = [phased(*x) for x in stock]; s = [x for x in s if x]; w0 = np.mean([x["whole"] for x in s]); t0 = np.mean([x["tput"] for x in s], axis=0)
    print(f"\n## {title}   stock AR: {t0.round().tolist()} whole {w0:.0f}  p99 ttft ms {np.mean([x['ttft99'] for x in s], axis=0).round().tolist()} p99 tpot ms {np.mean([x['tpot99'] for x in s], axis=0).round(1).tolist()} (runs {len(s)})")
    for name, runs in rows:
        r = [phased(*x) for x in runs]; r = [x for x in r if x]
        if not r: print(f"   {name:30s} MISSING"); continue
        ws = [x["whole"] for x in r]; t = np.mean([x["tput"] for x in r], axis=0)
        print(f"   {name:30s} {t.round().tolist()} whole {np.mean(ws):.0f} ({(np.mean(ws) / w0 - 1) * 100:+.1f}%; range {min(ws):.0f}-{max(ws):.0f}; n={len(r)}) p99 ttft ms {np.mean([x['ttft99'] for x in r], axis=0).round().tolist()} p99 tpot ms {np.mean([x['tpot99'] for x in r], axis=0).round(1).tolist()} | failed {sum(x['failed'] for x in r)} moves {[x['moves'] for x in r]} undone_s {[round(x['undone_s']) for x in r]} dur {[round(x['dur']) for x in r]}")

if __name__ == "__main__":
    show_phased("8B phased (80%+12%)", [("f6_stock", "ph_stock_ar"), ("ovh_stock_m90", "ph_ar")],   # two stock AR runs
        [("static 3V+1D", [("m80", "ph_static_3v1d"), ("m80b", "ph_static_3v1d_r2"), ("m80b", "ph_static_3v1d_r3")]),
         ("AR with plug-in (4V)", [("m80", "ph_ar")]),
         ("adaptive v3.4", [("f8v34", f"ph_adaptive_v34_r{i}") for i in (1, 2, 3)]),
         ("adaptive v3.1", [("m80", "ph_adaptive_v31"), ("m80b", "ph_adaptive_v31_r2"), ("m80b", "ph_adaptive_v31_r3")])])
    show_phased("14B phased (80%+8%)", [("q14_stock", "ph_stock_ar")],
        [("static 3V+1D", [("q14", "ph_static_3v1d")]), ("static 2V+2D", [("q14", "ph_static_2v2d")]), ("routing-only 3V+1D", [("q14", "ph_routing_3v1d")]),
         ("AR with plug-in (4V, least loaded)", [("q14b", "ph_ar_ll")]),
         ("adaptive v3.4", [("q14v34", "ph_adaptive_v34")]), ("adaptive v3.2", [("q14v32", "ph_adaptive_v32"), ("q14v32b", "ph_adaptive_v32_r2"), ("q14v32b", "ph_adaptive_v32_r3")]),
         ("adaptive v3.1", [("q14d", "ph_adaptive_v31"), ("q14e", "ph_adaptive_v31_r2"), ("q14e", "ph_adaptive_v31_r3")]), ("adaptive v2", [("q14", "ph_adaptive_v2")])])
    show_trace("8B Azure light", [("f6_stock", "lt_stock_ar")], [("static 3V+1D (80/12)", [("m80", "lt_static_3v1d")]),
        ("adaptive v3.4 from 4V", [("f8v34", f"lt_adaptive_v34_fromAR_r{i}") for i in (1, 2, 3)]), ("adaptive v3.1 from 4V", [("f8", "lt_adaptive_v31_fromAR"), ("f9", "lt_adaptive_v31_fromAR_r2"), ("f9", "lt_adaptive_v31_fromAR_r3")])])
    show_trace("8B Azure heavy", [("f6_stock", "hv_stock_ar")], [("adaptive v3.4", [("f8v34", "hv_adaptive_v34")]),
        ("adaptive v3.1", [("f8", "hv_adaptive_v31"), ("f9", "hv_adaptive_v31_r2"), ("f9", "hv_adaptive_v31_r3")])] +
        [(f"static 3V+1D ({d}/{c})", [(d, c)]) for d in ("f2", "f3", "m85") for c in ("hv_static_3v1d", "static_3v1d") if os.path.exists(f"{R}/{d}/trace_{c}")])
    show_trace("8B BurstGPT light", [("f8B_stock", "lt_stock_ar")], [("static 3V+1D", [("f8B", "lt_static_3v1d")]), ("static 3V+1D (80/12)", [("m80", "bg_lt_static_3v1d")]), ("static 2V+2D", [("f8B", "lt_static_2v2d")]), ("adaptive v3.1", [("f8B", "lt_adaptive_v31")])])
    show_trace("8B BurstGPT heavy", [("f8B_stock", "hv_stock_ar")], [("static 3V+1D", [("f8B", "hv_static_3v1d")]), ("adaptive v3.1", [("f8B", "hv_adaptive_v31")])])
    show_trace("8B generation-heavy light", [("f8L_stock", "lt_stock_ar")], [("static 3V+1D", [("f8L", "lt_static_3v1d")]), ("static 2V+2D", [("f8L", "lt_static_2v2d")]), ("adaptive v3.4", [("f8v34", "long_lt_adaptive_v34")]), ("adaptive v3.1", [("f8L", "lt_adaptive_v31")])])
    show_trace("8B generation-heavy heavier", [("f8L_stock", "hv_stock_ar")], [("static 3V+1D", [("f8L", "hv_static_3v1d")]), ("adaptive v3.4", [("f8v34", "long_hv_adaptive_v34")]), ("adaptive v3.1", [("f8L", "hv_adaptive_v31")])])
    show_trace("14B Azure light", [("q14t_stock", "lt_stock_ar")], [("static 3V+1D", [("q14t", "lt_static_3v1d")]), ("static 2V+2D", [("q14t", "lt_static_2v2d")]), ("adaptive v3.1", [("q14t", "lt_adaptive_v31")])])
    show_trace("14B Azure heavy", [("q14t_stock", "hv_stock_ar")], [("static 3V+1D", [("q14t", "hv_static_3v1d")]), ("adaptive v3.1", [("q14t", "hv_adaptive_v31")])])
    show_trace("14B BurstGPT light", [("q14B_stock", "lt_stock_ar"), ("q14B2_stock", "lt_stock_ar")], [("static 3V+1D", [("q14B", "lt_static_3v1d"), ("q14B2", "lt_static_3v1d")]), ("static 2V+2D", [("q14B", "lt_static_2v2d"), ("q14B2", "lt_static_2v2d")]),
        ("adaptive v3.4", [("q14v34", "bg_lt_adaptive_v34")]), ("adaptive v3.1", [("q14B", "lt_adaptive_v31"), ("q14B2", "lt_adaptive_v31")])])
    show_trace("14B BurstGPT heavy", [("q14B_stock", "hv_stock_ar"), ("q14B2_stock", "hv_stock_ar")], [("static 3V+1D", [("q14B", "hv_static_3v1d"), ("q14B2", "hv_static_3v1d")]), ("adaptive v3.1", [("q14B", "hv_adaptive_v31"), ("q14B2", "hv_adaptive_v31")])])
    show_trace("14B generation-heavy light", [("q14L_stock", "lt_stock_ar"), ("q14L2_stock", "lt_stock_ar")], [("static 3V+1D", [("q14L", "lt_static_3v1d"), ("q14L2", "lt_static_3v1d")]), ("static 2V+2D", [("q14L", "lt_static_2v2d"), ("q14L2", "lt_static_2v2d")]),
        ("adaptive v3.4", [("q14v34", f"long_lt_adaptive_v34_r{i}") for i in (1, 2, 3)]), ("adaptive v3.1", [("q14L", "lt_adaptive_v31"), ("q14L2", "lt_adaptive_v31")])])
    show_trace("14B generation-heavy heavy", [("q14L_stock", "hv_stock_ar"), ("q14L2_stock", "hv_stock_ar")], [("static 3V+1D", [("q14L", "hv_static_3v1d"), ("q14L2", "hv_static_3v1d")]), ("adaptive v3.4", [("q14v34", "long_hv_adaptive_v34")]), ("adaptive v3.1", [("q14L", "hv_adaptive_v31"), ("q14L2", "hv_adaptive_v31")])])
