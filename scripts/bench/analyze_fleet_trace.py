#!/usr/bin/env python
"""Summarize trace replays through the router. Usage: analyze_fleet_trace.py <fleet dir> [cfg ...]"""
import json, sys, os, glob, numpy as np
D = sys.argv[1]; cfgs = sys.argv[2:] or [os.path.basename(p)[6:] for p in sorted(glob.glob(f"{D}/trace_*"))]
R = {}
for c in cfgs:
    rq = [json.loads(l) for l in open(f"{D}/trace_{c}/requests.jsonl")]; err = sum("error" in x for x in rq)
    rq = [x for x in rq if "error" not in x and x.get("ttft") is not None]
    t0 = min(x["t_send"] for x in rq); t1 = max(x["t_send"] + x["latency"] for x in rq)
    ttft = np.array([x["ttft"] for x in rq]) * 1e3; e2e = np.array([x["latency"] for x in rq]); out = np.array([x["out_tok"] for x in rq])
    m = out > 1; tpot = (e2e[m] - ttft[m] / 1e3) / (out[m] - 1) * 1e3
    R[c] = dict(n=len(rq), err=err, tok=out.sum(), dur=t1 - t0, tput=out.sum() / (t1 - t0), ttft50=np.median(ttft), ttft99=np.percentile(ttft, 99),
                tpot50=np.median(tpot), tpot99=np.percentile(tpot, 99), e2e50=np.median(e2e), e2e99=np.percentile(e2e, 99), e2emean=e2e.mean(),
                sched=np.array([x["t_sched"] for x in rq]), e2e_arr=e2e, tpot_arr=tpot, sched_m=np.array([x["t_sched"] for x in rq])[m])
rows = [("requests ok / errors", lambda r: f"{r['n']} / {r['err']}"), ("output tok/s (whole run)", lambda r: f"{r['tput']:.0f}"), ("TTFT P50 ms", lambda r: f"{r['ttft50']:.0f}"),
        ("TTFT P99 ms", lambda r: f"{r['ttft99']:.0f}"), ("TPOT P50 ms", lambda r: f"{r['tpot50']:.1f}"), ("TPOT P99 ms", lambda r: f"{r['tpot99']:.1f}"),
        ("E2E mean s", lambda r: f"{r['e2emean']:.2f}"), ("E2E P50 s", lambda r: f"{r['e2e50']:.2f}"), ("E2E P99 s", lambda r: f"{r['e2e99']:.2f}")]
print(f"{'metric':26}" + "".join(f"{c:>15}" for c in cfgs))
for name, f in rows: print(f"{name:26}" + "".join(f"{f(R[c]):>15}" for c in cfgs))
T = max(r["sched"].max() for r in R.values()); nb = 6; edges = np.linspace(0, T, nb + 1)
print(f"\nTPOT P50 ms by sixth of the replay (arrival rate in req/s on the right)\n{'segment':26}" + "".join(f"{c:>15}" for c in cfgs) + f"{'req/s':>9}")
for i in range(nb):
    row = f"{edges[i]/60:4.1f}-{edges[i+1]/60:4.1f} min".ljust(26)
    for c in cfgs:
        r = R[c]; sel = (r["sched_m"] >= edges[i]) & (r["sched_m"] < edges[i + 1]); row += f"{np.median(r['tpot_arr'][sel]):15.1f}"
    r = R[cfgs[0]]; print(row + f"{((r['sched'] >= edges[i]) & (r['sched'] < edges[i+1])).sum() / (edges[i+1]-edges[i]):9.1f}")
for c in cfgs:
    p = f"{D}/trace_{c}/events.jsonl"
    if not os.path.exists(p): continue
    ev = [json.loads(l) for l in open(p)]; t0 = ev[0]["t"]; tk = [e for e in ev if e["event"] == "tick" and e["stats"]]
    ch = [e for e in ev if e["event"] in ("roles", "sd") and e.get("why") != "init"]
    b = [e["stats"]["batch"] for e in tk]; h = [e["stats"]["hit"] for e in tk if e["stats"]["hit"] is not None]
    sdoff = np.mean([np.mean([not g["sd"] for g in e["gpus"].values() if g["role"] == "V"]) for e in tk])
    print(f"\n{c}: mean running per verifier {np.mean(b):.1f} (min {np.min(b):.1f}, max {np.max(b):.1f}); draft-ready share {np.mean(h) if h else float('nan'):.2f}; "
          f"verifier-time with SD off {sdoff:.2f}; role changes {sum(e['event']=='roles' for e in ch)}, SD switches {sum(e['event']=='sd' for e in ch)}")
    for e in ch:
        if e["event"] == "roles": print(f"   t+{(e['t']-t0)/60:5.1f} min  roles {''.join(e['roles'].values())}  ({e['why'][:70]})")
