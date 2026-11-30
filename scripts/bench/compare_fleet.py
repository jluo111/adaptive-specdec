#!/usr/bin/env python
"""Equal-GPU comparison table for a fleet sweep. Usage: compare_fleet.py <fleet dir> [cfg ...]"""
import json, os, re, sys, glob
D = sys.argv[1]; cfgs = sys.argv[2:] or [os.path.basename(p)[6:] for p in sorted(glob.glob(f"{D}/bench_*"))]
names = sorted({os.path.basename(p)[:-5] for c in cfgs for p in glob.glob(f"{D}/bench_{c}/*.json")}, key=lambda n: (n.split("_")[0], int(re.findall(r"\d+", n)[-1])))
def J(c, n):
    p = f"{D}/bench_{c}/{n}.json"; return json.load(open(p)) if os.path.exists(p) else None
def al(c, n):
    def tot(f):
        s = {}
        for l in open(f):
            m = re.match(r'gpu\d+ (vllm:\w+_total)(\{[^}]*\})? ([\d.e+]+)', l)
            if m: s[m.group(1)] = s.get(m.group(1), 0) + float(m.group(3))
        return s
    try: a, b = tot(f"{D}/bench_{c}/{n}.metrics_after.txt"), tot(f"{D}/bench_{c}/{n}.metrics_before.txt")
    except FileNotFoundError: return None
    d = lambda k: a.get(k, 0) - b.get(k, 0)
    nd, acc, gen = d("vllm:spec_decode_num_drafts_total"), d("vllm:spec_decode_num_accepted_tokens_total"), d("vllm:generation_tokens_total")
    return (acc / gen if gen else 0.0)
for title, f in [("output tok/s", lambda r: f"{r['output_throughput']:.0f}"), ("failed requests", lambda r: f"{r.get('failed', 0)}"),
                 ("P50 TTFT ms", lambda r: f"{r['median_ttft_ms']:.0f}"), ("P99 TTFT ms", lambda r: f"{r['p99_ttft_ms']:.0f}"),
                 ("P50 TPOT ms", lambda r: f"{r['median_tpot_ms']:.1f}"), ("P99 TPOT ms", lambda r: f"{r['p99_tpot_ms']:.1f}"), ("P99 E2E s", lambda r: f"{r['p99_e2el_ms']/1000:.1f}")]:
    print(f"\n## {title}\n{'run':20}" + "".join(f"{c:>14}" for c in cfgs))
    for n in names: print(f"{n:20}" + "".join(f"{(f(J(c, n)) if J(c, n) else '-'):>14}" for c in cfgs))
print(f"\n## share of output tokens that came from accepted drafts\n{'run':20}" + "".join(f"{c:>14}" for c in cfgs))
for n in names: print(f"{n:20}" + "".join(f"{(format(al(c, n), '.2f') if al(c, n) is not None else '-'):>14}" for c in cfgs))
for c in cfgs:
    p = f"{D}/bench_{c}/events.jsonl"
    if not os.path.exists(p): continue
    ev = [json.loads(l) for l in open(p)]; t0 = ev[0]["t"]
    ch = [e for e in ev if e["event"] in ("roles", "sd") and e.get("why") != "init"]
    if ch:
        print(f"\n## controller actions in {c}: {sum(e['event']=='roles' for e in ch)} role changes, {sum(e['event']=='sd' for e in ch)} SD on/off switches")
        for e in ch[:14]: print(f"  t+{e['t']-t0:5.0f}s  " + (f"roles {''.join(e['roles'].values())}  ({e['why']})" if e["event"] == "roles" else f"gpu{e['gpu']} SD {'on' if e['on'] else 'off'} ({e['why']})"))
