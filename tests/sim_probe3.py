"""Closed- and open-loop simulation of slow="probe3" (no GPUs).
Plant: tokens per request-second r(n_d, b) depends on the split and on running requests per verifier b.
Open loop: requests arrive at rate lam, each needs OUT tokens, so in-flight L obeys dL/dt = lam - L*r/OUT."""
import json, math, random, sys, tempfile, types
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))   # repository root
import specdec.controller as C
OUT = 150.0; CAP = 128

def r_plant(n_d, b, kind="8b"):
    ar = 30.0 / (1 + b / 60.0)
    if n_d == 0: return ar
    lo = {"8b": {1: 1.25, 2: 1.20, 3: 1.0}, "14b": {1: 1.15, 2: 1.32, 3: 1.1}}[kind][n_d]
    g = lo if b <= 16 else max(0.7, lo - (lo - 0.8) * (b - 16) / 48.0)
    return ar * g

def run(scenario, policy, kind="8b", start="V,V,V,D", noise=0.03, seed=1):
    rng = random.Random(seed); d = tempfile.mkdtemp()
    a = types.SimpleNamespace(dir=d, mode="adaptive", policy=json.dumps({"slow": "probe3", **policy}), gpus="0,1,2,3", roles=start,
                              verifier_base=8400, drafter_base=8300, tick=5.0)
    clock = [1000.0]; C.time.time = lambda: clock[0]
    f = C.Fleet(a); f.last_change = clock[0]; gen = {g.gid: 0.0 for g in f.gpus}; L = 1.0; tr = []; done_tok = 0.0; lat_area = 0.0
    T = scenario["T"]
    for step in range(int(T / f.tick)):
        clock[0] += f.tick; t = clock[0] - 1000.0
        vs = [g for g in f.gpus if g.role == "V"]; n_v = len(vs); n_d = 4 - n_v
        if scenario["mode"] == "closed": L = max(scenario["load"](t), 0.0)
        run_tot = min(L, CAP * n_v); wait = L - run_tot; b = run_tot / n_v
        r = r_plant(n_d, b, kind) * (1 + rng.uniform(-noise, noise))
        if scenario["mode"] == "open":
            lam = scenario["lam"](t) * (1 + rng.uniform(-0.15, 0.15))
            L = max(1.0, L + f.tick * (lam - run_tot * r / OUT))
        done_tok += run_tot * r * f.tick; lat_area += L * f.tick
        for g in f.gpus:
            rg = b if g.role == "V" else 0.0; wg = wait / n_v if g.role == "V" else 0.0
            gen[g.gid] += r * rg * f.tick
            g.hist.append((clock[0], rg, wg, gen[g.gid], 0, 0, 0)); g.hist[:] = [x for x in g.hist if clock[0] - x[0] <= f.pol.window + 2 * f.tick]
        st = f.window_stats()
        f.fh.append((clock[0], sum(g.hist[-1][1] for g in f.gpus), sum(g.hist[-1][2] for g in f.gpus), sum(gen.values()))); f.fh = [x for x in f.fh if clock[0] - x[0] < 600]
        if st: f.slow_probe3(clock[0], st)
        tr.append((t, 4 - sum(g.role == "V" for g in f.gpus), L))
    ev = [json.loads(l) for l in open(d + "/events.jsonl")]
    ch = [e for e in ev if e["event"] == "roles" and e["why"] != "init"]
    return tr, ch, lat_area / T

def static_cost(scenario, n_d, kind="8b", seed=1):
    """mean in-flight (proportional to mean latency) with a fixed split, same arrivals."""
    rng = random.Random(seed); L = 1.0; area = 0.0; n_v = 4 - n_d
    for step in range(int(scenario["T"] / 5.0)):
        t = (step + 1) * 5.0
        if scenario["mode"] == "closed": return None
        run_tot = min(L, CAP * n_v); r = r_plant(n_d, run_tot / n_v, kind) * (1 + rng.uniform(-0.03, 0.03))
        lam = scenario["lam"](t) * (1 + rng.uniform(-0.15, 0.15)); L = max(1.0, L + 5.0 * (lam - run_tot * r / OUT)); area += L * 5.0
    return area / scenario["T"]

def show(name, tr, ch, extra=""):
    print(f"[{name}] role changes: {len(ch)} {extra}")
    for e in ch: print(f"    t+{e['t']-1000:5.0f}s {''.join(e['roles'].values())}  {e['why'][:75]}")

PH = {"min_interval": 60, "window": 30, "settle": 15, "margin": 0.05}; TRC = {"min_interval": 180, "window": 60, "settle": 20, "margin": 0.05}
# 1. phased closed loop, 8B-like
sc = {"mode": "closed", "T": 1800, "load": lambda t: 32 * min(1.0, t / 20.0) if t <= 600 else (32 if t > 1200 else 256)}   # includes a start-up ramp
tr, ch, _ = run(sc, PH); ends = [[nd for t, nd, _ in tr if e - 60 < t <= e][-1] for e in (600, 1200, 1800)]
show("phased 8B-like", tr, ch, f"| drafters at phase ends {ends} (best [1, 0, 1])"); assert ends == [1, 0, 1] and len(ch) <= 8
# 2. phased closed loop, 14B-like (two drafters best at low load)
tr, ch, _ = run(sc, PH, kind="14b"); ends = [[nd for t, nd, _ in tr if e - 60 < t <= e][-1] for e in (600, 1200, 1800)]
show("phased 14B-like", tr, ch, f"| drafters at phase ends {ends} (best [2, 0, 2])"); assert ends == [2, 0, 2] and len(ch) <= 10
# 3. heavy open-loop trace, start 3V+1D: must go to 4V quickly and never give a verifier up
hv = {"mode": "open", "T": 1400, "lam": lambda t: 14 + 3 * math.sin(t / 200.0)}
tr, ch, cost = run(hv, TRC); s0, s1 = static_cost(hv, 0), static_cost(hv, 1)
t_fix = next((e["t"] - 1000 for e in ch if "".join(e["roles"].values()) == "VVVV"), None)
show("heavy trace", tr, ch, f"| mean in-flight: adaptive {cost:.0f}, static 4V {s0:.0f}, static 3V+1D {s1:.0f}; reached 4V at t+{t_fix}s")
frac0 = sum(nd == 0 for t, nd, _ in tr if t > 300) / sum(1 for t, _, _ in tr if t > 300)
print(f"    time at 4V after 300 s: {frac0:.0%}")
assert frac0 > 0.9 and sum("V->D" in e["why"] and ("probe" in e["why"] or "table" in e["why"]) for e in ch) <= 1 and cost < 1.15 * s0
# 4. light open-loop trace, start all-V: must find 3V+1D and not stay at 2V+2D
lt = {"mode": "open", "T": 1400, "lam": lambda t: 7 + 1.5 * math.sin(t / 150.0)}
tr, ch, cost = run(lt, TRC, start="V,V,V,V"); s0, s1, s2 = static_cost(lt, 0), static_cost(lt, 1), static_cost(lt, 2)
frac = sum(nd == 1 for t, nd, _ in tr if t > 400) / sum(1 for t, _, _ in tr if t > 400)
show("light trace from all-V", tr, ch, f"| mean in-flight: adaptive {cost:.0f}, static 4V {s0:.0f}, 3V+1D {s1:.0f}, 2V+2D {s2:.0f}; time at 3V+1D after 400 s: {frac:.0%}")
assert tr[-1][1] == 1 and frac > 0.8 and cost < s0
print("probe3 simulation tests passed")
