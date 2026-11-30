"""Closed-loop simulation of the probe-and-revert slow loop (no GPUs). The 'plant' maps (load level, number of
drafters) to tokens per request-second; the controller must find the best split per level and not oscillate."""
import json, sys, tempfile, time, types
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))   # repository root
import specdec.controller as C

def run(speed, schedule, policy, noise=0.0, seed=0, start_roles="V,V,V,D"):
    import random; rng = random.Random(seed)
    d = tempfile.mkdtemp(); a = types.SimpleNamespace(dir=d, mode="adaptive", policy=json.dumps(policy), gpus="0,1,2,3", roles=start_roles,
                                                      verifier_base=8400, drafter_base=8300, tick=5.0)
    clock = [1000.0]; C.time.time = lambda: clock[0]
    f = C.Fleet(a); f.last_change = clock[0]; gen = {g.gid: 0.0 for g in f.gpus}; trace = []
    for step in range(int(schedule[-1][0] / f.tick)):
        clock[0] += f.tick; t = clock[0] - 1000.0
        level, load = next((lv, ld) for end, lv, ld in schedule if t <= end)
        vs = [g for g in f.gpus if g.role == "V"]; n_d = len(f.gpus) - len(vs)
        sp = speed[level][n_d] * (1 + rng.uniform(-noise, noise))
        for g in f.gpus:
            run_g = load / len(vs) if g.role == "V" else 0.0
            gen[g.gid] += sp * run_g * f.tick
            g.hist.append((clock[0], run_g, 0.0, gen[g.gid], 0, 0, 0))
            g.hist[:] = [x for x in g.hist if clock[0] - x[0] <= f.pol.window + 2 * f.tick]
        st = f.window_stats()
        f.fh.append((clock[0], sum(g.hist[-1][1] for g in f.gpus), 0.0, sum(gen.values()))); f.fh = [x for x in f.fh if clock[0] - x[0] < 600]
        if st: f.slow_probe(clock[0], st)
        trace.append((t, level, len(f.gpus) - sum(g.role == "V" for g in f.gpus)))
    ev = [json.loads(l) for l in open(d + "/events.jsonl")]
    changes = [e for e in ev if e["event"] == "roles" and e["why"] != "init"]
    return trace, changes

SPEED = {"low": {0: 40, 1: 50, 2: 45, 3: 30}, "high": {0: 25, 1: 20, 2: 15, 3: 8}}
SCHED = [(600, "low", 32), (1200, "high", 256), (1800, "low", 32)]
for name, noise in [("no noise", 0.0), ("2% noise", 0.02)]:
    tr, ch = run(SPEED, SCHED, {"min_interval": 60, "window": 30}, noise=noise)
    best = {"low": 1, "high": 0}
    frac = sum(nd == best[lv] for _, lv, nd in tr) / len(tr)
    ends = {end: [nd for t, lv, nd in tr if end - 60 < t <= end][-1] for end, _, _ in SCHED}
    print(f"[{name}] role changes: {len(ch)}; time at the best split: {frac:.0%}; drafters at the end of each phase: {list(ends.values())} (best: [1, 0, 1])")
    for e in ch: print(f"   t+{e['t']-1000:5.0f}s {''.join(e['roles'].values())}  {e['why'][:60]}")
    assert list(ends.values()) == [1, 0, 1], "did not converge"
    assert len(ch) <= 16, "too many changes"
# 14B-like plant where two drafters are best at low load
tr, ch = run({"low": {0: 27, 1: 30, 2: 33, 3: 20}, "high": {0: 18, 1: 15, 2: 10, 3: 5}}, SCHED, {"min_interval": 60, "window": 30})
ends = [[nd for t, lv, nd in tr if end - 60 < t <= end][-1] for end, _, _ in SCHED]
print(f"[2-drafter plant] changes {len(ch)}; drafters at phase ends {ends} (best: [2, 0, 2])"); assert ends == [2, 0, 2]
print("simulation tests passed")
