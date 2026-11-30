"""v3.3: a probe that makes requests clearly faster must be kept even though in-flight load falls as a result.
Numbers are taken from the failed hardware run (14B long-output light, run 3)."""
import json, sys, tempfile, types
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))   # repository root
import specdec.controller as C
def run(equal_load, with_table):
    d = tempfile.mkdtemp(); pol = {"slow": "probe3", "settle": 30, "margin": 0.05, "table_override": True, "judge_equal_load": equal_load}
    a = types.SimpleNamespace(dir=d, mode="adaptive", policy=json.dumps(pol), gpus="0,1,2,3", roles="V,V,V,V", verifier_base=8400, drafter_base=8300, tick=5.0)
    clock = [1000.0]; C.time.time = lambda: clock[0]; f = C.Fleet(a); f.last_change = clock[0] - 400
    if with_table:
        for k in (3, 4, 5): f.table[(0, k)] = [27.5, 30, clock[0]]      # all-verifier split measured at light batches
    for k in (5, 6, 7): f.table[(1, k)] = [44.0, 30, clock[0]]          # 3V+1D measured clearly faster
    gen = {g.gid: 0.0 for g in f.gpus}; load = 22.7
    for step in range(60):
        clock[0] += 5.0; vs = [g for g in f.gpus if g.role == "V"]; nd = 4 - len(vs)
        speed = 27.5 if nd == 0 else 42.3; target = 22.7 if nd == 0 else 15.5; load += 0.5 * (target - load)   # faster split -> backlog shrinks
        for g in f.gpus:
            r = load / len(vs) if g.role == "V" else 0.0; gen[g.gid] += speed * r * 5.0; g.hist.append((clock[0], r, 0.0, gen[g.gid], 0, 0, 0)); g.hist[:] = g.hist[-20:]
        f.fh.append((clock[0], sum(g.hist[-1][1] for g in f.gpus), 0.0, sum(gen.values()))); st = f.window_stats()
        if st: f.slow_probe3(clock[0], st)
    ev = [json.loads(l) for l in open(d + "/events.jsonl")]
    return "".join(g.role for g in f.gpus), [e["outcome"] for e in ev if e["event"] == "probe_result"]
r = run(False, True); print("judge_equal_load off:", r); assert "D" not in r[0] and r[1][0] == "revert"        # reproduces the failure
r = run(True, True);  print("judge_equal_load on, table has the old split:", r); assert r[0].count("D") >= 1 and r[1][0] == "keep"
r = run(True, False); print("judge_equal_load on, no table data for the old split:", r); assert r[0].count("D") >= 1 and r[1][0] == "keep"
print("equal-load judgement tests passed")
