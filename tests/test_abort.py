"""v3.4 early abort. Two cases replay the failed hardware runs.
ramp  = 8B phased run 3: the probe is 61% faster while a new load phase raises in-flight load; it must not be aborted.
burst = 8B Azure light run 2: an arrival burst right after the switch makes the abort fire on 30 s of evidence.
        The abort itself is acceptable; locking the move for 15 minutes is not, so the split must be retried and kept."""
import json, sys, tempfile, types
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))   # repository root
import specdec.controller as C
BURST = [31, 46, 37, 44, 55, 42, 45, 30, 25]          # in-flight load per tick after the switch (from the hardware log)
def run(flag, case, steps):
    d = tempfile.mkdtemp(); pol = {"slow": "probe3", "settle": 20 if case == "burst" else 15, "margin": 0.05, "table_override": True, "judge_equal_load": True, "abort_equal_load": flag}
    if case == "ramp": pol.update(window=30, min_interval=60)
    a = types.SimpleNamespace(dir=d, mode="adaptive", policy=json.dumps(pol), gpus="0,1,2,3", roles="V,V,V,V", verifier_base=8400, drafter_base=8300, tick=5.0)
    clock = [1000.0]; C.time.time = lambda: clock[0]; f = C.Fleet(a); f.last_change = clock[0] - 400
    if case == "ramp":
        for k in (5, 6): f.table[(0, k)] = [47.5, 30, clock[0]]
        for k in (5, 6, 7, 8): f.table[(1, k)] = [60.0, 30, clock[0]]
    gen = {g.gid: 0.0 for g in f.gpus}; sw = None; aborted = False
    for step in range(steps):
        clock[0] += 5.0; vs = [g for g in f.gpus if g.role == "V"]; nd = 4 - len(vs); sw = (0 if sw is None else sw + 1) if nd > 0 else None
        if case == "ramp": L = 24 if step < 9 else 33; speed = (38.7 if L < 28 else 47.5) if nd == 0 else 62.3
        elif nd == 0: L = 28 if aborted else 37; speed = 43.5 if aborted else 40.0
        else: L = (BURST[sw] if sw < len(BURST) else 22) if not aborted else 22; speed = 62.0 - 0.57 * L
        for g in f.gpus:
            r = L / len(vs) if g.role == "V" else 0.0; gen[g.gid] += speed * r * 5.0; g.hist.append((clock[0], r, 0.0, gen[g.gid], 0, 0, 0)); g.hist[:] = g.hist[-20:]
        f.fh.append((clock[0], sum(g.hist[-1][1] for g in f.gpus), 0.0, sum(gen.values()))); st = f.window_stats()
        if st: f.slow_probe3(clock[0], st)
        if nd > 0 and all(g.role == "V" for g in f.gpus): aborted = True
    ev = [json.loads(l) for l in open(d + "/events.jsonl")]
    return "".join(g.role for g in f.gpus), [e["outcome"] for e in ev if e["event"] == "probe_result"]
off, on = run(False, "ramp", 40), run(True, "ramp", 40); print("ramp : off ->", off, "| on ->", on)
assert off[1][0] == "abort" and on[1][0] == "keep" and "D" in on[0]
off, on = run(False, "burst", 170), run(True, "burst", 170); print("burst: off ->", off, "| on ->", on)   # 850 s
assert off[1][0] == "abort" and "D" not in off[0], "with the option off the failure must reproduce (locked at 4V)"
assert "D" in on[0] and "keep" in on[1], "with the option on the split must be retried and kept within 14 minutes"
print("early-abort tests passed")
