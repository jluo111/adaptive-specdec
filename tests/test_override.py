"""v3.2 table override: a short memory must not hold the fleet at a split the learned table shows to be clearly worse."""
import json, sys, tempfile, types
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))   # repository root
import specdec.controller as C
def fleet(policy, roles="V,V,V,V"):
    d = tempfile.mkdtemp(); a = types.SimpleNamespace(dir=d, mode="adaptive", policy=json.dumps(policy), gpus="0,1,2,3", roles=roles, verifier_base=8400, drafter_base=8300, tick=5.0)
    return C.Fleet(a), d
def drive(f, clock, steps, load=19.0, speeds={0: 27.0, 1: 43.7, 2: 30.0, 3: 20.0}):
    gen = {g.gid: (g.hist[-1][3] if g.hist else 0.0) for g in f.gpus}
    for _ in range(steps):
        clock[0] += 5.0; vs = [g for g in f.gpus if g.role == "V"]; b = load / len(vs); speed = speeds[4 - len(vs)]
        for g in f.gpus:
            r = b if g.role == "V" else 0.0; gen[g.gid] += speed * r * 5.0; g.hist.append((clock[0], r, 0.0, gen[g.gid], 0, 0, 0)); g.hist[:] = g.hist[-20:]
        f.fh.append((clock[0], sum(g.hist[-1][1] for g in f.gpus), 0.0, sum(gen.values()))); st = f.window_stats()
        if st: f.slow_probe3(clock[0], st)
for override, expect in [(False, "VVVV"), (True, None)]:
    clock = [1000.0]; C.time.time = lambda: clock[0]
    f, d = fleet({"slow": "probe3", "settle": 20, "margin": 0.05, "table_override": override})
    f.last_change = clock[0] - 400                              # min interval already satisfied
    f.memory.append({"n_d": 0, "move": "V->D", "load": 19.0, "t": clock[0], "ttl": 360.0, "short": True})   # written after a not-comparable probe
    for k in (4, 5, 6, 7): f.table[(1, k)] = [43.7, 40, clock[0]]  # 3V+1D was measured clearly faster at this load
    drive(f, clock, 30)
    roles = "".join(g.role for g in f.gpus); nd = roles.count("D")
    print(f"table_override={override}: roles after 150 s = {roles}")
    assert (roles == expect) if expect else nd == 1, "unexpected roles"
# a measured failure (not short) must never be overridden
clock = [1000.0]; C.time.time = lambda: clock[0]
f, d = fleet({"slow": "probe3", "settle": 20, "margin": 0.05, "table_override": True}); f.last_change = clock[0] - 400
f.memory.append({"n_d": 0, "move": "V->D", "load": 19.0, "t": clock[0], "ttl": 900.0, "short": False})
for k in (4, 5, 6, 7): f.table[(1, k)] = [43.7, 40, clock[0]]
drive(f, clock, 30); print("measured failure kept:", "".join(g.role for g in f.gpus)); assert "D" not in "".join(g.role for g in f.gpus)
print("override tests passed")
