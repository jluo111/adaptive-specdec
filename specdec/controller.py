"""Router + controller for a fleet of GPUs, each hosting a resident verifier (8B) and a resident drafter (1B).

Each GPU has a role: "V" (its verifier serves requests) or "D" (its drafter is in the drafter pool; its verifier
receives no new requests). Changing a role is a warm switch: no engine restarts, only routing and the drafter
lists read by the verifiers' proposers.

Modes:
  static    fixed roles, round-robin routing, SD always on               (static-split baseline; all-V = AR baseline)
  routing   fixed roles, least-loaded routing + fast loop (per-verifier SD on/off by load)   (routing-only baseline)
  adaptive  routing + slow loop that moves GPUs between the V and D pools (our controller)

Run: python -m specdec.controller --gpus 0,1,2,3 --roles V,V,V,D --mode adaptive --dir results/fleet/run1 --port 8500
"""
import argparse, asyncio, json, os, re, time
from dataclasses import dataclass, field

import aiohttp
from aiohttp import web

MET = re.compile(r'^vllm:(num_requests_running|num_requests_waiting|generation_tokens_total)(\{[^}]*\})? ([\d.e+]+)', re.M)


@dataclass
class Policy:
    b_hi: float = 40.0      # mean running batch per verifier above which verification is the bottleneck
    b_lo: float = 16.0      # projected batch below which a verifier can be given up for drafting
    w_hi: float = 1.0       # mean waiting requests (whole fleet) that signals verifier overload
    hit_lo: float = 0.5     # share of request-steps with drafts ready, below which drafters are starved
    sd_off: float = 48.0    # fast loop: turn SD off on a verifier above this running batch ...
    sd_on: float = 32.0     # ... and back on below this (hysteresis)
    min_interval: float = 180.0   # seconds before a verifier may be given up (V->D); see bottleneck_analysis.md
    min_interval_up: float = 15.0 # seconds before a GPU may be returned to verification (D->V): overload must be fixed fast
    window: float = 60.0    # seconds of history used for a slow-loop decision
    max_drafters: int = 99  # optional hard cap on the drafter pool (99 = no cap)
    slow: str = "probe"     # slow-loop strategy: "probe" (try a move, keep it only if measured speed improves) or "rules" (v1 thresholds)
    margin: float = 0.03    # a probed move is kept only if tokens per request-second improve by more than this fraction
    settle: float = 10.0    # seconds ignored after a role change before measuring its effect
    load_tol: float = 0.30  # relative change of in-flight load beyond which a probe measurement is not comparable
    stable_tol: float = 0.40  # (max-min)/mean of in-flight load over the window must be below this to start a probe
    memory_ttl: float = 900.0 # seconds a failed move is remembered (for a similar load level)
    # --- slow="probe3": guarded probing with an online speed table (added after the 2026-11-22 review) ---
    abort_load: float = 1.3   # abort a V->D probe when in-flight load exceeds this multiple of its pre-probe value (2 ticks)
    abort_speed: float = 0.9  # ... or when speed since the probe started is below this fraction of the pre-probe speed (>=3 ticks)
    table_min: int = 5        # samples needed before the learned speed table is trusted for a prediction
    trend_tol: float = 0.10   # load counts as rising when the second half of the window exceeds the first by this fraction
    judge_equal_load: bool = False  # v3.3: when in-flight load changed during a probe, compare against the learned speed of
                                    # the previous split at the NEW load (in open loop a faster split lowers the load itself)
    abort_equal_load: bool = False  # v3.4: early abort compares at equal load when the table allows, never fires on a probe that
                                    # is clearly faster, and is remembered in proportion to its evidence (floor 2 x min_interval, not memory_ttl)
    table_override: bool = False  # v3.2: a clear table prediction (gain > 3 x margin) may override *short* memories
                                  # (those written after a queue or after a not-comparable probe), never measured failures


def decide(n_v: int, n_d: int, batch: float, waiting: float, hit: float | None, pol: Policy, batch_peak: float | None = None) -> str | None:
    """Slow-loop rule. Returns 'D->V', 'V->D' or None. Pure function so it can be unit-tested.
    batch is the window mean of running requests per verifier; batch_peak the window maximum (used for V->D,
    so a verifier is only given up after the load has been low for the whole window)."""
    if n_d > 0 and (waiting > pol.w_hi or batch > pol.b_hi):
        return "D->V"                                  # verification is the bottleneck: give a GPU back
    if n_v > 1 and waiting <= 0 and n_d < pol.max_drafters:
        projected = (batch if batch_peak is None else batch_peak) * n_v / (n_v - 1)   # batch per verifier if one is removed
        if projected < pol.b_lo and (n_d == 0 or (hit is not None and hit < pol.hit_lo)):
            return "V->D"                              # spare verification capacity and drafters are short
    return None


def judge_probe(s0: float, l0: float, s1: float, l1: float, pol: Policy) -> str:
    """Outcome of a probed move. s = tokens per request-second (fleet-wide), l = mean in-flight requests.
    Returns 'keep', 'revert' or 'inconclusive' (load changed too much to compare; the move is kept, nothing learned)."""
    shift = (l1 - l0) / max(l0, 1.0)
    if abs(shift) <= pol.load_tol:
        return "keep" if s1 > s0 * (1 + pol.margin) else "revert"
    if shift > 0 and s1 < s0 * (1 - pol.margin):
        return "revert"                               # open-loop: requests piled up and each one got slower
    return "inconclusive"


def blocked(memory: list, n_d: int, move: str, load: float, now: float, pol: Policy) -> bool:
    """True if this move from this pool size already failed at a similar load recently."""
    return any(m["n_d"] == n_d and m["move"] == move and now - m["t"] < pol.memory_ttl
               and abs(load - m["load"]) / max(m["load"], 1.0) <= pol.load_tol for m in memory)


def blocked3(memory: list, n_d: int, move: str, load: float, now: float) -> bool:
    """Monotone memory: giving up a verifier that failed at load L is not retried at any load >= 0.7 L;
    taking a verifier back that failed at load L is not retried at any load <= 1.3 L."""
    for m in memory:
        if m["n_d"] != n_d or m["move"] != move or now - m["t"] >= m.get("ttl", 900.0): continue
        if (move == "V->D" and load >= 0.7 * m["load"]) or (move == "D->V" and load <= 1.3 * m["load"]): return True
    return False


def blockers3(memory: list, n_d: int, move: str, load: float, now: float) -> list:
    """The memory entries that currently forbid this move (same rule as blocked3)."""
    out = []
    for m in memory:
        if m["n_d"] != n_d or m["move"] != move or now - m["t"] >= m.get("ttl", 900.0): continue
        if (move == "V->D" and load >= 0.7 * m["load"]) or (move == "D->V" and load <= 1.3 * m["load"]): out.append(m)
    return out


def bucket(batch: float) -> int:
    """Half-octave bucket of running requests per verifier."""
    import math
    return int(round(2 * math.log2(max(batch, 1.0))))


def pick_probe(n_v: int, n_d: int, batch: float, load: float, memory: list, now: float, pol: Policy) -> str | None:
    """Which neighbouring split to try next, or None. Heavier batches try giving a GPU back to verification first."""
    order = ["D->V", "V->D"] if batch > pol.b_hi else ["V->D", "D->V"]
    for mv in order:
        if mv == "D->V" and n_d == 0: continue
        if mv == "V->D" and (n_v <= 1 or n_d >= pol.max_drafters): continue
        if not blocked(memory, n_d, mv, load, now, pol): return mv
    return None


@dataclass
class Gpu:
    gid: int
    role: str
    verifier: str = ""
    drafter: str = ""
    inflight: int = 0
    sd_enabled: bool = True
    hist: list = field(default_factory=list)   # (t, running, waiting, gen_tokens, hit, miss, pend)


class Fleet:
    def __init__(self, a):
        self.dir = a.dir; os.makedirs(a.dir, exist_ok=True)
        self.mode = a.mode; self.pol = Policy(**json.loads(a.policy)) if a.policy else Policy()
        gids = [int(g) for g in a.gpus.split(",")]; roles = a.roles.split(",")
        assert len(gids) == len(roles) and set(roles) <= {"V", "D"} and "V" in roles
        self.gpus = [Gpu(g, r, f"http://127.0.0.1:{a.verifier_base + g}", f"http://127.0.0.1:{a.drafter_base + g}") for g, r in zip(gids, roles)]
        self.rr = 0; self.last_change = time.time(); self.tick = a.tick
        self.fh = []            # fleet history: (t, running, waiting, generated tokens) summed over all GPUs
        self.probe = None       # {"move", "t", "s0", "l0", "n_d"} while a probed move is being evaluated
        self.memory = []        # failed moves: {"n_d", "move", "load", "t"}
        self.table = {}         # probe3: (n_d, batch bucket) -> [EMA speed, samples]
        self.events = open(os.path.join(a.dir, "events.jsonl"), "a", buffering=1)
        self.session: aiohttp.ClientSession | None = None
        self.apply_roles("init")

    # ---- files read by the verifiers' proposers ----
    def f(self, g: Gpu, name): return os.path.join(self.dir, f"{name}_gpu{g.gid}")

    def apply_roles(self, why):
        drafters = [g.drafter for g in self.gpus if g.role == "D"]
        for g in self.gpus:
            tmp = self.f(g, "drafters") + ".tmp"
            json.dump(drafters if g.role == "V" else [], open(tmp, "w")); os.replace(tmp, self.f(g, "drafters"))
        self.log({"event": "roles", "why": why, "roles": {g.gid: g.role for g in self.gpus}})

    def set_sd(self, g: Gpu, on: bool, why):
        if on == g.sd_enabled: return
        g.sd_enabled = on; p = self.f(g, "disable")
        if on:
            try: os.remove(p)
            except FileNotFoundError: pass
        else: open(p, "w").close()
        self.log({"event": "sd", "gpu": g.gid, "on": on, "why": why})

    def log(self, d): self.events.write(json.dumps({"t": time.time(), **d}) + "\n")

    # ---- routing ----
    def pick(self) -> Gpu:
        vs = [g for g in self.gpus if g.role == "V"]
        if self.mode == "static":
            self.rr += 1; return vs[self.rr % len(vs)]
        return min(vs, key=lambda g: g.inflight)

    async def proxy(self, req: web.Request):
        g = self.pick(); body = await req.read(); g.inflight += 1
        try:
            async with self.session.post(g.verifier + req.path, data=body, headers={"Content-Type": "application/json"}) as r:
                resp = web.StreamResponse(status=r.status, headers={"Content-Type": r.headers.get("Content-Type", "application/json")})
                await resp.prepare(req)
                async for chunk in r.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof(); return resp
        finally:
            g.inflight -= 1

    async def passthrough(self, req: web.Request):
        g = next(g for g in self.gpus if g.role == "V")
        async with self.session.get(g.verifier + req.path) as r:
            return web.Response(status=r.status, body=await r.read(), content_type=r.content_type)

    async def state(self, req):
        return web.json_response({"mode": self.mode, "gpus": [{"gpu": g.gid, "role": g.role, "inflight": g.inflight, "sd": g.sd_enabled,
                                                               "last": g.hist[-1] if g.hist else None} for g in self.gpus]})

    # ---- control loops ----
    async def scrape(self, g: Gpu):
        run = wait = gen = 0.0
        try:
            async with self.session.get(g.verifier + "/metrics", timeout=aiohttp.ClientTimeout(total=3)) as r:
                for m in MET.finditer(await r.text()):
                    v = float(m.group(3))
                    if m.group(1) == "num_requests_running": run += v
                    elif m.group(1) == "num_requests_waiting": wait += v
                    else: gen += v
        except Exception:
            pass
        c = {}
        try: c = json.load(open(self.f(g, "counters")))
        except (OSError, ValueError): pass
        g.hist.append((time.time(), run, wait, gen, c.get("hit", 0), c.get("miss", 0), c.get("pend", 0)))
        cutoff = time.time() - max(self.pol.window, 2 * self.tick) - self.tick
        while len(g.hist) > 2 and g.hist[0][0] < cutoff: g.hist.pop(0)

    def fleet_window(self, t0, t1, count_waiting=False, min_pts=3):
        """(speed, load, spread) over [t0, t1]: tokens per request-second, mean in-flight requests, (max-min)/mean of load.
        count_waiting=True divides by running+waiting, so queued requests cannot inflate the speed."""
        h = [x for x in self.fh if t0 <= x[0] <= t1]
        if len(h) < min_pts: return None
        k = (lambda x: x[1] + x[2]) if count_waiting else (lambda x: x[1])
        req_s = sum((h[i + 1][0] - h[i][0]) * (k(h[i]) + k(h[i + 1])) / 2 for i in range(len(h) - 1))
        loads = [x[1] + x[2] for x in h]; mean = sum(loads) / len(loads)
        if req_s <= 0 or mean <= 0: return None
        return (h[-1][3] - h[0][3]) / req_s, mean, (max(loads) - min(loads)) / mean

    def move(self, mv, why):
        if mv == "D->V":
            g = next(g for g in self.gpus if g.role == "D"); g.role = "V"
        else:
            g = min((g for g in self.gpus if g.role == "V"), key=lambda g: g.inflight); g.role = "D"
        self.last_change = time.time(); self.apply_roles(why)

    # ---------------- slow="probe3" ----------------
    def learn(self, now):
        """Online speed table: (n_d, batch bucket) -> EMA of tokens per request-second observed on each verifier."""
        if now - self.last_change < self.pol.settle: return
        n_d = sum(g.role == "D" for g in self.gpus)
        for g in self.gpus:
            if g.role != "V" or len(g.hist) < 2: continue
            a, b = g.hist[-2], g.hist[-1]; run = (a[1] + a[2] + b[1] + b[2]) / 2; dt = b[0] - a[0]
            if run < 1 or dt <= 0 or b[3] < a[3]: continue
            key = (n_d, bucket(run)); r = (b[3] - a[3]) / (run * dt); e = self.table.get(key)
            self.table[key] = [r, 1, now] if e is None or now - e[2] > 1800 else [0.8 * e[0] + 0.2 * r, e[1] + 1, now]

    def predict(self, n_d, batch):
        """Speed seen at this split and batch. Only the same or the next-heavier bucket is used (never a lighter one,
        which would be optimistic), and entries older than 30 min are ignored."""
        k = bucket(batch); now = time.time()
        for kk in (k, k + 1):
            e = self.table.get((n_d, kk))
            if e and e[1] >= self.pol.table_min and now - e[2] <= 1800: return e[0]
        return None

    def congested(self, n_d, batch, s_cur):
        """Model-free hint: at this split, requests are now >25% slower than they were at lighter batches."""
        k = bucket(batch); now = time.time()
        light = [e[0] for (nd, kk), e in self.table.items() if nd == n_d and kk < k and e[1] >= self.pol.table_min and now - e[2] <= 1800]
        return bool(light) and s_cur < 0.75 * max(light)

    def forecast(self, mv, n_v, n_d, batch, s_cur):
        """Predicted speed after a move from the learned table, or None if that split was never seen at that batch.
        For V->D the projected batch is corrected for open-loop pile-up (slower requests stay longer)."""
        n_v2 = n_v + (1 if mv == "D->V" else -1); n_d2 = n_d + (-1 if mv == "D->V" else 1)
        b0 = batch * n_v / n_v2; b2 = b0; r = None
        for _ in range(3):
            r = self.predict(n_d2, b2)
            if r is None: return None
            if mv == "D->V" or r <= 0: break
            b2 = b0 * max(s_cur / r, 1.0)
        return r

    def remember(self, n_d, mv, load, now, evidence=0.0, short=False, floor=None):
        """evidence = probe seconds x relative speed difference: a clear result is remembered longer
        (keeps the time lost to re-probing it near 1%); a repeated failure doubles the time."""
        prev = [m for m in self.memory if m["n_d"] == n_d and m["move"] == mv]
        base = max(self.pol.memory_ttl if floor is None else floor, evidence / 0.01)   # floor: see v3.4 early abort
        ttl = min(max(base, 2 * max(m.get("ttl", self.pol.memory_ttl) for m in prev)), 4 * 3600) if prev else min(base, 4 * 3600)
        if short: ttl = 2 * self.pol.min_interval
        self.memory = [m for m in self.memory if m not in prev] + [{"n_d": n_d, "move": mv, "load": load, "t": now, "ttl": ttl, "short": bool(short)}]

    def slow_probe3(self, now, st):
        pol = self.pol; n_v = sum(g.role == "V" for g in self.gpus); n_d = len(self.gpus) - n_v; since = now - self.last_change
        self.learn(now)
        last2 = self.fh[-2:]; queue_now = len(last2) == 2 and all(x[2] > 0 for x in last2)
        cur = self.fleet_window(now - pol.window, now, True)
        # A. overload: a queue on two consecutive ticks is fixed at once, and the lesson is recorded
        if n_d > 0 and queue_now and since >= pol.min_interval_up:
            load = cur[1] if cur else st["batch"] * n_v
            self.remember(n_d - 1, "V->D", load, now, short=True)   # a queue may be a transient stall: remember briefly
            if self.probe: self.log({"event": "probe_result", "move": self.probe["move"], "outcome": "overload", "s0": self.probe["s0"], "s1": 0, "l0": self.probe["l0"], "l1": load})
            self.probe = None; self.move("D->V", f"overload queue load={load:.0f}"); return
        # B. a probe is running: early abort for V->D, otherwise judge after settle + window
        if self.probe:
            pr = self.probe; rev = "V->D" if pr["move"] == "D->V" else "D->V"; el = now - pr["t"]
            if el < pol.settle: return
            w = self.fleet_window(pr["t"] + pol.settle, now, True, min_pts=2)
            out = None
            if pr["move"] == "V->D" and w is not None:
                over = [x[1] + x[2] > pol.abort_load * pr["l0"] for x in self.fh[-2:]]
                npts = len([x for x in self.fh if x[0] >= pr["t"] + pol.settle])
                if pol.abort_equal_load:
                    r_old = self.predict(pr["n_d"], w[1] / max(n_v + 1, 1))      # previous split at the load seen now
                    if r_old is not None:
                        if npts >= 3 and w[0] < pol.abort_speed * r_old: out = "abort"
                    elif w[0] <= pr["s0"] * (1 + pol.margin):                    # no table data: old rules, but never when clearly faster
                        if (len(over) == 2 and all(over)) or (npts >= 3 and w[0] < pol.abort_speed * pr["s0"]): out = "abort"
                elif (len(over) == 2 and all(over)) or (npts >= 3 and w[0] < pol.abort_speed * pr["s0"]): out = "abort"
            if out is None:
                if el < pol.settle + pol.window or w is None: return
                out = judge_probe(pr["s0"], pr["l0"], w[0], w[1], pol)
                shift = (w[1] - pr["l0"]) / max(pr["l0"], 1.0); decided = False
                if pol.judge_equal_load and abs(shift) > pol.load_tol:
                    n_v_old = n_v + (1 if pr["move"] == "V->D" else -1)          # verifiers before the move
                    r_old = self.predict(pr["n_d"], w[1] / max(n_v_old, 1))       # previous split at today's load
                    if r_old is not None:
                        out = "keep" if w[0] > r_old * (1 + pol.margin) else "revert"; decided = True
                    elif shift < 0 and w[0] > pr["s0"] * (1 + pol.margin):
                        out = "keep"; decided = True       # fewer requests in flight and each one faster
                if not decided:
                    if out == "inconclusive" and pr["move"] == "V->D": out = "revert"
                    if out == "revert" and pr["move"] == "D->V" and shift > pol.load_tol:
                        out = "inconclusive"   # load rose during the probe: not comparable. Stay, and learn nothing from it
            self.probe = None
            self.log({"event": "probe_result", "move": pr["move"], "outcome": out, "s0": pr["s0"], "s1": w[0], "l0": pr["l0"], "l1": w[1]})
            evid = el * abs(w[0] - pr["s0"]) / max(pr["s0"], 1e-9)
            if out == "inconclusive" and pr["move"] == "D->V":   # arrived here while load was rising: do not hand the GPU straight back
                self.remember(pr["n_d"] - 1, "V->D", w[1], now, short=True)
            if out == "keep":
                self.remember(pr["n_d"] + (1 if pr["move"] == "V->D" else -1), rev, pr["l0"], now, evid)
            elif out in ("revert", "abort"):
                if out == "abort" and pol.abort_equal_load:   # an abort rests on ~30 s: remember it in proportion to its evidence only
                    self.remember(pr["n_d"], pr["move"], pr["l0"], now, evid, floor=2 * pol.min_interval)
                else: self.remember(pr["n_d"], pr["move"], pr["l0"], now, evid)
                self.move(rev, f"{out} {pr['move']} speed {pr['s0']:.2f}->{w[0]:.2f} load {pr['l0']:.0f}->{w[1]:.0f}")
            return
        # C. choose a move: use the learned table when it has data, probe only what is unknown and safe
        if cur is None: return
        s0, l0, _ = cur
        h = [x for x in self.fh if x[0] >= now - pol.window]; half = len(h) // 2
        m1 = sum(x[1] + x[2] for x in h[:half]) / max(half, 1); m2 = sum(x[1] + x[2] for x in h[half:]) / max(len(h) - half, 1)
        rising = half >= 2 and m2 > m1 * (1 + pol.trend_tol)
        steady = half >= 2 and abs(m2 - m1) <= 0.25 * max(m1, 1.0)   # the window does not straddle a load step
        quiet = all(x[2] == 0 for x in h) and st["full_window"] and steady
        self.memory = [m for m in self.memory if now - m["t"] < m.get("ttl", pol.memory_ttl)]
        crowded = self.congested(n_d, st["batch"], s0)
        for mv in (["D->V", "V->D"] if (rising or crowded) else ["V->D", "D->V"]):
            if mv == "D->V" and n_d == 0: continue
            if mv == "V->D" and (n_v <= 1 or n_d >= pol.max_drafters): continue
            f = self.forecast(mv, n_v, n_d, st["batch"], s0)
            blk = blockers3(self.memory, n_d, mv, l0, now)
            if blk and not (pol.table_override and f is not None and f > s0 * (1 + 3 * pol.margin) and all(m.get("short") for m in blk)):
                continue
            if f is not None and f < s0 * (1 + pol.margin): continue        # the table says it does not pay
            informed = f is not None
            if mv == "V->D":
                if since < pol.min_interval or not quiet or rising: continue   # only with visible slack
                if crowded and not informed: continue                           # verifiers already slowed down: no blind probe
            else:
                guard = max(pol.min_interval_up, pol.settle) if informed else pol.min_interval   # no fast move on a mere ramp-up
                if since < guard or not st["full_window"]: continue
            self.probe = {"move": mv, "t": now, "s0": s0, "l0": l0, "n_d": n_d}
            self.move(mv, f"{'table' if informed else 'probe'} {mv} speed0={s0:.2f} load={l0:.0f}" + (f" predicted={f:.2f}" if informed else ""))
            return

    def slow_probe(self, now, st):
        pol = self.pol; n_v = sum(g.role == "V" for g in self.gpus); n_d = len(self.gpus) - n_v; since = now - self.last_change
        # hard rule: a queue at the verifiers is fixed immediately, no experiment
        if n_d > 0 and st["waiting"] > pol.w_hi and since >= pol.min_interval_up:
            if self.probe and self.probe["move"] == "V->D":
                self.memory.append({"n_d": self.probe["n_d"], "move": "V->D", "load": self.probe["l0"], "t": now})
            self.probe = None; self.move("D->V", f"overload waiting={st['waiting']:.1f}"); return
        if self.probe:                                  # evaluate a move made earlier
            pr = self.probe
            if now - pr["t"] < pol.settle + pol.window: return
            w = self.fleet_window(pr["t"] + pol.settle, now)
            if w is None: return
            s1, l1, _ = w; out = judge_probe(pr["s0"], pr["l0"], s1, l1, pol); self.probe = None
            self.log({"event": "probe_result", "move": pr["move"], "outcome": out, "s0": pr["s0"], "s1": s1, "l0": pr["l0"], "l1": l1})
            rev = "V->D" if pr["move"] == "D->V" else "D->V"
            if out == "keep":                           # the way back is known to be worse at this load: do not probe it
                self.memory.append({"n_d": pr["n_d"] + (1 if pr["move"] == "V->D" else -1), "move": rev, "load": pr["l0"], "t": now})
            if out == "revert":
                self.memory.append({"n_d": pr["n_d"], "move": pr["move"], "load": pr["l0"], "t": now})
                self.move("V->D" if pr["move"] == "D->V" else "D->V", f"revert {pr['move']} speed {pr['s0']:.2f}->{s1:.2f}")
            return
        if since < pol.min_interval: return
        w = self.fleet_window(now - pol.window, now)
        if w is None or not st["full_window"]: return
        s0, l0, spread = w
        if spread > pol.stable_tol: return              # load is moving: wait for it to settle before experimenting
        self.memory = [m for m in self.memory if now - m["t"] < pol.memory_ttl]
        mv = pick_probe(n_v, n_d, st["batch"], l0, self.memory, now, pol)
        if mv is None: return
        self.probe = {"move": mv, "t": now, "s0": s0, "l0": l0, "n_d": n_d}
        self.move(mv, f"probe {mv} speed0={s0:.2f} load={l0:.0f}")

    def window_stats(self):
        vs = [g for g in self.gpus if g.role == "V" and len(g.hist) >= 2]
        if not vs: return None
        t0 = time.time() - self.pol.window
        batch = wait = 0.0; hit = tot = 0.0; peak = 0.0; full = True
        for g in vs:
            h = [x for x in g.hist if x[0] >= t0] or g.hist[-2:]
            full = full and (h[-1][0] - h[0][0] >= 0.8 * self.pol.window - self.tick)
            batch += sum(x[1] for x in h) / len(h); wait += sum(x[2] for x in h) / len(h); peak = max(peak, max(x[1] for x in h))
            a, b = h[0], h[-1]; dh, dm, dp = b[4] - a[4], b[5] - a[5], b[6] - a[6]
            hit += max(dh, 0); tot += max(dh + dm + dp, 0)
        return {"batch": batch / len(vs), "peak": peak, "full_window": full, "waiting": wait, "hit": (hit / tot) if tot > 0 else None, "n_v": len(vs)}

    async def loop(self):
        while True:
            await asyncio.sleep(self.tick)
            await asyncio.gather(*(self.scrape(g) for g in self.gpus))
            now = time.time(); st = self.window_stats()
            self.fh.append((now, sum(g.hist[-1][1] for g in self.gpus), sum(g.hist[-1][2] for g in self.gpus), sum(g.hist[-1][3] for g in self.gpus)))
            self.fh = [x for x in self.fh if now - x[0] < 600]
            self.log({"event": "tick", "stats": st, "gpus": {g.gid: {"role": g.role, "running": g.hist[-1][1], "waiting": g.hist[-1][2],
                                                                   "gen": g.hist[-1][3], "inflight": g.inflight, "sd": g.sd_enabled} for g in self.gpus}})
            if self.mode == "static" or st is None: continue
            for g in self.gpus:                         # fast loop: per-verifier SD on/off with hysteresis
                if g.role != "V": continue
                run = g.hist[-1][1]
                if g.sd_enabled and run > self.pol.sd_off: self.set_sd(g, False, f"running={run:.0f}")
                elif not g.sd_enabled and run < self.pol.sd_on: self.set_sd(g, True, f"running={run:.0f}")
            if self.mode != "adaptive": continue
            if self.pol.slow == "probe3":
                self.slow_probe3(now, st); continue
            if self.pol.slow == "probe":
                self.slow_probe(now, st); continue
            n_v = sum(g.role == "V" for g in self.gpus); n_d = len(self.gpus) - n_v
            act = decide(n_v, n_d, st["batch"], st["waiting"], st["hit"], self.pol, st["peak"])
            since = now - self.last_change
            if act == "D->V" and since < self.pol.min_interval_up: continue
            if act == "V->D" and (since < self.pol.min_interval or not st["full_window"]): continue
            if act == "D->V":
                g = next(g for g in self.gpus if g.role == "D"); g.role = "V"
            elif act == "V->D":
                g = min((g for g in self.gpus if g.role == "V"), key=lambda g: g.inflight); g.role = "D"
            else: continue
            self.last_change = now; self.apply_roles(f"{act} batch={st['batch']:.1f} waiting={st['waiting']:.1f} hit={st['hit']}")


async def make_app(a):
    fleet = Fleet(a)
    fleet.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None))
    app = web.Application(client_max_size=64 * 2**20)
    app.router.add_post("/v1/completions", fleet.proxy); app.router.add_post("/v1/chat/completions", fleet.proxy)
    app.router.add_get("/v1/models", fleet.passthrough); app.router.add_get("/health", lambda r: web.Response(text="ok"))
    app.router.add_get("/state", fleet.state)
    app["fleet"] = fleet
    async def start(app): app["loop"] = asyncio.create_task(fleet.loop())
    async def stop(app): app["loop"].cancel(); await fleet.session.close()
    app.on_startup.append(start); app.on_cleanup.append(stop)
    return app


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True); ap.add_argument("--roles", required=True)
    ap.add_argument("--mode", choices=["static", "routing", "adaptive"], required=True)
    ap.add_argument("--dir", required=True); ap.add_argument("--port", type=int, default=8500)
    ap.add_argument("--verifier-base", type=int, default=8400); ap.add_argument("--drafter-base", type=int, default=8300)
    ap.add_argument("--tick", type=float, default=5.0); ap.add_argument("--policy", default="", help="JSON overrides for Policy fields")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse(); web.run_app(make_app(a), port=a.port, print=None)
