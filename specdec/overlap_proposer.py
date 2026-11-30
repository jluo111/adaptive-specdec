"""Overlapped (non-blocking) remote-drafter proposer for vLLM (custom_class speculative method).

Each running request has a "draft stream": the drafter's greedy continuation of the request, produced ahead of
the verifier by background calls to a separate drafter server. propose() never waits for the drafter:
  * if the tokens the verifier actually committed still agree with the stream, hand out the next k stream tokens;
  * otherwise return no drafts for this step (plain AR step) and restart the stream from the real prefix.
Drafts are always verified by the target, so outputs stay exact; a stale stream can only cost speed.

Env: SPECDEC_DRAFTER_URLS, SPECDEC_DRAFTER_MODEL, SPECDEC_STATS_FILE, SPECDEC_DISABLE_FILE (as remote_proposer),
     SPECDEC_CHUNK (tokens per drafter call, default 8), SPECDEC_AHEAD (keep this many tokens ahead, default 8),
     SPECDEC_WAIT_MS (max time propose() may wait for in-flight drafts, default 0),
     SPECDEC_DRAFTER_FILE (optional JSON list of drafter URLs, re-read when it changes; empty list = no drafting),
     SPECDEC_COUNTER_FILE (optional; cumulative hit/miss/pend counters written about once per second).
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

FP = 8  # fingerprint length (tokens before the stream base) used to detect row reuse


class _Stream:
    __slots__ = ("version", "base", "fp", "cont", "inflight", "done")

    def __init__(self):
        self.version = 0; self.base = -1; self.fp = (); self.cont = []; self.inflight = False; self.done = False


class OverlapDraftProposer:
    def __init__(self, vllm_config):
        spec = vllm_config.speculative_config
        self.k = spec.num_speculative_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.urls = [u.strip().rstrip("/") for u in os.environ.get("SPECDEC_DRAFTER_URLS", "").split(",") if u.strip()]
        self.drafter_file = os.environ.get("SPECDEC_DRAFTER_FILE")
        self.counter_file = os.environ.get("SPECDEC_COUNTER_FILE")
        self._df_mtime = -1.0; self._df_checked = 0.0; self._cnt_written = 0.0
        self.cnt = {"hit": 0, "miss": 0, "pend": 0, "steps": 0}
        self._client_cache = {}
        self.model = os.environ.get("SPECDEC_DRAFTER_MODEL", "drafter")
        self.chunk = int(os.environ.get("SPECDEC_CHUNK", "8"))
        self.ahead = int(os.environ.get("SPECDEC_AHEAD", "8"))
        self.wait_s = float(os.environ.get("SPECDEC_WAIT_MS", "0")) / 1e3
        self.disable_file = os.environ.get("SPECDEC_DISABLE_FILE")
        self.clients = [self._client(u) for u in self.urls]
        self._reload_drafters(force=True)
        self.pool = ThreadPoolExecutor(max_workers=32)
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.streams: dict[int, _Stream] = {}
        self.rr = 0
        stats = os.environ.get("SPECDEC_STATS_FILE")
        self.stats = open(stats, "a", buffering=1) if stats else None

    def load_model(self, *args, **kwargs):
        pass

    def _client(self, url):
        c = self._client_cache.get(url)
        if c is None:
            c = self._client_cache[url] = httpx.Client(base_url=url, timeout=30.0, limits=httpx.Limits(max_connections=64))
        return c

    def _reload_drafters(self, force=False):
        """Pick up a new drafter list written by the controller (cheap mtime check, at most every 0.5 s)."""
        if not self.drafter_file:
            return
        now = time.time()
        if not force and now - self._df_checked < 0.5:
            return
        self._df_checked = now
        try:
            mt = os.path.getmtime(self.drafter_file)
            if mt == self._df_mtime:
                return
            urls = [u.rstrip("/") for u in json.load(open(self.drafter_file))]
            self._df_mtime = mt; self.urls = urls; self.clients = [self._client(u) for u in urls]
        except (OSError, ValueError):
            pass

    def _write_counters(self):
        now = time.time()
        if not self.counter_file or now - self._cnt_written < 1.0:
            return
        self._cnt_written = now
        try:
            tmp = self.counter_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"t": now, "n_drafters": len(self.clients), **self.cnt}, f)
            os.replace(tmp, self.counter_file)
        except OSError:
            pass

    # ---- background drafter call -------------------------------------------------------------
    def _job(self, client, jobs):
        """jobs: list of (row, version, prompt_token_ids, max_tokens)"""
        t0 = time.perf_counter()
        try:
            r = client.post("/v1/completions", json={
                "model": self.model, "prompt": [j[2] for j in jobs], "max_tokens": jobs[0][3], "temperature": 0,
                "return_token_ids": True, "skip_special_tokens": False, "add_special_tokens": False})
            r.raise_for_status()
            outs = [None] * len(jobs)
            for c in r.json()["choices"]:
                outs[c["index"]] = c.get("token_ids") or []
            err = None
        except Exception as e:
            outs = [[] for _ in jobs]; err = str(e)[:200]
        with self.cv:
            for (row, ver, _, want), toks in zip(jobs, outs):
                s = self.streams.get(row)
                if s is None or s.version != ver:
                    continue
                s.cont.extend(toks); s.inflight = False
                if len(toks) < want:
                    s.done = True
            self.cv.notify_all()
        if self.stats:
            self.stats.write(json.dumps({"t": time.time(), "job_n": len(jobs), "rpc_ms": (time.perf_counter() - t0) * 1e3, **({"error": err} if err else {})}) + "\n")

    def _submit(self, jobs):
        if not jobs:
            return
        clients = self.clients; nd = len(clients)
        if not nd:
            return
        for j in range(nd):
            part = jobs[j::nd]
            if part:
                self.pool.submit(self._job, clients[(self.rr + j) % nd], part)
        self.rr += 1

    # ---- called by the verifier engine once per decode step -----------------------------------
    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        t0 = time.perf_counter()
        nrows = len(sampled_token_ids)
        drafts = [[] for _ in range(nrows)]
        self._reload_drafters()
        if not self.clients or (self.disable_file and os.path.exists(self.disable_file)):
            self.cnt["steps"] += 1; self._write_counters()
            return drafts
        jobs = []; hit = miss = pend = 0; waiting = []
        with self.cv:
            for i, sampled in enumerate(sampled_token_ids):
                if not len(sampled):
                    continue
                n = int(num_tokens_no_spec[i])
                if n + self.k >= self.max_model_len:
                    continue
                s = self.streams.get(i)
                if s is None:
                    s = self.streams[i] = _Stream()
                ok = False
                if s.base >= FP and s.base <= n:
                    seg = token_ids_cpu[i, s.base - FP:n].tolist()
                    m = n - s.base
                    c = min(m, len(s.cont))
                    if tuple(seg[:FP]) == s.fp and seg[FP:FP + c] == s.cont[:c]:
                        if m <= len(s.cont):          # stream agrees with every committed token: rebase
                            s.cont = s.cont[m:]; s.base = n; s.fp = tuple(seg[-FP:]); ok = True
                        elif s.inflight:              # agrees so far, drafter still behind the verifier
                            pend += 1; waiting.append(i); continue
                if not ok:                            # mismatch / new row / drafter lost: restart from real prefix
                    miss += 1
                    s.version += 1; s.base = n; s.cont = []; s.done = False; s.inflight = True
                    full = token_ids_cpu[i, :n].tolist(); s.fp = tuple(full[-FP:])
                    jobs.append((i, s.version, full, self.chunk)); waiting.append(i)
                    continue
                if s.cont:
                    drafts[i] = s.cont[: self.k]; hit += 1
                else:
                    pend += 1; waiting.append(i)
                if (not s.inflight and not s.done and len(s.cont) < self.ahead
                        and n + len(s.cont) + self.chunk < self.max_model_len):
                    s.inflight = True
                    jobs.append((i, s.version, token_ids_cpu[i, :n].tolist() + s.cont, self.chunk))
        self._submit(jobs)
        if self.wait_s > 0 and waiting:               # optional bounded wait for in-flight drafts
            deadline = time.perf_counter() + self.wait_s
            with self.cv:
                while True:
                    left = [i for i in waiting if self.streams[i].inflight and not self.streams[i].cont]
                    rem = deadline - time.perf_counter()
                    if not left or rem <= 0:
                        break
                    self.cv.wait(rem)
                for i in waiting:
                    s = self.streams[i]; n = int(num_tokens_no_spec[i])
                    if s.base == n and s.cont and not drafts[i]:
                        drafts[i] = s.cont[: self.k]; hit += 1; pend -= 1
        self.cnt["hit"] += hit; self.cnt["miss"] += miss; self.cnt["pend"] += pend; self.cnt["steps"] += 1
        self._write_counters()
        if self.stats:
            self.stats.write(json.dumps({"t": time.time(), "n": hit + miss + pend, "hit": hit, "miss": miss, "pend": pend,
                                         "propose_ms": (time.perf_counter() - t0) * 1e3}) + "\n")
        return drafts
