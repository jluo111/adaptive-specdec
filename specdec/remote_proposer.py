"""Remote-drafter proposer for vLLM (custom_class speculative method).

The verifier engine (target model) calls propose() once per decode step. For every running request
we send its current token prefix to a separate drafter server (a plain vLLM server running the small
model with prefix caching) and get back k greedy draft tokens. Only token ids cross the link.

Configuration via environment variables (read in the engine-core process):
  SPECDEC_DRAFTER_URLS   comma-separated base URLs, e.g. http://127.0.0.1:8301,http://127.0.0.1:8303
  SPECDEC_DRAFTER_MODEL  served model name on the drafters (default: drafter)
  SPECDEC_STATS_FILE     optional path; one JSON line per propose() call with timing
  SPECDEC_DISABLE_FILE   optional path; if the file exists, drafting is skipped (AR fallback, used by the controller)
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np


class RemoteDraftProposer:
    def __init__(self, vllm_config):
        spec = vllm_config.speculative_config
        self.k = spec.num_speculative_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.urls = [u.strip().rstrip("/") for u in os.environ["SPECDEC_DRAFTER_URLS"].split(",") if u.strip()]
        self.model = os.environ.get("SPECDEC_DRAFTER_MODEL", "drafter")
        self.disable_file = os.environ.get("SPECDEC_DISABLE_FILE")
        self.clients = [httpx.Client(base_url=u, timeout=30.0) for u in self.urls]
        self.pool = ThreadPoolExecutor(max_workers=max(1, len(self.urls)))
        stats = os.environ.get("SPECDEC_STATS_FILE")
        self.stats = open(stats, "a", buffering=1) if stats else None
        self.calls = 0

    def load_model(self, *args, **kwargs):
        pass

    def _draft(self, client, prompts):
        r = client.post("/v1/completions", json={
            "model": self.model, "prompt": prompts, "max_tokens": self.k, "temperature": 0,
            "return_token_ids": True, "skip_special_tokens": False, "add_special_tokens": False,
        })
        r.raise_for_status()
        out = [None] * len(prompts)
        for c in r.json()["choices"]:
            out[c["index"]] = c.get("token_ids") or []
        return out

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        n = len(sampled_token_ids)
        drafts = [[] for _ in range(n)]
        if self.disable_file and os.path.exists(self.disable_file):
            return drafts
        idx = [i for i, s in enumerate(sampled_token_ids)
               if len(s) and num_tokens_no_spec[i] + self.k < self.max_model_len]
        if not idx:
            return drafts
        t0 = time.perf_counter()
        prompts = [token_ids_cpu[i, : num_tokens_no_spec[i]].tolist() for i in idx]
        nd = len(self.clients)
        t1 = time.perf_counter()
        try:
            if nd == 1 or len(idx) == 1:
                res = self._draft(self.clients[self.calls % nd], prompts)
            else:  # split the batch across drafters
                chunks = [list(range(j, len(idx), nd)) for j in range(nd)]
                futs = [self.pool.submit(self._draft, self.clients[j], [prompts[p] for p in ch]) for j, ch in enumerate(chunks) if ch]
                res = [None] * len(idx)
                for ch, f in zip([c for c in chunks if c], futs):
                    for p, d in zip(ch, f.result()):
                        res[p] = d
        except Exception as e:  # drafter unavailable -> fall back to AR for this step
            if self.stats:
                self.stats.write(json.dumps({"t": time.time(), "error": str(e)[:200]}) + "\n")
            return drafts
        for i, d in zip(idx, res):
            drafts[i] = d[: self.k] if d else []
        self.calls += 1
        if self.stats:
            t2 = time.perf_counter()
            self.stats.write(json.dumps({"t": time.time(), "n": len(idx), "prep_ms": (t1 - t0) * 1e3,
                                         "rpc_ms": (t2 - t1) * 1e3, "ctx_tokens": int(sum(len(p) for p in prompts))}) + "\n")
        return drafts
