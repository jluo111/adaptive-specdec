#!/usr/bin/env python
"""4c: per-window comparison of AR vs draft_k3 under the replayed Azure trace, plus a static-split idle estimate
from the 4a cost model (draft share of a spec round at the observed batch size)."""
import json, os, csv, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
R = f"{REPO}/results/profiling"; FIG = f"{R}/figs"; W = 30.0
C = {"ar": "#2a78d6", "draft_k3": "#eb6834"}; L = {"ar": "AR (no spec)", "draft_k3": "Draft 1B, k=3"}

def load(cfg):
    d = f"{R}/trace_replay/{cfg}{SUFFIX}"; meta = json.load(open(f"{d}/meta.json")); t0 = meta["t_start"]
    req = pd.DataFrame([json.loads(l) for l in open(f"{d}/requests.jsonl")]); req = req[req.get("error").isna()] if "error" in req else req
    req["w"] = ((req.t_send - t0) // W).astype(int)
    met = pd.DataFrame([json.loads(l) for l in open(f"{d}/metrics.jsonl")]); met = met[met.get("error").isna()] if "error" in met else met
    met["rel"] = met.t - t0; met["w"] = (met.rel // W).astype(int)
    rows = []
    for w, g in met.groupby("w"):
        if len(g) < 2: continue
        dt = g.t.iloc[-1] - g.t.iloc[0]; delta = lambda k: (g[k].iloc[-1] - g[k].iloc[0]) if k in g else np.nan
        rq = req[req.w == w]
        rows.append(dict(config=cfg, w=w, t_min=w * W / 60, arrivals_per_s=len(rq) / W, out_tok_per_s=delta("vllm:generation_tokens_total") / dt,
                         running=g["vllm:num_requests_running"].mean(), waiting=g["vllm:num_requests_waiting"].mean(),
                         ttft_p50=rq.ttft.median() if len(rq) else np.nan, ttft_p99=rq.ttft.quantile(.99) if len(rq) else np.nan,
                         accept_len=1 + delta("vllm:spec_decode_num_accepted_tokens_total") / delta("vllm:spec_decode_num_drafts_total") if delta("vllm:spec_decode_num_drafts_total") > 0 else np.nan))
    return pd.DataFrame(rows)

_cm = f"{R}/stage_timing/stage_cost_model.csv"
if not __import__("os").path.exists(_cm):
    raise SystemExit("analyze_trace_replay.py needs the stage cost model (results/profiling/stage_timing/stage_cost_model.csv).\n"
                     "Produce it first: bash scripts/profile/launch_stage_timing.sh <five GPU ids>, then "
                     "python scripts/profile/summarize_stage_timing.py")
cm = pd.read_csv(_cm); cm = cm[cm.L == 1024].sort_values("B")
def draft_share(B): return float(np.interp(np.log2(max(B, 1)), np.log2(cm.B), cm.k3_draft_share))

dfs = {c: load(c) for c in ("ar", "draft_k3") if os.path.exists(f"{R}/trace_replay/{c}{SUFFIX}/meta.json")}
allw = pd.concat(dfs.values()); allw.to_csv(f"{R}/trace_replay/windows{SUFFIX}.csv", index=False)
m = dfs["ar"].merge(dfs["draft_k3"], on="w", suffixes=("_ar", "_spec"))
m["spec_gain"] = m.out_tok_per_s_spec / m.out_tok_per_s_ar; m["draft_share"] = m.running_spec.apply(draft_share)
print(f"windows: {len(m)}; spec throughput < AR in {int((m.spec_gain < 1).sum())} windows ({(m.spec_gain < 1).mean()*100:.0f}%)")
print(f"spec gain: min {m.spec_gain.min():.2f}, median {m.spec_gain.median():.2f}, max {m.spec_gain.max():.2f}")
print(f"running batch (spec): min {m.running_spec.min():.1f}, median {m.running_spec.median():.1f}, max {m.running_spec.max():.1f}")
print(f"draft share of a round (cost model, k=3): min {m.draft_share.min():.2f}, median {m.draft_share.median():.2f}, max {m.draft_share.max():.2f}")
print("=> with a static 1 drafter GPU : 1 verifier GPU split, drafter-GPU busy fraction would track draft_share; verifier-GPU busy fraction 1-draft_share.")
print(f"P99 TTFT (s): AR median over windows {m.ttft_p99_ar.median():.2f}, spec {m.ttft_p99_spec.median():.2f}; max AR {m.ttft_p99_ar.max():.2f}, spec {m.ttft_p99_spec.max():.2f}")
print(f"acceptance length over time: min {m.accept_len_spec.min():.2f} max {m.accept_len_spec.max():.2f}")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e5e1", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
ax[0].plot(m.t_min_ar, m.arrivals_per_s_ar, color="#52514e", lw=2); ax[0].set_ylabel("Arrivals (req/s)"); ax[0].set_title("Replayed Azure conversation trace (minutes 29-49, 0.8x speed, contexts <= 1024)", loc="left")
for c in ("ar", "draft_k3"):
    ax[1].plot(dfs[c].t_min, dfs[c].out_tok_per_s, color=C[c], lw=2, label=L[c]); ax[2].plot(dfs[c].t_min, dfs[c].ttft_p99, color=C[c], lw=2, label=L[c]); ax[3].plot(dfs[c].t_min, dfs[c].running, color=C[c], lw=2, label=L[c])
ax[1].set_ylabel("Output tok/s"); ax[1].legend(frameon=False, fontsize=9); ax[2].set_ylabel("P99 TTFT (s)"); ax[3].set_ylabel("Running requests"); ax[3].set_xlabel("Replay time (min)")
ax3b = ax[3]; 
for a in ax: a.grid(axis="y", lw=0.6)
fig.tight_layout(); fig.savefig(f"{FIG}/figC_trace_replay.png", dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.plot(m.t_min_ar, m.spec_gain, color="#eb6834", lw=2, label="Spec k=3 throughput / AR"); ax.axhline(1, color="#52514e", lw=0.8, ls=":")
ax2 = ax.twinx() if False else None
ax.plot(m.t_min_ar, m.draft_share, color="#6250d6", lw=2, label="Draft share of a round (cost model)"); ax.set_ylim(0, max(1.6, m.spec_gain.max() + 0.1)); ax.set_xlabel("Replay time (min)"); ax.set_title("Bottleneck moves with load: spec gain and drafter share over time", loc="left"); ax.legend(frameon=False, fontsize=9); ax.grid(axis="y", lw=0.6)
fig.tight_layout(); fig.savefig(f"{FIG}/figD_gain_and_draft_share.png", dpi=160); plt.close(fig); print("figs ->", FIG)
