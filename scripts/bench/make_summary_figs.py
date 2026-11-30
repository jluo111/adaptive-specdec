#!/usr/bin/env python
"""Figures for docs/results_summary.md (equal-GPU fleet experiments). Reads results/fleet/*; skips what is missing."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
R = f"{REPO}/results/fleet"; OUT = f"{REPO}/docs/figs"; PH = ["phase1_low_c32", "phase2_high_c256", "phase3_low_c32"]
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
C = {"stock": "#52514e", "ar": "#2a78d6", "s31": "#eb6834", "s22": "#eda100", "rt": "#1baf7a", "ad": "#6250d6", "ad3": "#e87ba4"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "grid.color": GRID, "figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK, "axes.labelcolor": INK})
def J(d, c, p):
    f = f"{R}/{d}/bench_{c}/{p}.json"; return json.load(open(f)) if os.path.exists(f) else None
def mean_runs(runs, p, key="output_throughput"):
    v = [J(d, c, p)[key] for d, c in runs if J(d, c, p)]; return (np.mean(v), min(v), max(v)) if v else None
def phased(name, cfgs, title, fn):
    cfgs = [(l, col, runs) for l, col, runs in cfgs if mean_runs(runs, PH[0])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2)); x = np.arange(3); w = 0.8 / len(cfgs)
    for ax, key, yl in [(axes[0], "output_throughput", "Output tokens / s"), (axes[1], "median_tpot_ms", "Median time per output token (ms)")]:
        for i, (l, col, runs) in enumerate(cfgs):
            m = [mean_runs(runs, p, key) for p in PH]; xs = x + (i - (len(cfgs) - 1) / 2) * w
            ax.bar(xs, [a[0] for a in m], w * 0.9, color=C[col], label=f"{l}" + (f" (n={len(runs)})" if len(runs) > 1 else ""))
            if len(runs) > 1: ax.errorbar(xs, [a[0] for a in m], yerr=[[a[0] - a[1] for a in m], [a[2] - a[0] for a in m]], fmt="none", ecolor=INK, lw=1, capsize=2)
        ax.set_xticks(x); ax.set_xticklabels(["low load\n(32 concurrent)", "high load\n(256 concurrent)", "low load\n(32 concurrent)"]); ax.set_ylabel(yl); ax.grid(axis="y", lw=0.6)
    axes[0].set_title(title, loc="left"); h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, ncol=4, loc="lower center"); fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{OUT}/{fn}", dpi=150); plt.close(fig); print("wrote", fn)
phased("8b", [("Stock vLLM AR", "stock", [("f6_stock", "ph_stock_ar")]), ("AR with proposer attached", "ar", [("f1", "ph_ar"), ("f4", "ph_ar_r2"), ("f4", "ph_ar_r3")]),
              ("Static 3V+1D", "s31", [("f1", "ph_static_3v1d"), ("f4", "ph_static_3v1d_r2"), ("f4", "ph_static_3v1d_r3")]), ("Static 2V+2D", "s22", [("f4", "ph_static_2v2d")]),
              ("Routing-only 3V+1D", "rt", [("f1", "ph_routing_3v1d"), ("f4", "ph_routing_3v1d_r2"), ("f4", "ph_routing_3v1d_r3")]),
              ("Adaptive v2", "ad", [("f4", "ph_adaptive_v2"), ("f4", "ph_adaptive_v2_r2"), ("f4", "ph_adaptive_v2_r3")]), ("Adaptive v3.1", "ad3", [("f8", "ph_adaptive_v31")])],
       "Llama-3.1-8B + 1B drafter, 4 GPUs, low -> high -> low load", "fleet_phased_8b.png")
phased("14b", [("Stock vLLM AR", "stock", [("q14_stock", "ph_stock_ar")]), ("AR with proposer attached", "ar", [("q14b", "ph_ar_ll")]), ("Static 3V+1D", "s31", [("q14", "ph_static_3v1d")]),
               ("Static 2V+2D", "s22", [("q14", "ph_static_2v2d")]), ("Routing-only 3V+1D", "rt", [("q14", "ph_routing_3v1d")]), ("Adaptive v2", "ad", [("q14", "ph_adaptive_v2")]), ("Adaptive v3.1", "ad3", [("q14d", "ph_adaptive_v31")])],
       "Qwen3-14B + 0.6B drafter, 4 GPUs, low -> high -> low load", "fleet_phased_14b.png")
# trace latency
def T(d, c):
    p = f"{R}/{d}/trace_{c}/requests.jsonl"
    if not os.path.exists(p): return None
    e = np.array([x["latency"] for x in map(json.loads, open(p)) if "error" not in x and x.get("ttft") is not None]); return e.mean(), np.percentile(e, 99)
sets = [("Light load (trace minutes 24-49 at 1.25x)", [("Stock\nvLLM AR", "stock", "f6_stock", "lt_stock_ar"), ("AR with\nproposer", "ar", "f3", "ar"), ("Static\n3V+1D", "s31", "f3", "static_3v1d"), ("Static\n2V+2D", "s22", "f4", "lt_static_2v2d"),
          ("Routing-only\n3V+1D", "rt", "f3", "routing_3v1d"), ("Adaptive v2\n(start 3+1)", "ad", "f4", "lt_adaptive_v2"), ("Adaptive v2\n(start 4+0)", "ad", "f5", "lt_adaptive_v2_fromAR"), ("Adaptive v3.1\n(start 4+0)", "ad3", "f8", "lt_adaptive_v31_fromAR")]),
        ("Heavy load (full trace at 2.5x)", [("Stock\nvLLM AR", "stock", "f6_stock", "hv_stock_ar"), ("AR with\nproposer", "ar", "f2", "ar"), ("Static\n3V+1D", "s31", "f2", "static_3v1d"), ("Routing-only\n3V+1D", "rt", "f2", "routing_3v1d"),
          ("Adaptive v1", "ad", "f2", "adaptive"), ("Adaptive v2", "ad", "f4", "hv_adaptive_v2"), ("Adaptive v3.1", "ad3", "f8", "hv_adaptive_v31")])]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (title, rows) in zip(axes, sets):
    rows = [(l, col, T(d, c)) for l, col, d, c in rows if T(d, c)]
    ax.bar(range(len(rows)), [r[2][0] for r in rows], 0.7, color=[C[r[1]] for r in rows])
    for i, r in enumerate(rows): ax.text(i, r[2][0], f"{r[2][0]:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=7.5); ax.set_ylabel("Mean end-to-end latency (s)"); ax.set_title(title, loc="left"); ax.grid(axis="y", lw=0.6)
fig.suptitle("Azure conversation trace replay, Llama-3.1-8B + 1B drafter, 4 GPUs", x=0.01, ha="left", fontsize=10, color=MUTED)
fig.tight_layout(); fig.savefig(f"{OUT}/fleet_trace_latency.png", dpi=150); plt.close(fig); print("wrote fleet_trace_latency.png")
# role timeline of the adaptive controller on 14B
for d, c, fn in [("q14", "ph_adaptive_v2", "fleet_roles_14b_v2.png"), ("q14d", "ph_adaptive_v31", "fleet_roles_14b_v31.png"), ("f8", "ph_adaptive_v31", "fleet_roles_8b_v31.png")]:
    p = f"{R}/{d}/bench_{c}/events.jsonl"
    if not os.path.exists(p): continue
    ev = [json.loads(l) for l in open(p)]; t0 = ev[0]["t"]; tk = [e for e in ev if e["event"] == "tick"]
    t = np.array([e["t"] - t0 for e in tk]) / 60; nd = [sum(g["role"] == "D" for g in e["gpus"].values()) for e in tk]
    load = [sum(g["running"] + g["waiting"] for g in e["gpus"].values()) for e in tk]
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax[0].plot(t, load, color=MUTED, lw=1.5); ax[0].set_ylabel("In-flight requests"); ax[0].grid(axis="y", lw=0.6)
    ax[1].step(t, nd, where="post", color=C["ad"], lw=2); ax[1].set_yticks([0, 1, 2, 3]); ax[1].set_ylabel("GPUs used as drafters"); ax[1].set_xlabel("Time (min)"); ax[1].grid(axis="y", lw=0.6)
    ax[0].set_title(f"Controller decisions over a low -> high -> low load run ({'Qwen3-14B' if d.startswith('q') else 'Llama-3.1-8B'})", loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/{fn}", dpi=150); plt.close(fig); print("wrote", fn)
