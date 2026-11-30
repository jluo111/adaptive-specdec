#!/usr/bin/env python
"""Aggregate vllm bench serve results + spec-decode metric deltas into summary.csv and figures."""
import json, re, os, sys, csv, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"

ROOT = f"{REPO}/results/baseline"
CFGS = [("ar", "AR (no spec)"), ("draft_k3", "Draft 1B, k=3"), ("draft_k5", "Draft 1B, k=5"), ("eagle3_k3", "EAGLE-3, k=3")]
COLORS = {"ar": "#2a78d6", "draft_k3": "#eb6834", "draft_k5": "#1baf7a", "eagle3_k3": "#eda100"}
FIG = os.path.join(ROOT, "figs"); os.makedirs(FIG, exist_ok=True)

def load_metrics(path):
    d = {}
    for l in open(path):
        m = re.match(r'(vllm:spec_decode_num_\w+?)(\{[^}]*\})? ([\d.e+]+)', l)
        if m: d.setdefault(m.group(1), []).append((m.group(2) or "", float(m.group(3))))
    return d

def spec_stats(cfg, name):
    b, a = (f"{ROOT}/{cfg}/{name}.metrics_before.txt", f"{ROOT}/{cfg}/{name}.metrics_after.txt")
    if not (os.path.exists(b) and os.path.exists(a)): return {}
    b, a = load_metrics(b), load_metrics(a)
    tot = lambda d, k: sum(v for _, v in d.get(k, []))
    nd = tot(a, "vllm:spec_decode_num_drafts_total") - tot(b, "vllm:spec_decode_num_drafts_total")
    ndt = tot(a, "vllm:spec_decode_num_draft_tokens_total") - tot(b, "vllm:spec_decode_num_draft_tokens_total")
    nac = tot(a, "vllm:spec_decode_num_accepted_tokens_total") - tot(b, "vllm:spec_decode_num_accepted_tokens_total")
    if nd <= 0: return {}
    # per-position acceptance
    pos = {}
    for lab, v in a.get("vllm:spec_decode_num_accepted_tokens_per_pos_total", []):
        p = int(re.search(r'position="(\d+)"', lab).group(1)); pos[p] = pos.get(p, 0) + v
    for lab, v in b.get("vllm:spec_decode_num_accepted_tokens_per_pos_total", []):
        p = int(re.search(r'position="(\d+)"', lab).group(1)); pos[p] = pos.get(p, 0) - v
    return {"accept_len": 1 + nac / nd, "accept_rate": nac / ndt if ndt else float("nan"),
            **{f"acc_pos{p}": pos[p] / nd for p in sorted(pos)}}

rows = []
for cfg, _ in CFGS:
    d = f"{ROOT}/{cfg}"
    if not os.path.isdir(d): continue
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"): continue
        name = f[:-5]; r = json.load(open(f"{d}/{f}"))
        m = re.match(r"(sharegpt)_rate(\d+)|(specbench)_(\w+)_c(\d+)|(humaneval)_c(\d+)", name)
        if m.group(1): ds, task, load = "sharegpt", "sharegpt", f"rate{m.group(2)}"; rate, conc = int(m.group(2)), None
        elif m.group(3): ds, task, load = "specbench", m.group(4), f"c{m.group(5)}"; rate, conc = None, int(m.group(5))
        else: ds, task, load = "humaneval", "humaneval", f"c{m.group(7)}"; rate, conc = None, int(m.group(7))
        rows.append({"config": cfg, "dataset": ds, "task": task, "load": load, "request_rate": rate, "concurrency": conc,
                     "completed": r["completed"], "duration_s": round(r["duration"], 1),
                     "req_per_s": round(r["request_throughput"], 3), "output_tok_per_s": round(r["output_throughput"], 1),
                     "total_tok_per_s": round(r["total_token_throughput"], 1),
                     "ttft_p50_ms": round(r["median_ttft_ms"], 1), "ttft_p99_ms": round(r["p99_ttft_ms"], 1),
                     "tpot_p50_ms": round(r["median_tpot_ms"], 2), "tpot_p99_ms": round(r["p99_tpot_ms"], 2),
                     "e2el_p50_ms": round(r["median_e2el_ms"], 0), "e2el_p99_ms": round(r["p99_e2el_ms"], 0),
                     **{k: round(v, 3) for k, v in spec_stats(cfg, name).items()}})

keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("acc_pos"), k))
with open(f"{ROOT}/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"wrote {len(rows)} rows -> {ROOT}/summary.csv")

def get(cfg, task, load, key):
    for r in rows:
        if r["config"] == cfg and r["task"] == task and r["load"] == load: return r.get(key, float("nan"))
    return float("nan")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "grid.color": "#e6e5e1", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
RATES = [1, 2, 4, 8, 16, 32]

# Fig 1: ShareGPT output throughput and P99 TPOT vs request rate (two panels, one axis each)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for cfg, label in CFGS:
    axes[0].plot(RATES, [get(cfg, "sharegpt", f"rate{r}", "output_tok_per_s") for r in RATES], "-o", color=COLORS[cfg], label=label, lw=2, ms=5)
    axes[1].plot(RATES, [get(cfg, "sharegpt", f"rate{r}", "tpot_p99_ms") for r in RATES], "-o", color=COLORS[cfg], label=label, lw=2, ms=5)
    axes[2].plot(RATES, [get(cfg, "sharegpt", f"rate{r}", "e2el_p99_ms") / 1000 for r in RATES], "-o", color=COLORS[cfg], label=label, lw=2, ms=5)
for ax, yl, t in zip(axes, ["Output tokens / s", "P99 TPOT (ms)", "P99 end-to-end latency (s)"], ["Throughput", "Per-token latency (tail)", "Request latency (tail)"]):
    ax.set_xscale("log", base=2); ax.set_xticks(RATES); ax.set_xticklabels(RATES); ax.set_xlabel("Request rate (req/s), ShareGPT")
    ax.set_ylabel(yl); ax.set_title(t, loc="left"); ax.grid(axis="y", lw=0.6)
axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("Llama-3.1-8B-Instruct on one RTX 6000 Ada, vLLM 0.32, ShareGPT (300 prompts per point)", x=0.01, ha="left", fontsize=10, color="#52514e")
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_sharegpt_vs_rate.png", dpi=160); plt.close(fig)

# Fig 2: acceptance length and per-task throughput at concurrency 8 (Spec-Bench tasks + HumanEval)
TASKS = [("mt_bench", "MT-Bench"), ("translation", "Translation"), ("summarization", "Summariz."), ("qa", "QA"), ("math_reasoning", "GSM8K"), ("rag", "RAG"), ("humaneval", "HumanEval")]
SPEC = [c for c in CFGS if c[0] != "ar"]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
x = range(len(TASKS)); w = 0.26
for i, (cfg, label) in enumerate(SPEC):
    axes[0].bar([xi + (i - 1) * w for xi in x], [get(cfg, t, "c8", "accept_len") for t, _ in TASKS], w * 0.92, color=COLORS[cfg], label=label)
axes[0].axhline(1, color="#52514e", lw=0.8, ls=":"); axes[0].set_ylabel("Mean acceptance length (tokens / round)"); axes[0].set_title("Acceptance by task, concurrency 8", loc="left")
for i, (cfg, label) in enumerate(SPEC):
    sp = [get(cfg, t, "c8", "output_tok_per_s") / get("ar", t, "c8", "output_tok_per_s") for t, _ in TASKS]
    axes[1].bar([xi + (i - 1) * w for xi in x], sp, w * 0.92, color=COLORS[cfg], label=label)
axes[1].axhline(1, color="#52514e", lw=0.8, ls=":"); axes[1].set_ylabel("Output throughput relative to AR"); axes[1].set_title("Serving speedup over AR by task, concurrency 8", loc="left")
for ax in axes:
    ax.set_xticks(list(x)); ax.set_xticklabels([n for _, n in TASKS], rotation=0); ax.grid(axis="y", lw=0.6)
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_acceptance_by_task.png", dpi=160); plt.close(fig)

# Fig 3: speedup vs concurrency (Spec-Bench all 480 at c32/c64, HumanEval c8/c32, ShareGPT rates as proxy)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
pts = [("specbench_all c32", "all_c32"), ("specbench_all c64", "all_c64")]
for i, (cfg, label) in enumerate(SPEC):
    vals = [get(cfg, "all", "c32", "output_tok_per_s") / get("ar", "all", "c32", "output_tok_per_s"),
            get(cfg, "all", "c64", "output_tok_per_s") / get("ar", "all", "c64", "output_tok_per_s"),
            get(cfg, "humaneval", "c8", "output_tok_per_s") / get("ar", "humaneval", "c8", "output_tok_per_s"),
            get(cfg, "humaneval", "c32", "output_tok_per_s") / get("ar", "humaneval", "c32", "output_tok_per_s")]
    ax.bar([xi + (i - 1) * w for xi in range(4)], vals, w * 0.92, color=COLORS[cfg], label=label)
ax.axhline(1, color="#52514e", lw=0.8, ls=":"); ax.set_xticks(range(4)); ax.set_xticklabels(["Spec-Bench\nconc 32", "Spec-Bench\nconc 64", "HumanEval\nconc 8", "HumanEval\nconc 32"])
ax.set_ylabel("Output throughput relative to AR"); ax.set_title("Speedup shrinks with concurrency", loc="left"); ax.grid(axis="y", lw=0.6); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_speedup_vs_concurrency.png", dpi=160); plt.close(fig)
print("figures ->", FIG)

# Markdown tables to stdout
def md(title, hdr, lines): print(f"\n### {title}\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr)); [print("| " + " | ".join(l) + " |") for l in lines]
md("ShareGPT: output tok/s by request rate", ["config"] + [f"{r} req/s" for r in RATES],
   [[label] + [f'{get(cfg,"sharegpt",f"rate{r}","output_tok_per_s"):.0f}' for r in RATES] for cfg, label in CFGS])
md("ShareGPT: P99 TPOT (ms) by request rate", ["config"] + [f"{r} req/s" for r in RATES],
   [[label] + [f'{get(cfg,"sharegpt",f"rate{r}","tpot_p99_ms"):.1f}' for r in RATES] for cfg, label in CFGS])
md("ShareGPT: acceptance length by request rate", ["config"] + [f"{r} req/s" for r in RATES],
   [[label] + [f'{get(cfg,"sharegpt",f"rate{r}","accept_len"):.2f}' for r in RATES] for cfg, label in SPEC])
md("Per task, concurrency 8: output tok/s (acceptance length)", ["config"] + [n for _, n in TASKS],
   [[label] + [f'{get(cfg,t,"c8","output_tok_per_s"):.0f}' + (f' ({get(cfg,t,"c8","accept_len"):.2f})' if cfg != "ar" else "") for t, _ in TASKS] for cfg, label in CFGS])
md("Spec-Bench all 480 prompts: output tok/s at concurrency 32 / 64", ["config", "c32", "c64", "c32 P99 TPOT", "c64 P99 TPOT"],
   [[label, f'{get(cfg,"all","c32","output_tok_per_s"):.0f}', f'{get(cfg,"all","c64","output_tok_per_s"):.0f}', f'{get(cfg,"all","c32","tpot_p99_ms"):.1f}', f'{get(cfg,"all","c64","tpot_p99_ms"):.1f}'] for cfg, label in CFGS])
