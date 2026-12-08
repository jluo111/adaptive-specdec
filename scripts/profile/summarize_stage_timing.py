#!/usr/bin/env python
"""4a/4b: stage cost model from stage_timing/*.json.
t_spec(B,L,k) = k * t_draft1B(B,L) + t_verify(B,L,k+1) + overhead  ->  verify+overhead = t_spec - k * t_1B.
Effective throughput per sequence = tokens committed per round / round time."""
import json, os, csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
R = f"{REPO}/results/profiling/stage_timing"; FIG = f"{REPO}/results/profiling/figs"; os.makedirs(FIG, exist_ok=True)
C = {"ar8b": "#2a78d6", "spec_k1": "#e87ba4", "spec_k3": "#eb6834", "spec_k5": "#1baf7a", "ar1b": "#6250d6"}
LBL = {"ar8b": "AR 8B (1 tok/step)", "ar1b": "AR 1B draft alone", "spec_k1": "Spec k=1", "spec_k3": "Spec k=3", "spec_k5": "Spec k=5"}
D = {e: {(r["B"], r["L"]): r for r in json.load(open(f"{R}/{e}.json"))} for e in C if os.path.exists(f"{R}/{e}.json")}
_missing = [e for e in ("ar8b", "ar1b") if e not in D]
if _missing:
    raise SystemExit(f"summarize_stage_timing.py needs results/profiling/stage_timing/<engine>.json for {_missing}.\n"
                     "Run the five engines first: bash scripts/profile/launch_stage_timing.sh <five GPU ids>, or one after another: "
                     "python scripts/profile/stage_timing.py --engine <ar8b|ar1b|spec_k1|spec_k3|spec_k5>")
keys = sorted(D["ar8b"]); rows = []
for (B, L) in keys:
    t8, t1 = D["ar8b"][(B, L)]["step_ms"], D["ar1b"][(B, L)]["step_ms"]
    row = dict(B=B, L=L, t_ar8b_ms=round(t8, 2), t_ar1b_ms=round(t1, 2), ar8b_tok_per_s=round(D["ar8b"][(B, L)]["out_tok_per_s"], 0))
    for k in (1, 3, 5):
        e = f"spec_k{k}"
        if e not in D or (B, L) not in D[e]: continue
        s = D[e][(B, L)]; ts = s["step_ms"]; tpr = s["tokens_per_step_per_seq"]
        row.update({f"k{k}_round_ms": round(ts, 2), f"k{k}_draft_ms": round(k * t1, 2), f"k{k}_verify_plus_ovh_ms": round(ts - k * t1, 2),
                    f"k{k}_tok_per_round": round(tpr, 2), f"k{k}_tok_per_s": round(s["out_tok_per_s"], 0),
                    f"k{k}_speedup_vs_ar": round(s["out_tok_per_s"] / D["ar8b"][(B, L)]["out_tok_per_s"], 2),
                    f"k{k}_draft_share": round(k * t1 / ts, 2)})
    rows.append(row)
cols = sorted({c for r in rows for c in r}, key=lambda c: (c not in ("B", "L"), c))
with open(f"{R}/stage_cost_model.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(f"-> {R}/stage_cost_model.csv ({len(rows)} rows)")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e5e1", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
Ls = sorted({L for _, L in keys})
# Fig A: step/round time vs B per L
fig, axes = plt.subplots(1, len(Ls), figsize=(4.4 * len(Ls), 3.8), sharey=True)
for ax, L in zip(axes, Ls):
    for e in ("ar8b", "ar1b", "spec_k1", "spec_k3", "spec_k5"):
        if e not in D: continue
        pts = [(B, D[e][(B, L)]["step_ms"]) for B in sorted({b for b, l in keys if l == L}) if (B, L) in D[e]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[e], label=LBL[e], lw=2, ms=5)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16, 64]); ax.set_xticklabels([1, 4, 16, 64]); ax.set_xlabel("Batch size B"); ax.set_title(f"Prompt length L = {L}", loc="left"); ax.grid(axis="y", lw=0.6)
axes[0].set_ylabel("Time per decode step / spec round (ms)"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/figA_step_time_vs_batch.png", dpi=160); plt.close(fig)
# Fig B: decomposition for k=3 (draft vs verify+overhead) and speedup vs B, L=1024
L0 = 1024 if 1024 in Ls else Ls[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
Bs = [B for B, L in keys if L == L0 and (B, L) in D.get("spec_k3", {})]
dr = [3 * D["ar1b"][(B, L0)]["step_ms"] for B in Bs]; ve = [D["spec_k3"][(B, L0)]["step_ms"] - d for B, d in zip(Bs, dr)]; ar = [D["ar8b"][(B, L0)]["step_ms"] for B in Bs]
x = range(len(Bs)); w = 0.38
axes[0].bar([i - w / 2 for i in x], ar, w * 0.95, color=C["ar8b"], label="AR 8B step")
axes[0].bar([i + w / 2 for i in x], dr, w * 0.95, color=C["ar1b"], label="Spec k=3: draft (3 x 1B step)")
axes[0].bar([i + w / 2 for i in x], ve, w * 0.95, bottom=dr, color=C["spec_k3"], label="Spec k=3: verify + overhead")
axes[0].set_xticks(list(x)); axes[0].set_xticklabels(Bs); axes[0].set_xlabel("Batch size B"); axes[0].set_ylabel("ms per round"); axes[0].set_title(f"Where a round goes (L={L0})", loc="left"); axes[0].legend(frameon=False, fontsize=8); axes[0].grid(axis="y", lw=0.6)
for k in (1, 3, 5):
    e = f"spec_k{k}"
    if e not in D: continue
    axes[1].plot(Bs, [D[e][(B, L0)]["out_tok_per_s"] / D["ar8b"][(B, L0)]["out_tok_per_s"] for B in Bs], "-o", color=C[e], label=LBL[e], lw=2, ms=5)
axes[1].axhline(1, color="#52514e", lw=0.8, ls=":"); axes[1].set_xscale("log", base=2); axes[1].set_xticks(Bs); axes[1].set_xticklabels(Bs); axes[1].set_xlabel("Batch size B"); axes[1].set_ylabel("Throughput relative to AR 8B"); axes[1].set_title(f"Spec speedup vs batch (L={L0})", loc="left"); axes[1].legend(frameon=False, fontsize=8); axes[1].grid(axis="y", lw=0.6)
fig.tight_layout(); fig.savefig(f"{FIG}/figB_round_decomposition.png", dpi=160); plt.close(fig)
print("figs ->", FIG)
hdr = ["B", "L", "AR8B ms", "1B ms", "k3 round ms", "k3 draft ms", "k3 verify+ovh ms", "k3 tok/round", "k3 speedup", "k5 speedup"]
print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
for r in rows: print(f'| {r["B"]} | {r["L"]} | {r["t_ar8b_ms"]} | {r["t_ar1b_ms"]} | {r.get("k3_round_ms","")} | {r.get("k3_draft_ms","")} | {r.get("k3_verify_plus_ovh_ms","")} | {r.get("k3_tok_per_round","")} | {r.get("k3_speedup_vs_ar","")} | {r.get("k5_speedup_vs_ar","")} |')
