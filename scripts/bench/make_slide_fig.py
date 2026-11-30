#!/usr/bin/env python
"""Figure for the 3-slide status deck: output throughput of each configuration relative to stock vLLM AR,
Qwen3-14B + 0.6B drafter, 4 GPUs, phased closed-loop test (32 -> 256 -> 32 concurrent).
Numbers are from docs/results_summary.md: section 4.2 (baselines, single runs) and section 9n (adaptive, mean of 3 runs)."""
import matplotlib
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# output tok/s: (low phase 1, high phase, low phase 3, whole run)
AR = (896, 4887, 896, 1914)
CFG = [("Static 3V+1D", (957, 3741, 960, 1858),   "#d6d5ce"),
       ("Static 2V+2D", (1043, 2122, 1043, 1560), "#b0afa8"),
       ("Routing-only", (956, 3823, 961, 1870),   "#84837d"),
       ("Ours",         (1032, 4433, 1027, 2059), "#3333b3")]     # beamer's default structure blue
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

def rel(v):   # % versus stock AR for: low (mean of the two low phases), high, whole run
    return [((v[0] + v[2]) / (AR[0] + AR[2]) - 1) * 100, (v[1] / AR[1] - 1) * 100, (v[3] / AR[3] - 1) * 100]

names = [f.name for f in font_manager.fontManager.ttflist]
plt.rcParams.update({"font.family": "Liberation Sans" if "Liberation Sans" in names else "DejaVu Sans", "font.size": 8.5,
                     "pdf.fonttype": 42, "axes.unicode_minus": True})
fig, ax = plt.subplots(figsize=(3.35, 2.36))          # true size on the slide: about 8.5 cm wide
w, gap = 0.19, 0.012
for j, (name, v, col) in enumerate(CFG):
    r = rel(v); xs = [g + (j - 1.5) * (w + gap) for g in range(3)]
    ax.bar(xs, r, width=w, color=col, label=name, linewidth=0, zorder=3)
    if name == "Ours":                                 # only our bars carry a value
        for g, (x, y) in enumerate(zip(xs, r)):
            txt = (f"{y:+.1f}%" if g == 2 else f"{y:+.0f}%").replace("-", "−")
            ax.text(x, y + (2.0 if y >= 0 else -2.0), txt, ha="center", va="bottom" if y >= 0 else "top",
                    fontsize=9, fontweight="bold", color=INK, zorder=4)
ax.axhline(0, color=INK2, linewidth=0.8, zorder=2)
ax.set_xticks(range(3)); ax.set_xticklabels(["Low load", "High load", "Whole run"], color=INK)
ax.get_xticklabels()[2].set_fontweight("bold")      # the group the reader should look at
ax.set_ylim(-62, 30); ax.set_yticks([-60, -40, -20, 0, 20]); ax.set_yticklabels(["−60%", "−40%", "−20%", "0", "+20%"], color=MUTED)
ax.set_ylabel("Throughput vs. stock AR", color=INK2, labelpad=2)
ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left", "bottom"): ax.spines[s].set_visible(False)
ax.tick_params(axis="both", length=0); ax.set_xlim(-0.5, 2.5)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=8, handlelength=0.9, handleheight=0.9,
          labelspacing=0.3, labelcolor=INK, borderaxespad=0.2)
fig.tight_layout(pad=0.25)
out = f"{REPO}/docs/figs/phased_14b_vs_ar"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=220)
for name, v, _ in CFG: print(name, [round(x, 1) for x in rel(v)])
