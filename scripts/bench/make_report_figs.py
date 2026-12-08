#!/usr/bin/env python
"""The two data figures of the final report.

  phased_14b.pdf  output throughput of each configuration relative to stock vLLM AR in the low/high/low test
                  (Qwen3-14B + Qwen3-0.6B, four GPUs). The numbers are those of the report's low/high/low table,
                  as printed by scripts/bench/final_tables.py.
  roles_14b.pdf   the controller's role decisions over one low/high/low run, read from the run's events.jsonl.

Usage: make_report_figs.py [output directory] [run directory]
FIG_WIDTH=<inches> sets the width of each figure (default 3.3, the width of one column of a two-column page).
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = os.environ.get("SPECDEC_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_default = f"{REPO}/report/final/figures" if os.path.isdir(f"{REPO}/report/final") else f"{REPO}/docs/figs"
outdir = sys.argv[1] if len(sys.argv) > 1 else _default
run = sys.argv[2] if len(sys.argv) > 2 else f"{REPO}/results/fleet/q14v34/bench_ph_adaptive_v34"
os.makedirs(outdir, exist_ok=True)

INK, INK2, MUTED, GRID, ACC = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#3333b3"
names = [f.name for f in font_manager.fontManager.ttflist]
W = float(os.environ.get("FIG_WIDTH", 3.3)); H = W * 2.2 / 3.3; FS = 7.5 if W >= 3.2 else 7.0
plt.rcParams.update({"font.family": "Liberation Sans" if "Liberation Sans" in names else "DejaVu Sans", "font.size": FS,
                     "pdf.fonttype": 42, "axes.unicode_minus": True})

# ---------------------------------------------------------------------------------------------------------------
# Figure: throughput relative to stock AR. Output tokens/s: (low phase 1, high phase, low phase 3, whole run).
AR = (896, 4887, 896, 1914)
CFG = [("Static 3V+1D", (957, 3741, 960, 1858),   "#d6d5ce"),
       ("Static 2V+2D", (1043, 2122, 1043, 1560), "#b0afa8"),
       ("Routing-only", (956, 3823, 961, 1870),   "#84837d"),
       ("Adaptive",     (1032, 4433, 1027, 2059), ACC)]            # mean of three runs


def rel(v):   # % versus stock AR for: low (the two low phases together), high, whole run
    return [((v[0] + v[2]) / (AR[0] + AR[2]) - 1) * 100, (v[1] / AR[1] - 1) * 100, (v[3] / AR[3] - 1) * 100]


fig, ax = plt.subplots(figsize=(W, H))
w, gap = 0.19, 0.012
for j, (name, v, col) in enumerate(CFG):
    r = rel(v); xs = [g + (j - 1.5) * (w + gap) for g in range(3)]
    ax.bar(xs, r, width=w, color=col, label=name, linewidth=0, zorder=3)
    if name == "Adaptive":                             # only the adaptive bars carry a value
        for g, (x, y) in enumerate(zip(xs, r)):
            txt = (f"{y:+.1f}%" if g == 2 else f"{y:+.0f}%").replace("-", "−")
            ax.text(x, y + (2.0 if y >= 0 else -2.0), txt, ha="center", va="bottom" if y >= 0 else "top",
                    fontsize=FS + 0.5, fontweight="bold", color=INK, zorder=4)
ax.axhline(0, color=INK2, linewidth=0.8, zorder=2)
ax.set_xticks(range(3)); ax.set_xticklabels(["Low phases", "High phase", "Whole run"], color=INK)
ax.set_ylim(-62, 30); ax.set_yticks([-60, -40, -20, 0, 20])
ax.set_yticklabels(["−60%", "−40%", "−20%", "0", "+20%"], color=MUTED)
ax.set_ylabel("Throughput vs. stock AR", color=INK2, labelpad=2)
ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left", "bottom"): ax.spines[s].set_visible(False)
ax.tick_params(axis="both", length=0); ax.set_xlim(-0.5, 2.5)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=FS - 0.5, handlelength=0.9, handleheight=0.9,
          labelspacing=0.3, labelcolor=INK, borderaxespad=0.2)
fig.tight_layout(pad=0.25)
fig.savefig(f"{outdir}/phased_14b.pdf"); fig.savefig(f"{outdir}/phased_14b.png", dpi=220); plt.close(fig)
for name, v, _ in CFG: print("%-13s low %+.1f%%  high %+.1f%%  whole %+.1f%%" % (name, *rel(v)))

# ---------------------------------------------------------------------------------------------------------------
# Figure: requests in flight and number of drafting GPUs over one run.
ev = [json.loads(l) for l in open(f"{run}/events.jsonl")]
tk = [e for e in ev if e["event"] == "tick"]; t0 = tk[0]["t"]
t = [(e["t"] - t0) / 60 for e in tk]
load = [sum(g["running"] + g["waiting"] for g in e["gpus"].values()) for e in tk]
nd = [sum(g["role"] == "D" for g in e["gpus"].values()) for e in tk]
fig, (a, b) = plt.subplots(2, 1, figsize=(W, H), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.18})
a.plot(t, load, color=INK2, linewidth=1.1); a.set_ylabel("Requests\nin flight", color=INK2)
a.set_ylim(0, 290); a.set_yticks([0, 128, 256])
b.step(t, nd, where="post", color=ACC, linewidth=1.6); b.set_ylabel("GPUs\ndrafting", color=INK2)
b.set_ylim(-0.25, 3.3); b.set_yticks([0, 1, 2, 3]); b.set_xlabel("Time (minutes)", color=INK2)
for ax in (a, b):
    ax.grid(axis="y", color=GRID, linewidth=0.5); ax.set_axisbelow(True); ax.tick_params(length=0, colors=MUTED)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
fig.align_ylabels([a, b]); fig.subplots_adjust(left=0.17 if W >= 3.2 else 0.2, right=0.985, top=0.97, bottom=0.17 if W >= 3.2 else 0.19)
fig.savefig(f"{outdir}/roles_14b.pdf"); fig.savefig(f"{outdir}/roles_14b.png", dpi=220); plt.close(fig)
moves = [e for e in ev if e["event"] == "roles" and e.get("why") != "init"]
print("run:", os.path.relpath(run, REPO), "| ticks", len(tk), "| %.1f min" % t[-1], "| role changes", len(moves),
      "| share of time by number of drafting GPUs:", {k: round(nd.count(k) / len(nd), 2) for k in sorted(set(nd))})
