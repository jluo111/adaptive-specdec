#!/usr/bin/env python
"""Figure for docs/project_guide.pdf: arrival rate per minute of the two production traces as replayed
(8B, light load, 20 minutes). The values were read from the request logs of the stock-AR runs."""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = os.environ.get("SPECDEC_ROOT") or str(Path(__file__).resolve().parents[2])
AZURE = [8.33, 8.2, 9.55, 10.12, 9.27, 10.28, 9.55, 8.58, 8.32, 9.68, 7.8, 6.6, 6.63, 7.3, 7.05, 7.1, 7.12, 7.72, 5.68, 4.6]
BURST = [5.88, 6.15, 8.07, 6.45, 3.77, 2.5, 2.22, 5.02, 5.25, 8.17, 7.32, 6.3, 5.05, 4.25, 3.18, 4.45, 3.97, 3.87, 4.0, 4.12]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.2, 2.7)); x = range(1, 21)
for name, ys, col in (("Azure conversation trace", AZURE, "#2a78d6"), ("BurstGPT conversation trace", BURST, "#eb6834")):
    mean = sum(ys) / len(ys)
    ax.plot(x, ys, color=col, linewidth=2, marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1,
            label=f"{name}: {min(ys):.1f} to {max(ys):.1f}, mean {mean:.1f} requests/s", zorder=3)
    ax.axhline(mean, color=col, linewidth=0.8, alpha=0.45, zorder=2)
ax.set_ylim(0, 12); ax.set_yticks([0, 4, 8, 12]); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.5)
ax.set_xlabel("Minute of the replay", color=INK2); ax.set_ylabel("Arriving requests per second", color=INK2)
ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(length=0, colors=MUTED)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#c3c2b7")
ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK)
fig.tight_layout(pad=0.3); fig.savefig(f"{REPO}/docs/figs/arrival_rate.png", dpi=220); print("written")
