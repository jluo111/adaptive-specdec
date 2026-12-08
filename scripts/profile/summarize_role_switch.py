#!/usr/bin/env python
"""Summarize scripts/profile/role_switch_latency.sh.

For every switch of the verifier's drafter list (toggles.jsonl) find, in the plug-in's per-step log:
  off -> the last decode step that still went through the drafting path (after it, steps are plain AR);
  on  -> the first decode step that saw the new drafter list, and the first step that used drafts.
Usage: summarize_role_switch.py <run directory> <verifier gpu id>
"""
import json, sys
import numpy as np

d, gv = sys.argv[1], sys.argv[2]
tog = [json.loads(l) for l in open(f"{d}/toggles.jsonl")]
steps = [json.loads(l) for l in open(f"{d}/proposer_gpu{gv}.jsonl")]
steps = [s for s in steps if "propose_ms" in s]          # per-step lines (the others are drafter calls)
t = np.array([s["t"] for s in steps]); hit = np.array([s["hit"] for s in steps])
off, seen, used = [], [], []
for i, g in enumerate(tog):
    t0 = g["t"]; t1 = tog[i + 1]["t"] if i + 1 < len(tog) else t0 + 10
    m = (t > t0) & (t < t1)
    if g["on"]:
        if m.any(): seen.append(t[m][0] - t0)
        if (m & (hit > 0)).any(): used.append(t[m & (hit > 0)][0] - t0)
    else:
        off.append((t[m][-1] - t0) if m.any() else 0.0)   # no drafting step at all after the switch: picked up at once


def line(name, v):
    v = np.array(v) * 1e3
    return f"{name:46s} n={len(v):2d}  median {np.median(v):5.0f} ms  mean {v.mean():5.0f} ms  max {v.max():5.0f} ms"


gap = np.diff(t); gap = gap[gap < 1.0]
print(f"decode steps logged: {len(steps)}; median time between drafting steps {np.median(gap) * 1e3:.0f} ms")
print(line("drafter removed -> last step with drafting", off))
print(line("drafter added   -> first step that sees it", seen))
print(line("drafter added   -> first step that uses drafts", used))
