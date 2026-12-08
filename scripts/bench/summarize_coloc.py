#!/usr/bin/env python
"""Summarize single-engine colocated baselines written by run_coloc_generic.sh.

Prints output tokens/s of every configuration of a suite on the three closed-loop workloads
(8 concurrent on the MT-Bench prompts, 32 and 64 concurrent on all Spec-Bench prompts) and the ratio to the
AR run of the same suite. This is how the 14B and 32B rows of the single-engine table were obtained.
Usage: summarize_coloc.py [suite, default "qwen14"] [name of the AR run, default "ar"]
       (reads results/baseline_<suite>/<run>/*.json)
"""
import json, os, sys

REPO = os.environ.get("SPECDEC_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
suite = sys.argv[1] if len(sys.argv) > 1 else "qwen14"
ar = sys.argv[2] if len(sys.argv) > 2 else "ar"
root = f"{REPO}/results/baseline_{suite}"
W = [("specbench_mt_bench_c8", "8 concurrent"), ("specbench_all_c32", "32 concurrent"), ("specbench_all_c64", "64 concurrent")]


def tput(run, w):
    p = f"{root}/{run}/{w}.json"
    return json.load(open(p))["output_throughput"] if os.path.exists(p) else None


runs = sorted(d for d in os.listdir(root) if os.path.isdir(f"{root}/{d}"))
print(f"{'run':22s}" + "".join(f"{label:>24s}" for _, label in W))
for r in runs:
    cells = []
    for w, _ in W:
        v, base = tput(r, w), tput(ar, w)
        cells.append(f"{'missing':>24s}" if v is None else f"{v:10.0f} tok/s" + (f"  {v / base:5.2f}x" if base and r != ar else "        "))
    print(f"{r:22s}" + "".join(cells))
