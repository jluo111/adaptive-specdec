#!/usr/bin/env python
"""Side-by-side: AR, colocated SD k=3, and disaggregated runs. Usage: compare_disagg.py <tag> [<tag> ...]"""
import json, re, sys, os
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
R = f"{REPO}/results"
def al(d, n):
    def tot(f):
        s = {}
        for l in open(f):
            m = re.match(r'(vllm:spec_decode_num_\w+_total)(\{[^}]*\})? ([\d.e+]+)', l)
            if m and "per_pos" not in m.group(1): s[m.group(1)] = s.get(m.group(1), 0) + float(m.group(3))
        return s
    try: a, b = tot(f"{d}/{n}.metrics_after.txt"), tot(f"{d}/{n}.metrics_before.txt")
    except FileNotFoundError: return float("nan")
    k = "vllm:spec_decode_num_drafts_total"; nd = a.get(k, 0) - b.get(k, 0); k2 = "vllm:spec_decode_num_accepted_tokens_total"
    return 1 + (a[k2] - b[k2]) / nd if nd else float("nan")
cols = [("AR", f"{R}/baseline/ar"), ("coloc", f"{R}/baseline/draft_k3")] + [(t, f"{R}/disagg/{t}/bench") for t in sys.argv[1:]]
names = ["sharegpt_rate1", "sharegpt_rate4", "sharegpt_rate8", "sharegpt_rate16", "sharegpt_rate32", "specbench_mt_bench_c8", "specbench_all_c32", "specbench_all_c64"]
for title, key, fmt in [("output tok/s", "output_throughput", "{:8.0f}"), ("P50 TPOT ms", "median_tpot_ms", "{:8.1f}"), ("P99 TPOT ms", "p99_tpot_ms", "{:8.1f}"), ("P50 TTFT ms", "median_ttft_ms", "{:8.0f}"), ("P99 E2E s", "p99_e2el_ms", "{:8.1f}")]:
    print(f"\n## {title}\n{'run':24}" + "".join(f"{c:>9}" for c, _ in cols))
    for n in names:
        row = f"{n:24}"
        for c, d in cols:
            p = f"{d}/{n}.json"
            v = json.load(open(p))[key] if os.path.exists(p) else float("nan")
            row += " " + fmt.format(v / 1000 if key == "p99_e2el_ms" else v)
        print(row)
print(f"\n## acceptance length (tokens per drafted round)\n{'run':24}" + "".join(f"{c:>9}" for c, _ in cols[1:]))
for n in names: print(f"{n:24}" + "".join(f" {al(d, n):8.2f}" for _, d in cols[1:]))
