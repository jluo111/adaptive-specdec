#!/usr/bin/env python
"""4d: reconfiguration cost table from results/profiling/reconfig_run2/log_gpu*.txt + standby burst analysis."""
import re, json, numpy as np, pandas as pd, os
# --- paths: relative to the repository root unless overridden by environment variables ---
import os as _os
from pathlib import Path as _Path
REPO = _os.environ.get("SPECDEC_ROOT") or str(_Path(__file__).resolve().parents[2])
MODELS_DIR = _os.environ.get("SPECDEC_MODELS") or f"{REPO}/models"
DATA_DIR = _os.environ.get("SPECDEC_DATA") or f"{REPO}/data"
R = f"{REPO}/results/profiling/reconfig_run2"
rows = []
for l in (ln for f in sorted(__import__("glob").glob(f"{R}/log_gpu*.txt")) for ln in open(f)):
    if "RESULT" not in l: continue
    kv = dict(re.findall(r"(\w+)=('[^']*'|\S+)", l.split("RESULT ")[1])); name = kv["name"]; cfg = name.rsplit("_t", 1)[0]
    ml = re.search(r"([\d.]+) GiB memory and ([\d.]+) seconds", kv["model_loading"])
    rows.append(dict(config=cfg, launch_to_health_s=float(kv["launch_to_health_s"]), weights_io_s=float(kv["weights_load_s"]), model_load_total_s=float(ml.group(2)), gpu_mem_gib=float(ml.group(1)),
                     graph_capture_s=float(kv["graph_capture_s"]), first_req_s=float(kv["first_req_s"]), second_req_s=float(kv["second_req_s"]), teardown_s=float(kv["teardown_s"])))
df = pd.DataFrame(rows); g = df.groupby("config").agg(["mean", "std", "count"]).round(2)
df.to_csv(f"{R}/reconfig_cost.csv", index=False)
cols = ["launch_to_health_s", "model_load_total_s", "graph_capture_s", "first_req_s", "teardown_s", "gpu_mem_gib"]
print("| config | n | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
for cfg, r in g.iterrows(): print(f"| {cfg} | {int(r[('launch_to_health_s','count')])} | " + " | ".join(f"{r[(c,'mean')]:.2f} ± {r[(c,'std')]:.2f}" for c in cols) + " |")
# standby burst: compare TTFT of the first requests after 2 min idle vs steady state
p = f"{R}/standby_burst.json"
if os.path.exists(p):
    d = json.load(open(p)); tt = np.array(d["ttfts"]) * 1000 if "ttfts" in d else None
    if tt is not None:
        print(f"\nstandby burst (idle 120 s then 8 req/s): TTFT ms first 5 = {np.round(tt[:5],0).tolist()}, requests 6-20 median = {np.median(tt[5:20]):.0f}, steady (last 100) median = {np.median(tt[-100:]):.0f}, p99 = {np.percentile(tt[-100:],99):.0f}")
