#!/usr/bin/env python
"""Collect locked test results into tables (results/tables/*.csv) — run only after scripts/chain_final.sh."""
import glob
import json
import os

import numpy as np
import pandas as pd

os.makedirs("results/tables", exist_ok=True)
rows = []
for f in sorted(glob.glob("results/final/test/*/metrics.json")):
    r = json.load(open(f)); name = os.path.basename(os.path.dirname(f))
    run, mode = name.rsplit("_", 1)
    fs = r.get("fusion_summary", {})
    rows.append(dict(run=run, mode=mode, mIoU=100 * r["mIoU"], mAcc=100 * r["mAcc"],
                     dedup_mIoU=100 * r.get("dedup_mIoU", np.nan), dedup_mAcc=100 * r.get("dedup_mAcc", np.nan),
                     none_mIoU=100 * fs.get("none", {}).get("mIoU", np.nan), none_mAcc=100 * fs.get("none", {}).get("mAcc", np.nan),
                     mDice=100 * r["mDice"], aAcc=100 * r["aAcc"], mBF1=100 * r.get("mBF1", np.nan),
                     mIoU_rare=100 * r["mIoU_rare"], mAcc_rare=100 * r["mAcc_rare"],
                     lesion_recall_tiny=r.get("lesion_recall_tiny"), lesion_recall_small=r.get("lesion_recall_small"),
                     lesion_recall_medium=r.get("lesion_recall_medium"), lesion_recall_large=r.get("lesion_recall_large"),
                     latency_ms=r["latency_ms_mean"], params_M=r["n_params_M"], peak_mem_gb=r["peak_mem_gb"]))
t = pd.DataFrame(rows)
t.to_csv("results/tables/test_all_runs.csv", index=False)
t["family"] = t.run.str.replace(r"(_s0|_seed\d)$", "", regex=True)
agg = t.groupby(["family", "mode"]).agg(n_seeds=("mIoU", "size"), mIoU_mean=("mIoU", "mean"), mIoU_std=("mIoU", "std"),
                                        mAcc_mean=("mAcc", "mean"), mAcc_std=("mAcc", "std")).reset_index()
from scipy import stats
for m in ("mIoU", "mAcc"):
    tq = agg.n_seeds.map(lambda n: stats.t.ppf(0.975, n - 1) if n > 1 else np.nan)
    agg[f"{m}_ci95_halfwidth"] = tq * agg[f"{m}_std"] / np.sqrt(agg.n_seeds)
agg["published_ConvNeXt-L"] = "46.24 / 59.97"
agg.to_csv("results/tables/test_seed_summary.csv", index=False)
pd.set_option("display.width", 250)
print(t[["run", "mode", "mIoU", "mAcc", "dedup_mIoU", "dedup_mAcc", "mIoU_rare", "mAcc_rare", "latency_ms"]].round(2).to_string(index=False))
print(agg.round(2).to_string(index=False))
rob = []
for f in sorted(glob.glob("results/final/robust/*/metrics.json")):
    r = json.load(open(f))
    rob.append(dict(run=os.path.basename(os.path.dirname(f)).split("__")[0], corruption=r["corruption"], severity=r["severity"],
                    mIoU=100 * r["mIoU"], mAcc=100 * r["mAcc"]))
if rob:
    rb = pd.DataFrame(rob); rb.to_csv("results/tables/test_robustness.csv", index=False)
    print(rb.pivot_table(index=["corruption", "severity"], columns="run", values="mIoU").round(2).to_string())
