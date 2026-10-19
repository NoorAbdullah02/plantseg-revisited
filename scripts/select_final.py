#!/usr/bin/env python
"""Rank every VAL evaluation by the pre-declared rule score = (mIoU + mAcc) / 2 (docs/research_log.md, 2026-10-18).

Reads results/eval/*/metrics.json (split == val), including the extra fusion summaries, and writes
results/tables/val_ranking.csv. Single models and ensembles are ranked separately. Test results are never read.
"""
import glob
import json
import os

import pandas as pd

rows = []
for f in glob.glob("results/eval/*/metrics.json"):
    r = json.load(open(f))
    if r.get("split") != "val" or "_pipeline_test" in f:
        continue
    ck = r.get("ckpts") or [r["ckpt"]]
    base = dict(eval_dir=os.path.basename(os.path.dirname(f)), n_models=len(ck),
                runs="+".join(os.path.basename(os.path.dirname(c)) + ":" + os.path.basename(c)[5:-4] for c in ck),
                ext_cls=bool(r.get("ext_cls")), flip=r.get("flip"), ms=len(r.get("scales") or [1]) > 1,
                short_side=r.get("short_side"), prior_t=r.get("prior_t", 0), latency_ms=r.get("latency_ms_mean"),
                params_M=r.get("n_params_M"))
    fus = {r["fusion"]: dict(mIoU=r["mIoU"], mAcc=r["mAcc"])}
    fus.update(r.get("fusion_summary") or {})
    for name, m in fus.items():
        rows.append(dict(base, fusion=name, mIoU=100 * m["mIoU"], mAcc=100 * m["mAcc"]))
df = pd.DataFrame(rows)
df["score"] = (df.mIoU + df.mAcc) / 2
df["beats_both_published"] = (df.mIoU > 46.24) & (df.mAcc > 59.97)
df = df.sort_values("score", ascending=False).drop_duplicates(["runs", "ext_cls", "flip", "ms", "short_side", "prior_t", "fusion"])
os.makedirs("results/tables", exist_ok=True)
df.to_csv("results/tables/val_ranking.csv", index=False)
cols = ["runs", "fusion", "ext_cls", "flip", "ms", "short_side", "prior_t", "mIoU", "mAcc", "score", "latency_ms"]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print("== single models (top 12)"); print(df[df.n_models == 1][cols].head(12).round(2).to_string(index=False))
if (df.n_models > 1).any():
    print("== ensembles (top 6)"); print(df[df.n_models > 1][cols].head(6).round(2).to_string(index=False))
