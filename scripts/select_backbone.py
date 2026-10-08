#!/usr/bin/env python
"""Pre-declared, VAL-only backbone selection after the Phase-C pilots, then writes the full-schedule configs.

Rule (fixed before seeing any pilot result, see docs/research_log.md):
  score = (val mIoU + val mAcc) / 2 at the FINAL pilot iteration, fusion 'none' (plain model, no post-processing).
  Ties (< 0.1 pt) -> fewer parameters.
Writes configs/full/A*.yaml using the selected backbone and records the decision in results/baselines/backbone_selection.json.
"""
import glob
import json
import os

import yaml

runs = []
for d in sorted(glob.glob("experiments/pilot_*_s0")):
    s = os.path.join(d, "summary.json")
    if not os.path.exists(s):
        print("skip (not finished):", d)
        continue
    h = json.load(open(s))["history"][-1]
    cfg = yaml.safe_load(open(os.path.join(d, "config.yaml")))
    info = json.load(open(os.path.join(d, "run_info.json")))
    runs.append(dict(run=os.path.basename(d), backbone=cfg["model"]["backbone"], vit_indices=cfg["model"]["vit_indices"],
                     grad_ckpt=cfg["model"]["grad_ckpt"], params=info["n_params"], iter=h["iter"],
                     mIoU=h["none"]["mIoU"], mAcc=h["none"]["mAcc"], single_mIoU=h.get("single", {}).get("mIoU"),
                     single_mAcc=h.get("single", {}).get("mAcc"), score=(h["none"]["mIoU"] + h["none"]["mAcc"]) / 2))
if not runs:
    raise SystemExit("no finished pilots")
runs.sort(key=lambda r: (-round(r["score"], 3), r["params"]))
best = runs[0]
os.makedirs("results/baselines", exist_ok=True)
json.dump(dict(rule="(mIoU+mAcc)/2 on val, final pilot iter, fusion none", ranking=runs, selected=best),
          open("results/baselines/backbone_selection.json", "w"), indent=2)
print(json.dumps(runs, indent=1))

base = dict(model=dict(backbone=best["backbone"], grad_ckpt=True, vit_indices=best["vit_indices"]),
            train=dict(batch=4, accum=2, val_interval=2000, val_fusion=["none", "single"]),
            sched=dict(iters=40000, warmup=1500))
exps = {
    # A0: baseline (official-style recipe, CE + aux)
    "A0_baseline": {},
    # H1: image-level disease head (single-disease prior); fusion rules compared on val
    "A1_clshead": dict(model=dict(cls_head=True), loss=dict(cls_w=0.4),
                       train=dict(val_fusion=["none", "single", "cls", "cls+pix"])),
    # H2: frequency-aware learning via logit adjustment (tau=1, train-pixel prior)
    "A2_logitadj": dict(loss=dict(logit_adjust_tau=1.0)),
}
os.makedirs("configs/full", exist_ok=True)
for name, over in exps.items():
    c = json.loads(json.dumps(base))
    for k, v in over.items():
        c.setdefault(k, {}).update(v)
    yaml.safe_dump(c, open(f"configs/full/{name}.yaml", "w"), sort_keys=False)
    print("wrote", f"configs/full/{name}.yaml")
