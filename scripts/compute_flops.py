#!/usr/bin/env python
"""FLOPs (multiply-adds x2, torch FlopCounterMode) and params for each final model config at 512x512, on CPU."""
import json
import os

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

from src.trainers.train import DEFAULTS, build_model, deep_update
import copy

rows = []
for name in ["A0_baseline", "A1_clshead", "A3_sizeweight", "A5_clshead_sizeweight", "pilot_convnext_base_fb_in22k"]:
    path = f"configs/full/{name}.yaml" if os.path.exists(f"configs/full/{name}.yaml") else f"configs/pilot/{name.replace('pilot_', 'pilot_')}.yaml"
    cfg = deep_update(copy.deepcopy(DEFAULTS), yaml.safe_load(open(path)))
    cfg["model"]["pretrained"] = False; cfg["model"]["grad_ckpt"] = False
    m = build_model(cfg).eval()
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    rows.append(dict(model=name, backbone=cfg["model"]["backbone"], params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
                     GFLOPs_512=round(fc.get_total_flops() / 1e9, 1)))
    print(rows[-1], flush=True)
os.makedirs("results/tables", exist_ok=True)
json.dump(rows, open("results/tables/flops.json", "w"), indent=2)
