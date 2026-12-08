#!/usr/bin/env python
"""Part B step 10a: precompute TRAIN-split pseudo-labels from the existing 3-seed A1 ensemble, for the
distillation run (configs/full/A1_distill.yaml). Inference only, single-scale, no flip (cheap: ~3x a single-model
single-scale pass over train, not the full 12-view TTA used for the locked test evaluation). Writes one uint8 PNG
per train image, same pixel convention as the real masks (0=background, 1..115=disease), so the distillation
training pipeline can load and augment it exactly like a second ground-truth mask.

Train split only -- this never touches val or test, so it cannot leak into model selection or the locked test score.

python scripts/generate_ensemble_pseudolabels.py --out data/pseudolabels/ensemble_train
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.datasets.plantseg import PlantSegEval, build_manifest
from src.evaluation.inference import predict_labels, predict_lowres
from src.trainers.train import build_model

CKPTS = [
    "checkpoints/A1_clshead_s0/best_single_mAcc.pth",
    "checkpoints/A1_clshead_seed1/best_single_mAcc.pth",
    "checkpoints/A1_clshead_seed2/best_single_mAcc.pth",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pseudolabels/ensemble_train")
    ap.add_argument("--ckpts", nargs="+", default=CKPTS)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    models, scale = [], None
    for p in a.ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if scale is None:
            scale = tuple(cfg["data"]["scale"])
        m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}).to(
            memory_format=torch.channels_last).cuda().eval()
        m.load_state_dict(ck["model"])
        models.append(m)
    print(f"loaded {len(models)} teacher checkpoints, eval scale={scale}")

    man = build_manifest(cfg["data_root"], "train")
    if a.limit:
        man = man.head(a.limit)
    dl = DataLoader(PlantSegEval(man, scale), 1, num_workers=6, pin_memory=True)

    done = 0
    with torch.no_grad():
        for x, y, stem in dl:
            out_path = os.path.join(a.out, f"{stem[0]}.png")
            if os.path.exists(out_path):
                done += 1
                continue
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            seg_sum, cls_sum, n_cls = 0.0, {}, 0
            for m in models:
                p, ip = predict_lowres(m, x, flip=False, amp_dtype=torch.bfloat16, scales=(1.0,))
                seg_sum = seg_sum + p
                if ip:
                    for k, v in ip.items():
                        cls_sum[k] = cls_sum.get(k, 0) + v
                    n_cls += 1
            probs = seg_sum / len(models)
            cls_probs = {k: v / n_cls for k, v in cls_sum.items()} if n_cls else None
            label = predict_labels(probs, cls_probs, y.shape[-2:], modes=("single",))["single"]
            Image.fromarray(label.byte().cpu().numpy()).save(out_path)
            done += 1
            if done % 200 == 0:
                print(f"{done}/{len(man)}")
    print(f"done: {done}/{len(man)} pseudo-labels written to {a.out}")


if __name__ == "__main__":
    main()
