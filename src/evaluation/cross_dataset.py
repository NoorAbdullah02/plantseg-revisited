#!/usr/bin/env python
"""Zero-shot cross-dataset BINARY lesion evaluation (secondary task; never mixed with the 116-class benchmark).

A PlantSeg-trained model is applied unchanged; its prediction is collapsed to lesion (any disease class) vs background
and compared with the external dataset's binary lesion mask. Datasets:
  riceseg : RiceSeg-5932 masks (Mendeley 92jc6w6mcy, CC BY 4.0) + Sethy 2020 images (Mendeley fwcj7stb8r, CC BY 4.0);
            JPEG masks -> lesion = value >= 128.
Also reports how often the predicted PlantSeg disease is a rice disease (rice blast / rice sheath blight), as a
plausibility check of the disease head on an out-of-distribution crop.

python -m src.evaluation.cross_dataset --ckpt <ckpt> --dataset riceseg --out results/final/cross/<name>
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.datasets.plantseg import load_image, normalize, rescale_keep_ratio, resize_pair
from src.evaluation.inference import predict_labels, predict_lowres
from src.metrics.boundary import BoundaryAccumulator
from src.trainers.train import build_model

ROOTS = {"riceseg": "/Research/PlantSeg/external/riceseg"}


def riceseg_pairs(root):
    imgs = {os.path.splitext(f)[0]: os.path.join(d, f) for d, _, fs in os.walk(f"{root}/images_raw") for f in fs}
    msks = {os.path.splitext(f)[0]: os.path.join(d, f) for d, _, fs in os.walk(f"{root}/masks_raw") for f in fs}
    keys = sorted(set(imgs) & set(msks))
    return pd.DataFrame(dict(stem=keys, img=[imgs[k] for k in keys], mask=[msks[k] for k in keys],
                             group=[os.path.basename(os.path.dirname(imgs[k])) for k in keys]))


class BinDS(Dataset):
    def __init__(self, df, scale=(2048, 512)):
        self.df, self.scale = df.reset_index(drop=True), scale

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = load_image(r.img)
        m = (np.asarray(Image.open(r["mask"]).convert("L")) >= 128).astype(np.int64)
        if img.shape[:2] != m.shape:
            raise RuntimeError(f"size mismatch {r.stem}")
        img, _ = resize_pair(img, None, rescale_keep_ratio(*m.shape, self.scale))
        return normalize(img), torch.from_numpy(m), r.stem, r.group


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", default="riceseg", choices=list(ROOTS))
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    ap.add_argument("--mem_fraction", type=float, default=None)
    a = ap.parse_args()
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]; cfg["model"]["pretrained"] = False
    model = build_model(cfg).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"]); model.eval()
    df = riceseg_pairs(ROOTS[a.dataset])
    if a.limit:
        df = df.sample(a.limit, random_state=0)
    dl = DataLoader(BinDS(df), 1, num_workers=6)
    names = pd.read_csv("results/audit/class_distribution.csv").name.values
    rice_ids = {i for i, n in enumerate(names) if n.startswith("rice")}
    tp = fp = fn = tn = 0
    per_img, rows = BoundaryAccumulator(2), []
    for x, y, stem, group in dl:
        x, y = x.cuda(), y[0].cuda()
        probs, cls = predict_lowres(model, x, flip=a.flip)
        pred = predict_labels(probs, cls, y.shape, ("single",))["single"]
        les = pred > 0
        g = y > 0
        tp += int((les & g).sum()); fp += int((les & ~g).sum()); fn += int((~les & g).sum()); tn += int((~les & ~g).sum())
        p_np, g_np = les.cpu().numpy().astype(np.int64), g.cpu().numpy().astype(np.int64)
        per_img.update(p_np, g_np)
        lab = pred[les]
        top = int(lab.mode().values) if lab.numel() else 0
        inter, union = int((les & g).sum()), int((les | g).sum())
        rows.append(dict(stem=stem[0], group=group[0], iou=inter / union if union else 1.0,
                         pred_disease=names[top] if top else "none", pred_is_rice=top in rice_ids))
    b = per_img.compute()
    pi = pd.DataFrame(rows)
    res = dict(dataset=a.dataset, ckpt=a.ckpt, n_images=len(df), flip=a.flip,
               lesion_IoU=tp / max(tp + fp + fn, 1), lesion_Dice=2 * tp / max(2 * tp + fp + fn, 1),
               precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
               background_IoU=tn / max(tn + fp + fn, 1), lesion_BF1=float(b["BF1"][1]),
               mean_image_IoU=float(pi.iou.mean()), frac_pred_rice_disease=float(pi.pred_is_rice.mean()),
               per_group_IoU=pi.groupby("group").iou.mean().round(4).to_dict())
    os.makedirs(a.out, exist_ok=True)
    pi.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
