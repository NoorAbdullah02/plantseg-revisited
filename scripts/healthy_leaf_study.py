#!/usr/bin/env python
"""Part B step 7 (docs/SUBMISSION_READINESS.md): healthy-leaf false-positive study, zero-shot, no training.

Runs a trained checkpoint on healthy (disease-free) leaf images it has never seen -- PlantVillage's 12 healthy
classes whose host overlaps PlantSeg's own 34-host taxonomy (scripts/extract_healthy_leaves.py) -- and reports how
often the segmentation head hallucinates a lesion on a leaf that has none. This has no ground-truth mask to score
against (these images are healthy by definition), so the only possible metrics are over-triggering ones:
  * predicted lesion area (fraction of pixels the model calls diseased), overall and per host
  * fraction of images with >1% predicted lesion area (an arbitrary but interpretable "it noticed something" cutoff)
  * (for checkpoints with an image-level head) a selective-prediction / abstention curve: sort images by the
    classifier's own max probability and report the false-positive rate at each coverage level, i.e. does low
    classifier confidence predict an unreliable (over-triggering) prediction, and would abstaining on it help?

python scripts/healthy_leaf_study.py --ckpt checkpoints/A1_clshead_s0/best_single_mIoU.pth \
    --manifest data/external/plantvillage_healthy/manifest.csv --tag A1
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from src.datasets.plantseg import load_image, normalize, rescale_keep_ratio, resize_pair
from src.evaluation.inference import predict_lowres
from src.trainers.train import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="data/external/plantvillage_healthy/manifest.csv")
    ap.add_argument("--tag", required=True, help="short name for output files, e.g. A0 or A1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out_dir", default="results/tables")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(memory_format=torch.channels_last).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    scale = tuple(cfg["data"]["scale"])

    man = pd.read_csv(a.manifest)
    if a.limit:
        man = man.sample(n=a.limit, random_state=0).reset_index(drop=True)

    rows = []
    with torch.no_grad():
        for i, r in man.iterrows():
            img = load_image(r.img)
            img, _ = resize_pair(img, None, rescale_keep_ratio(*img.shape[:2], scale))
            x = normalize(img).unsqueeze(0).cuda(non_blocking=True)
            probs, img_probs = predict_lowres(model, x)
            lesion = probs[0].argmax(0) != 0
            lesion_frac = float(lesion.float().mean())
            row = dict(stem=r.stem, host=r.host, lesion_frac=lesion_frac)
            if img_probs and "cls" in img_probs:
                p = img_probs["cls"][0]
                row["cls_maxprob"] = float(p.max())
                row["cls_pred"] = int(p.argmax()) + 1
            rows.append(row)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(man)}")

    df = pd.DataFrame(rows)
    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(os.path.join(a.out_dir, f"healthy_leaf_per_image_{a.tag}.csv"), index=False)

    summary = dict(
        tag=a.tag, ckpt=a.ckpt, n_images=len(df),
        mean_lesion_frac=float(df.lesion_frac.mean()),
        median_lesion_frac=float(df.lesion_frac.median()),
        frac_images_over_1pct=float((df.lesion_frac > 0.01).mean()),
        frac_images_over_5pct=float((df.lesion_frac > 0.05).mean()),
        per_host=df.groupby("host").lesion_frac.agg(["mean", lambda s: float((s > 0.01).mean()), "count"])
                   .rename(columns={"<lambda_0>": "frac_over_1pct"}).reset_index().to_dict("records"),
    )

    if "cls_maxprob" in df.columns:
        order = df.sort_values("cls_maxprob", ascending=False).reset_index(drop=True)
        curve = []
        for cov in (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            k = max(1, int(round(cov * len(order))))
            sub = order.iloc[:k]
            curve.append(dict(coverage=cov, n=k, mean_lesion_frac=float(sub.lesion_frac.mean()),
                               frac_over_1pct=float((sub.lesion_frac > 0.01).mean()),
                               min_maxprob_in_bucket=float(sub.cls_maxprob.iloc[-1])))
        summary["abstention_curve"] = curve

    out_json = os.path.join(a.out_dir, f"healthy_leaf_summary_{a.tag}.json")
    json.dump(summary, open(out_json, "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_host"}, indent=2))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
