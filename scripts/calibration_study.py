#!/usr/bin/env python
"""Part B step 8 (docs/SUBMISSION_READINESS.md): calibration / selective prediction, inference only, VAL split.

Run on validation rather than the locked test set deliberately: this analysis needs a confidence value for every
pixel and every image, which the single locked test evaluation never saved, and re-running fresh inference on test
purely to capture a quantity the locked run did not record would mean a second touch of the test set for a model
that was already selected and scored -- avoidable, since calibration is a property of the confidence function that
generalises from validation to test exactly like any other held-out estimate.

Two analyses, both "does the model's own confidence predict whether it is right":
  * pixel-level: for every pixel, is softmax max-probability predictive of whether the argmax label is correct?
    Reported as a reliability diagram, ECE, and accuracy at several coverage levels (keep only the most confident
    X% of pixels, report accuracy among those). Applies to any model (A0 and A1 both have a segmentation head).
  * image-level (A1 only, the model with a classification head): same questions for the image-level disease
    classifier's own max probability, re-using the per-image accuracy definition already used in
    src/evaluation/evaluate.py (image_disease_acc_cls_head).

python scripts/calibration_study.py --ckpt checkpoints/A1_clshead_s0/best_single_mIoU.pth --tag A1
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.plantseg import NUM_CLASSES, PlantSegEval, build_manifest
from src.evaluation.inference import _row_chunks, as_img_probs, image_disease_pred, predict_lowres
from src.trainers.train import build_model

N_BINS = 200  # fine-grained bins for the coverage curve (confidence concentrates near 1.0, so coarse bins
              # saturate: the whole top bin alone can exceed every coverage target below ~90%). Reliability
              # diagrams for plotting are re-aggregated into 20 coarser bins from this at figure-generation time.
COVERAGE_LEVELS = (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out_dir", default="results/tables")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(memory_format=torch.channels_last).cuda()
    model.load_state_dict(ck["model"])
    model.eval()

    man = build_manifest(cfg["data_root"], "val")
    if a.limit:
        man = man.head(a.limit)
    dl = DataLoader(PlantSegEval(man, tuple(cfg["data"]["scale"])), 1, num_workers=6, pin_memory=True)

    # pixel-level: fixed-width confidence histogram, correct/total per bin (no giant per-pixel arrays kept)
    bin_edges = np.linspace(0, 1, N_BINS + 1)
    px_total = np.zeros(N_BINS, dtype=np.int64)
    px_correct = np.zeros(N_BINS, dtype=np.int64)
    px_conf_sum = np.zeros(N_BINS, dtype=np.float64)

    img_rows = []  # image-level, only populated if the model has a cls head

    with torch.no_grad():
        for i, (x, y, stem) in enumerate(dl):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)[0]
            probs, img_probs = predict_lowres(model, x)
            for y0, y1, p in _row_chunks(probs, y.shape, rows=max(1, 2 ** 27 // (NUM_CLASSES * y.shape[1]))):
                conf, pred = p[0].max(0)
                gt = y[y0:y1]
                valid = gt != 255
                conf, pred, gt = conf[valid], pred[valid], gt[valid]
                conf_np = conf.cpu().numpy()
                idx = np.clip((conf_np * N_BINS).astype(np.int64), 0, N_BINS - 1)
                correct = (pred == gt).cpu().numpy().astype(np.float64)
                px_total += np.bincount(idx, minlength=N_BINS)
                px_correct += np.bincount(idx, weights=correct, minlength=N_BINS).astype(np.int64)
                px_conf_sum += np.bincount(idx, weights=conf_np, minlength=N_BINS)

            ip = as_img_probs(img_probs)
            if "cls" in ip:
                p = ip["cls"][0]
                maxprob = float(p.max())
                pred_disease = image_disease_pred(img_probs)
                gt_disease = int(y[y != 0][0]) if (y != 0).any() else 0
                img_rows.append(dict(stem=stem[0], maxprob=maxprob, correct=int(pred_disease == gt_disease)))

            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(man)}")

    def summarize(total, correct, conf_sum):
        acc = np.divide(correct, total, out=np.zeros_like(correct, dtype=np.float64), where=total > 0)
        mean_conf = np.divide(conf_sum, total, out=np.zeros_like(conf_sum), where=total > 0)
        weight = total / max(total.sum(), 1)
        ece = float(np.sum(weight * np.abs(acc - mean_conf)))
        reliability = [dict(bin_lo=float(bin_edges[b]), bin_hi=float(bin_edges[b + 1]), n=int(total[b]),
                             accuracy=float(acc[b]), mean_confidence=float(mean_conf[b])) for b in range(N_BINS)]
        # coverage curve from the same histogram: keep the top-X% most confident pixels (bins from the top down)
        order = np.argsort(-bin_edges[:-1])  # highest-confidence bin first
        cum_total, cum_correct = 0, 0
        running = []
        for b in order:
            cum_total += total[b]
            cum_correct += correct[b]
            running.append((cum_total, cum_correct))
        grand_total = total.sum()
        curve = []
        for cov in COVERAGE_LEVELS:
            target = cov * grand_total
            # first point in `running` (ordered by decreasing confidence) whose cumulative count reaches target
            ct, cc = next(((t, c) for t, c in running if t >= target), running[-1])
            curve.append(dict(coverage=cov, n=int(ct), accuracy=float(cc / max(ct, 1))))
        return dict(ece=ece, reliability_diagram=reliability, coverage_curve=curve, n_total=int(grand_total))

    out = dict(tag=a.tag, ckpt=a.ckpt, n_images=len(man),
               pixel=summarize(px_total, px_correct, px_conf_sum))

    if img_rows:
        maxprobs = np.array([r["maxprob"] for r in img_rows])
        corrects = np.array([r["correct"] for r in img_rows])
        idx = np.clip((maxprobs * N_BINS).astype(np.int64), 0, N_BINS - 1)
        i_total = np.bincount(idx, minlength=N_BINS).astype(np.int64)
        i_correct = np.bincount(idx, weights=corrects, minlength=N_BINS).astype(np.int64)
        i_conf_sum = np.bincount(idx, weights=maxprobs, minlength=N_BINS)
        out["image"] = summarize(i_total, i_correct, i_conf_sum)
        out["image"]["overall_accuracy"] = float(corrects.mean())

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, f"calibration_{a.tag}.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print(json.dumps({k: (v if k != "pixel" and k != "image" else
                          {kk: vv for kk, vv in v.items() if kk not in ("reliability_diagram",)})
                      for k, v in out.items()}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
