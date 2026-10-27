#!/usr/bin/env python
"""Explainability figures: image | GT | prediction | Seg-Grad-CAM (Vinogradova et al. 2020) for the predicted disease.

Seg-Grad-CAM target: sum of the class-c logits over the pixels predicted as c (c = disease predicted for the image),
gradients taken w.r.t. a chosen backbone stage (default: last stage). Also renders an error map
(green = correct lesion, red = missed lesion, blue = false lesion, orange = lesion found but wrong disease).

python -m src.visualization.explain --ckpt <ckpt> --split val --stems a b c --out results/figures/explain/val_examples
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.datasets.plantseg import MEAN, STD, PlantSegEval, build_manifest  # noqa: E402
from src.evaluation.inference import predict_labels, predict_lowres  # noqa: E402
from src.trainers.train import build_model  # noqa: E402


def seg_grad_cam(model, x, cls_id, region, stage=-1):
    feats_store = {}

    def hook(_, __, out):
        f = out[stage] if isinstance(out, (list, tuple)) else out
        f.retain_grad()
        feats_store["f"] = f

    h = model.backbone.register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    logit = out["seg"][0, cls_id].float()
    m = F.interpolate(region[None, None].float(), logit.shape, mode="nearest")[0, 0]
    target = (logit * m).sum() if m.sum() > 0 else logit.sum()
    target.backward()
    h.remove()
    f = feats_store["f"]
    w = f.grad.float().mean((2, 3), keepdim=True)
    cam = F.relu((w * f.float()).sum(1, keepdim=True))
    cam = F.interpolate(cam, x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max().clamp_min(1e-8)
    return cam.detach().cpu().numpy()


def error_map(pred, gt):
    e = np.zeros(gt.shape + (3,), np.float32)
    e[(gt > 0) & (pred == gt)] = (0.1, 0.7, 0.2)
    e[(gt > 0) & (pred == 0)] = (0.85, 0.1, 0.1)
    e[(gt == 0) & (pred > 0)] = (0.15, 0.35, 0.9)
    e[(gt > 0) & (pred > 0) & (pred != gt)] = (1.0, 0.6, 0.0)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--stems", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--fusion", default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem_fraction", type=float, default=None)
    a = ap.parse_args()
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]; cfg["model"]["pretrained"] = False
    model = build_model(cfg).cuda(); model.load_state_dict(ck["model"]); model.eval()
    names = pd.read_csv("results/audit/class_distribution.csv").name.values
    man = build_manifest(cfg["data_root"], a.split)
    if a.stems:
        man = man[man.stem.isin(a.stems)].reset_index(drop=True)
    else:
        man = man.sample(a.n, random_state=0).reset_index(drop=True)
    ds = PlantSegEval(man, tuple(cfg["data"]["scale"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig, axs = plt.subplots(len(ds), 5, figsize=(15, 3.3 * len(ds)))
    axs = np.atleast_2d(axs)
    col_titles = ["Image", "Ground truth", "Prediction", "Seg-Grad-CAM", "Error map"]
    for i in range(len(ds)):
        x, y, stem = ds[i]
        x = x[None].cuda()
        with torch.no_grad():
            probs, cls = predict_lowres(model, x)
            pred_lr = predict_labels(probs, cls, probs.shape[2:], (a.fusion,))[a.fusion]
            pred = predict_labels(probs, cls, y.shape, (a.fusion,))[a.fusion].cpu().numpy()
        les = pred_lr[pred_lr > 0]
        c = int(les.mode().values) if les.numel() else int(y[y > 0][0])
        cam = seg_grad_cam(model, x, c, pred_lr == c)
        img = (x[0].cpu().numpy().transpose(1, 2, 0) * STD + MEAN).clip(0, 255).astype(np.uint8)
        g = y.numpy()
        gc = int(g[g > 0][0])
        cam_full = np.array(F.interpolate(torch.from_numpy(cam)[None, None], g.shape, mode="bilinear")[0, 0])
        img_full = np.array(F.interpolate(torch.from_numpy(img).permute(2, 0, 1)[None].float(), g.shape, mode="bilinear")[0].permute(1, 2, 0)).astype(np.uint8)
        axs[i, 0].imshow(img_full)
        axs[i, 0].set_ylabel(names[gc], fontsize=15, rotation=90, labelpad=10)
        axs[i, 0].yaxis.label.set_visible(True)
        axs[i, 1].imshow(img_full); axs[i, 1].imshow(np.ma.masked_where(g == 0, g), alpha=0.5, cmap="autumn")
        axs[i, 2].imshow(img_full); axs[i, 2].imshow(np.ma.masked_where(pred == 0, pred), alpha=0.5, cmap="winter")
        pcs = [names[k] for k in np.unique(pred) if k > 0][:2]
        axs[i, 2].set_xlabel("Pred: " + (", ".join(pcs) if pcs else "none"), fontsize=13)
        axs[i, 3].imshow(img_full); axs[i, 3].imshow(cam_full, alpha=0.5, cmap="jet")
        axs[i, 4].imshow(error_map(pred, g))
        if i == 0:
            for j, t in enumerate(col_titles):
                axs[i, j].set_title(t, fontsize=17, pad=8)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Error map colors: green = correct lesion, red = missed lesion, blue = false lesion, "
                 "orange = lesion found but wrong disease", fontsize=14, y=1.0 - 0.012 * (6 / len(ds)))
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(a.out + ".png", dpi=200); fig.savefig(a.out + ".pdf")
    print("saved", a.out)


if __name__ == "__main__":
    main()
