#!/usr/bin/env python
"""Image-level disease classifier (115-way) for fusion with the segmentor (H1, single-disease prior).

Labels come from the masks' disease id (= Metadata Index + 1; every PlantSeg v7 mask contains exactly one disease).
Model selection on VAL top-1 only. Writes val probabilities of the best checkpoint to experiments/<name>/val_probs.csv
(test probabilities are produced only by the final, locked evaluation: --predict_test).

python -m src.trainers.train_cls --backbone convnext_base.fb_in22k_ft_in1k_384 --res 384 --epochs 30 --name C0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.datasets.plantseg import build_manifest, load_image

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ClsDS(Dataset):
    def __init__(self, man, tf):
        self.m, self.tf = man.reset_index(drop=True), tf

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        r = self.m.iloc[i]
        return self.tf(Image.fromarray(load_image(r.img))), int(r.meta_class) - 1, r.stem


def tfs(res, train):
    if train:
        return T.Compose([T.RandomResizedCrop(res, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                          T.TrivialAugmentWide(), T.ToImage(), T.ToDtype(torch.float32, scale=True),
                          T.Normalize(MEAN, STD), T.RandomErasing(0.25)])
    return T.Compose([T.Resize(res), T.CenterCrop(res), T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


@torch.no_grad()
def predict(model, dl, tta=True):
    model.eval()
    P, Y, S = [], [], []
    for x, y, s in dl:
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(x).float().softmax(1)
            if tta:
                lo = (lo + model(x.flip(3)).float().softmax(1)) / 2
        P.append(lo.cpu()); Y.append(y); S += list(s)
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="convnext_base.fb_in22k_ft_in1k_384")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data_root", default="/Research/PlantSeg/dataset")
    ap.add_argument("--predict_test", action="store_true", help="FINAL ONLY: write test probabilities of the best checkpoint")
    a = ap.parse_args()
    out = os.path.join("experiments", a.name); ck = os.path.join("checkpoints", a.name)
    os.makedirs(out, exist_ok=True); os.makedirs(ck, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True

    va = build_manifest(a.data_root, "val")
    va_dl = DataLoader(ClsDS(va, tfs(a.res, False)), 32, num_workers=6, pin_memory=True)
    if a.predict_test:
        te = build_manifest(a.data_root, "test")
        model = timm.create_model(a.backbone, pretrained=False, num_classes=115).cuda()
        model.load_state_dict(torch.load(os.path.join(ck, "best.pth"), map_location="cpu")["model"])
        P, Y, S = predict(model, DataLoader(ClsDS(te, tfs(a.res, False)), 32, num_workers=6))
        pd.DataFrame(P, index=S).to_csv(os.path.join(out, "test_probs.csv"))
        print("test top1", float((P.argmax(1) == Y).mean()))
        return

    tr = build_manifest(a.data_root, "train")
    tr_dl = DataLoader(ClsDS(tr, tfs(a.res, True)), a.bs, shuffle=True, num_workers=8, pin_memory=True, drop_last=True,
                       persistent_workers=True)
    model = timm.create_model(a.backbone, pretrained=True, num_classes=115, drop_path_rate=0.2).cuda()
    model.set_grad_checkpointing(True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(tr_dl) // a.accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=2)
    best, log = -1, open(os.path.join(out, "log.jsonl"), "a")
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for i, (x, y, _) in enumerate(tr_dl):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), y, label_smoothing=a.smoothing) / a.accum
            loss.backward(); tl += float(loss.detach()) * a.accum
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        P, Y, S = predict(model, va_dl)
        acc = float((P.argmax(1) == Y).mean())
        rec = dict(epoch=ep + 1, train_loss=tl / len(tr_dl), val_top1=acc, val_top5=float((np.argsort(-P, 1)[:, :5] == Y[:, None]).any(1).mean()),
                   sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_top1": acc, "args": vars(a)}, os.path.join(ck, "best.pth"))
            pd.DataFrame(P, index=S).to_csv(os.path.join(out, "val_probs.csv"))
    json.dump(dict(best_val_top1=best), open(os.path.join(out, "summary.json"), "w"))


if __name__ == "__main__":
    main()
