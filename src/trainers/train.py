#!/usr/bin/env python
"""Iteration-based single-GPU trainer. Model selection uses the VAL split only; the test split is never loaded here.

python -m src.trainers.train --config configs/<exp>.yaml [--resume] [--set key=value ...]
"""
import argparse
import copy
import json
import math
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.datasets.plantseg import NUM_CLASSES, PlantSegEval, PlantSegTrain, build_manifest
from src.evaluation.inference import predict_labels, predict_lowres
from src.losses.losses import SegLoss
from src.metrics.seg_metrics import ConfusionMatrix
from src.models.segmentor import Segmentor, param_groups

DEFAULTS = dict(
    data_root="/Research/PlantSeg/dataset", seed=0,
    model=dict(backbone="convnext_base.fb_in22k", pretrained=True, head_ch=512, aux=True, cls_head=False,
               grad_ckpt=False, drop_path=0.3, vit_indices=None, hier_head=False),
    data=dict(crop=512, scale=[2048, 512], ratio_range=[0.5, 2.0], cat_max_ratio=0.75, sampler="random",
              rcs_temp=0.0, num_workers=8, pixel_weights=None, pseudo_label_dir=None),
    optim=dict(lr=1e-4, wd=0.05, backbone_lr_mult=1.0, layer_decay=0.9, betas=[0.9, 0.999], clip_grad=None),
    sched=dict(iters=40000, warmup=1500, power=1.0, min_lr=0.0),
    train=dict(batch=8, accum=1, amp="bf16", channels_last=True, val_interval=2000, log_interval=50, ema=None,
               val_fusion=["none", "single"], max_val_images=None),
    loss=dict(aux_w=0.4, dice_w=0.0, cls_w=0.0, logit_adjust_tau=0.0, class_weight="none", name_w=0.0, host_w=0.0,
              kd_w=0.0),
)


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def set_by_path(cfg, kv):
    k, v = kv.split("=", 1)
    node = cfg
    keys = k.split(".")
    for kk in keys[:-1]:
        node = node[kk]
    val = yaml.safe_load(v)
    if isinstance(val, str):
        try:
            val = float(val)  # YAML 1.1 parses '3e-4' as a string
        except ValueError:
            pass
    node[keys[-1]] = val


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def worker_init(wid):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s + wid); np.random.seed((s + wid) % 2 ** 32)


def env_info():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
        except subprocess.CalledProcessError:
            return None
    import timm
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), timm=timm.__version__,
                gpu=torch.cuda.get_device_name(0), gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2),
                driver=sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
                host=platform.node(), git=sh("git rev-parse HEAD"))


def build_model(cfg):
    m = cfg["model"]
    return Segmentor(m["backbone"], NUM_CLASSES, m["pretrained"], m["head_ch"], m["aux"], m["cls_head"],
                     m["grad_ckpt"], m["drop_path"], m["vit_indices"],
                     hier_head=m.get("hier_head", False))


def lr_at(it, cfg):
    s, base = cfg["sched"], 1.0
    if it < s["warmup"]:
        return 1e-6 + (1 - 1e-6) * it / s["warmup"]
    t = (it - s["warmup"]) / max(1, s["iters"] - s["warmup"])
    return (1 - t) ** s["power"] * (base - s["min_lr"]) + s["min_lr"]


@torch.no_grad()
def evaluate(model, loader, fusions, amp, max_images=None, flip=False):
    model.eval()
    cms = {f: ConfusionMatrix(NUM_CLASSES, device="cuda") for f in fusions}
    for i, (x, y, _) in enumerate(loader):
        if max_images and i >= max_images:
            break
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)[0]
        probs, ip = predict_lowres(model, x, flip=flip, amp_dtype=amp)
        for f, pred in predict_labels(probs, ip, y.shape, fusions).items():
            cms[f].update(pred, y)
    model.train()
    return {f: cm for f, cm in cms.items() if cm.mat.sum() > 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--smoke", action="store_true", help="tiny run on 32 train / 16 val images for pipeline testing")
    ap.add_argument("--smoke_iters", type=int, default=2)
    ap.add_argument("--overfit", action="store_true", help="sanity check: validate on the same 16 TRAIN images")
    a = ap.parse_args()

    cfg = deep_update(copy.deepcopy(DEFAULTS), yaml.safe_load(open(a.config)) or {})
    for kv in a.set:
        set_by_path(cfg, kv)
    name = a.name or os.path.splitext(os.path.basename(a.config))[0] + f"_s{cfg['seed']}"
    if a.smoke:
        name += "_smoke"
    out = os.path.join("experiments", name)
    os.makedirs(out, exist_ok=True)
    ck_dir = os.path.join("checkpoints", name)
    os.makedirs(ck_dir, exist_ok=True)
    last_ck = os.path.join(ck_dir, "last.pth")
    if os.path.exists(last_ck) and not a.resume:
        raise SystemExit(f"{last_ck} exists; use --resume or a new --name (results are never overwritten)")
    seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tr_m = build_manifest(cfg["data_root"], "train")
    va_m = build_manifest(cfg["data_root"], "val")
    if a.smoke:
        tr_m, va_m = tr_m.sample(32, random_state=0), va_m.head(16)
        if a.overfit:
            tr_m = tr_m.head(16); va_m = tr_m
    d = cfg["data"]
    tr_ds = PlantSegTrain(tr_m, d["crop"], tuple(d["scale"]), tuple(d["ratio_range"]), d["cat_max_ratio"],
                          d["pixel_weights"], d.get("pseudo_label_dir"))
    va_ds = PlantSegEval(va_m, tuple(d["scale"]))
    t = cfg["train"]
    if d["sampler"] == "class_balanced":
        # rare-class sampling over images (each image = one disease); p(class) ∝ exp((1-f_c)/T) as in DAFormer RCS
        cnt = tr_m.meta_class.value_counts()
        f = cnt / cnt.sum()
        pc = np.exp((1 - f) / d["rcs_temp"]); pc = pc / pc.sum()
        w = tr_m.meta_class.map(pc / cnt).values
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=10 ** 8, replacement=True,
                                        generator=torch.Generator().manual_seed(cfg["seed"]))
        shuffle = None
    else:
        sampler, shuffle = None, True
    tr_dl = DataLoader(tr_ds, t["batch"], shuffle=shuffle, sampler=sampler, num_workers=d["num_workers"],
                       pin_memory=True, drop_last=True, persistent_workers=True, worker_init_fn=worker_init,
                       prefetch_factor=4, generator=torch.Generator().manual_seed(cfg["seed"]))
    va_dl = DataLoader(va_ds, 1, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = build_model(cfg).cuda()
    if t["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    o = cfg["optim"]
    opt = torch.optim.AdamW(param_groups(model, o["lr"], o["wd"], o["backbone_lr_mult"], o["layer_decay"]),
                            lr=o["lr"], betas=tuple(o["betas"]))
    crit = SegLoss(NUM_CLASSES, **cfg["loss"]).cuda()
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[t["amp"]]
    scaler = torch.amp.GradScaler(enabled=t["amp"] == "fp16")

    ema_model = None
    if t["ema"]:
        # EMA of weights (fp32 copy); validated and saved instead of the raw weights; raw weights kept for resume
        ema_model = copy.deepcopy(model).eval()
        for p_ in ema_model.parameters():
            p_.requires_grad_(False)
    it, best, history = 0, {}, []
    if a.resume and os.path.exists(last_ck):
        ck = torch.load(last_ck, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        if ema_model is not None:
            ema_model.load_state_dict(ck["ema"])
        it, best, history = ck["iter"], ck["best"], ck["history"]
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
        torch.cuda.set_rng_state(ck["rng"]["cuda"])
        print(f"resumed at iter {it}")
    else:
        json.dump(dict(config=cfg, env=env_info(), name=name, n_params=sum(p.numel() for p in model.parameters()),
                       start=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(out, "run_info.json"), "w"), indent=2)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"))
    logf = open(os.path.join(out, "train_log.jsonl"), "a")

    total = a.smoke_iters if a.smoke else cfg["sched"]["iters"]
    vint = max(1, a.smoke_iters // 2) if a.smoke else t["val_interval"]
    model.train()
    data_iter = iter(tr_dl)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); tl = 0.0; parts_acc = {}
    while it < total:
        scale = lr_at(it, cfg)
        for g in opt.param_groups:
            g["lr"] = o["lr"] * g["lr_scale"] * scale
        opt.zero_grad(set_to_none=True)
        for _ in range(t["accum"]):
            try:
                x, y, c, pw, yt = next(data_iter)
            except StopIteration:
                data_iter = iter(tr_dl)
                x, y, c, pw, yt = next(data_iter)
            x = x.cuda(non_blocking=True); y = y.cuda(non_blocking=True); c = c.cuda(non_blocking=True)
            pw = pw.cuda(non_blocking=True) if pw.numel() else None
            yt = yt.cuda(non_blocking=True) if yt.numel() else None
            if t["channels_last"]:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                outp = model(x)
            loss, parts = crit(outp, y, c, pw, yt)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at iter {it}: {parts}")
            scaler.scale(loss / t["accum"]).backward()
            tl += float(loss.detach()) / t["accum"]
            for k, v in parts.items():
                parts_acc[k] = parts_acc.get(k, 0) + v / t["accum"]
        if o["clip_grad"]:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["clip_grad"])
        scaler.step(opt); scaler.update()
        it += 1
        if ema_model is not None:
            with torch.no_grad():
                d = min(t["ema"], (1 + it) / (10 + it))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)
        if it % t["log_interval"] == 0 or a.smoke:
            n = 1 if a.smoke else t["log_interval"]
            rec = dict(iter=it, loss=tl / n, **{k: v / n for k, v in parts_acc.items()}, lr=opt.param_groups[0]["lr"],
                       sec_per_iter=(time.time() - t0) / n, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            print(json.dumps(rec)); logf.write(json.dumps(rec) + "\n"); logf.flush()
            tl, parts_acc, t0 = 0.0, {}, time.time()
        if it % vint == 0 or it == total:
            te = time.time()
            eval_model = ema_model if ema_model is not None else model
            cms = evaluate(eval_model, va_dl, t["val_fusion"], amp, t["max_val_images"])
            if ema_model is not None:
                ema_model.eval()
            rec = dict(iter=it, split="val", eval_sec=time.time() - te)
            for f, cm in cms.items():
                r = cm.compute()
                rec[f] = dict(mIoU=r["mIoU"], mAcc=r["mAcc"], mDice=r["mDice"], aAcc=r["aAcc"])
                np.save(os.path.join(out, f"val_cm_{f}_it{it}.npy"), cm.mat.cpu().numpy())
            history.append(rec)
            print(json.dumps(rec)); logf.write(json.dumps(rec) + "\n"); logf.flush()
            state = dict(model=model.state_dict(), ema=ema_model.state_dict() if ema_model is not None else None,
                         opt=opt.state_dict(), scaler=scaler.state_dict(), iter=it,
                         best=best, history=history, config=cfg,
                         rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                                  cuda=torch.cuda.get_rng_state()))
            # best checkpoints per (fusion, metric) on VAL; mIoU and mAcc both tracked (Pareto analysis offline)
            for f in rec:
                if not isinstance(rec[f], dict):
                    continue
                for met in ("mIoU", "mAcc"):
                    key = f"{f}_{met}"
                    if rec[f][met] > best.get(key, {"v": -1})["v"]:
                        best[key] = {"v": rec[f][met], "iter": it}
                        torch.save({"model": eval_model.state_dict(), "iter": it, "config": cfg, "val": rec,
                                    "weights": "ema" if ema_model is not None else "raw"},
                                   os.path.join(ck_dir, f"best_{key}.pth"))
            state["best"] = best
            torch.save(state, last_ck + ".tmp"); os.replace(last_ck + ".tmp", last_ck)
            # keep every validated snapshot's weights small? no: store val history only; best_* + last kept on disk
    json.dump(dict(best=best, history=history, end=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "summary.json"), "w"), indent=2)
    reg = dict(name=name, config=a.config, overrides=a.set, seed=cfg["seed"], best_val=best, smoke=a.smoke,
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open("experiments/registry.jsonl", "a") as f:
        f.write(json.dumps(reg) + "\n")


if __name__ == "__main__":
    main()
