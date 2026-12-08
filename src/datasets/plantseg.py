"""PlantSeg v7 dataset (raw files referenced in place, never copied or modified).

Label convention (verified in results/audit/dataset_audit.md):
  mask pixel 0 = background, k in 1..115 = disease with Metadata Index k-1  -> 116 classes.
  IGNORE_INDEX (255) is used only for padding introduced by augmentation.
Images MUST be EXIF-transposed: masks are aligned to the EXIF-corrected orientation.

The train pipeline mirrors the official mmseg config (configs/_base_/datasets/plantseg115.py):
  RandomResize(scale=(2048, 512), ratio_range=(0.5, 2.0), keep_ratio=True)
  RandomCrop(crop, cat_max_ratio=0.75) -> RandomFlip(0.5) -> PhotoMetricDistortion -> pad to crop (seg pad = 255)
Eval: Resize(scale=(2048, 512), keep_ratio=True); predictions are resized back and scored at the ORIGINAL mask resolution.
"""
import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

NUM_CLASSES = 116
IGNORE_INDEX = 255
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
SPLIT_DIRS = ("train", "val", "test")

cv2.setNumThreads(0)


def load_image(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.ascontiguousarray(np.asarray(im.convert("RGB")))


def load_mask(path):
    with Image.open(path) as m:
        a = np.asarray(m)
    if a.ndim != 2:
        raise ValueError(f"mask is not single-channel: {path} {a.shape}")
    return np.ascontiguousarray(a)


def build_manifest(root, split, exclude_csv=None):
    """Return a DataFrame with stem, image path, mask path, class_id (1..115) from Metadata.csv + folder listing."""
    if split not in SPLIT_DIRS:
        raise ValueError(split)
    meta = pd.read_csv(os.path.join(root, "Metadata.csv"), encoding="utf-8-sig")
    meta["stem"] = meta["Name"].str.replace(r"\.jpg$", "", regex=True)
    want = {"train": "Training", "val": "Validation", "test": "Test"}[split]
    m = meta[meta.Split == want].copy()
    m["img"] = [os.path.join(root, "images", split, s + ".jpg") for s in m.stem]
    m["mask"] = [os.path.join(root, "annotations", split, s + ".png") for s in m.stem]
    m["meta_class"] = m["Index"] + 1
    on_disk = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "images", split))}
    if set(m.stem) != on_disk:
        raise RuntimeError(f"{split}: metadata/folder mismatch ({len(set(m.stem) ^ on_disk)} files)")
    if exclude_csv:
        ex = set(pd.read_csv(exclude_csv)["stem"])
        m = m[~m.stem.isin(ex)]
    return m.sort_values("stem").reset_index(drop=True)[["stem", "img", "mask", "meta_class", "Plant", "Disease"]]


# ---------------------------------------------------------------- transforms
def rescale_keep_ratio(h, w, scale):
    long_s, short_s = max(scale), min(scale)
    return min(long_s / max(h, w), short_s / min(h, w))


def resize_pair(img, mask, f):
    h, w = img.shape[:2]
    nh, nw = int(h * f + 0.5), int(w * f + 0.5)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if mask is not None:
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return img, mask


def random_crop(img, mask, crop, cat_max_ratio=0.75, tries=10):
    """mask may be (H,W) or (H,W,2) (ground truth stacked with a teacher pseudo-label, see PlantSegTrain); the
    cat_max_ratio search always looks at channel 0 (the real ground truth) so a teacher channel never changes
    which crop is chosen."""
    h, w = mask.shape[:2]
    ch, cw = crop
    gt = mask[..., 0] if mask.ndim == 3 else mask

    def gen():
        y = random.randint(0, max(h - ch, 0))
        x = random.randint(0, max(w - cw, 0))
        return y, x

    y, x = gen()
    if cat_max_ratio < 1.0:
        for _ in range(tries):
            seg = gt[y:y + ch, x:x + cw]
            labels, cnt = np.unique(seg, return_counts=True)
            cnt = cnt[labels != IGNORE_INDEX]
            if len(cnt) > 1 and cnt.max() / cnt.sum() < cat_max_ratio:
                break
            y, x = gen()
    return img[y:y + ch, x:x + cw], mask[y:y + ch, x:x + cw]


def photometric_distortion(img):
    """mmseg PhotoMetricDistortion: brightness(+-32), contrast(0.5-1.5) before/after, saturation(0.5-1.5), hue(+-18)."""
    img = img.astype(np.float32)
    if random.randint(0, 1):
        img = img + random.uniform(-32, 32)
    mode = random.randint(0, 1)
    if mode == 1 and random.randint(0, 1):
        img = img * random.uniform(0.5, 1.5)
    img = np.clip(img, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)  # hue 0..255 for 360 deg
    if random.randint(0, 1):
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.5, 1.5), 0, 255)
    if random.randint(0, 1):
        hsv[..., 0] = (hsv[..., 0] + random.randint(-18, 18) * 256 / 360) % 256
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)
    if mode == 0 and random.randint(0, 1):
        img = np.clip(img.astype(np.float32) * random.uniform(0.5, 1.5), 0, 255).astype(np.uint8)
    return img


def normalize(img):
    return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


def pixel_weight_map(mask, size_w=0.0, size_ref=0.01, size_cap=4.0, bnd_w=0.0, bnd_px=3):
    """Per-pixel loss weights for the scale-aware (H3) and boundary-aware (H4) objectives, from the (cropped) GT mask.

    size term : lesion pixels of a connected component with area a < size_ref*crop_area get
                + size_w * min(sqrt(size_ref*crop_area / a) - 1, size_cap)   (small lesions up-weighted, large unchanged)
    boundary  : pixels within bnd_px of any class boundary (both sides) get + bnd_w
    Ignore pixels get weight 0 (they are also excluded by ignore_index).
    """
    w = np.ones(mask.shape, np.float32)
    valid = mask != IGNORE_INDEX
    if size_w > 0:
        ref = size_ref * mask.size
        for c in np.unique(mask[valid]):
            if c == 0:
                continue
            n, lab, st, _ = cv2.connectedComponentsWithStats((mask == c).astype(np.uint8), connectivity=8)
            areas = st[:, cv2.CC_STAT_AREA].astype(np.float32)
            extra = np.zeros(n, np.float32)
            small = areas[1:] < ref
            extra[1:][small] = np.minimum(np.sqrt(ref / areas[1:][small]) - 1.0, size_cap)
            w += size_w * extra[lab] * (lab > 0)
    if bnd_w > 0:
        m = np.where(valid, mask, 0).astype(np.uint8)
        k = np.ones((3, 3), np.uint8)
        edge = (cv2.dilate(m, k) != cv2.erode(m, k))
        if bnd_px > 1:
            edge = cv2.dilate(edge.astype(np.uint8), np.ones((2 * bnd_px - 1, 2 * bnd_px - 1), np.uint8)) > 0
        w += bnd_w * edge
    w[~valid] = 0.0
    return w


class PlantSegTrain(Dataset):
    def __init__(self, manifest, crop=512, scale=(2048, 512), ratio_range=(0.5, 2.0), cat_max_ratio=0.75,
                 pixel_weights=None, pseudo_label_dir=None):
        self.m = manifest
        self.crop = (crop, crop) if isinstance(crop, int) else tuple(crop)
        self.scale, self.ratio_range, self.cat_max_ratio = scale, ratio_range, cat_max_ratio
        self.pw = pixel_weights if pixel_weights and (pixel_weights.get("size_w", 0) or pixel_weights.get("bnd_w", 0)) else None
        self.pseudo_label_dir = pseudo_label_dir

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        r = self.m.iloc[i]
        img, mask = load_image(r.img), load_mask(r["mask"])
        if img.shape[:2] != mask.shape:
            raise RuntimeError(f"size mismatch after EXIF transpose: {r.stem}")
        has_teacher = self.pseudo_label_dir is not None
        if has_teacher:
            # stacked as (H,W,2): channel 0 is the real ground truth (crop/flip decisions always use this
            # channel only, see random_crop), channel 1 is the teacher ensemble's pseudo-label, carried through
            # the identical geometric transforms (resize/crop/flip) so the two stay pixel-aligned.
            teacher = load_mask(os.path.join(self.pseudo_label_dir, r.stem + ".png"))
            mask = np.stack([mask, teacher], axis=-1)
        ratio = random.uniform(*self.ratio_range)
        s = (int(self.scale[0] * ratio), int(self.scale[1] * ratio))
        img, mask = resize_pair(img, mask, rescale_keep_ratio(*mask.shape[:2], s))
        img, mask = random_crop(img, mask, self.crop, self.cat_max_ratio)
        if random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        img = photometric_distortion(np.ascontiguousarray(img))
        ph, pw = self.crop[0] - img.shape[0], self.crop[1] - img.shape[1]
        x = normalize(img)
        if has_teacher:
            gt_np, yt_np = mask[..., 0], mask[..., 1]
        else:
            gt_np, yt_np = mask, None
        y = torch.from_numpy(np.ascontiguousarray(gt_np).astype(np.int64))
        if ph > 0 or pw > 0:  # pad image with 0 (after normalisation, as mmseg SegDataPreProcessor), mask with ignore
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), value=0.0)
            y = torch.nn.functional.pad(y, (0, pw, 0, ph), value=IGNORE_INDEX)
        w = torch.from_numpy(pixel_weight_map(y.numpy(), **self.pw)) if self.pw else torch.zeros(0)
        if has_teacher:
            yt = torch.from_numpy(np.ascontiguousarray(yt_np).astype(np.int64))
            if ph > 0 or pw > 0:
                yt = torch.nn.functional.pad(yt, (0, pw, 0, ph), value=IGNORE_INDEX)
        else:
            yt = torch.zeros(0, dtype=torch.int64)
        return x, y, int(r.meta_class), w, yt


class PlantSegEval(Dataset):
    """Returns the resized, normalised image plus the full-resolution GT mask."""

    def __init__(self, manifest, scale=(2048, 512), corruption=None, severity=0):
        self.m, self.scale = manifest, scale
        self.corruption, self.severity = corruption, severity

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        r = self.m.iloc[i]
        img, mask = load_image(r.img), load_mask(r["mask"])
        if img.shape[:2] != mask.shape:
            raise RuntimeError(f"size mismatch after EXIF transpose: {r.stem}")
        if self.corruption:
            from src.evaluation.corruptions import apply
            img = apply(img, self.corruption, self.severity, r.stem)
        img, _ = resize_pair(img, None, rescale_keep_ratio(*mask.shape, self.scale))
        return normalize(img), torch.from_numpy(mask.astype(np.int64)), r.stem
