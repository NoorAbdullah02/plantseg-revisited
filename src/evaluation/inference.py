"""Whole-image inference at the official eval scale and single-disease fusion rules.

Full-resolution upsampling is done in row chunks with grid_sample, numerically identical to
F.interpolate(mode='bilinear', align_corners=False) (unit-tested), so 6000x5400 images do not need a
116 x H x W probability tensor in memory.

fusion modes (all deterministic, chosen on VAL only):
  none     : plain per-pixel argmax over 116 classes.
  single   : keep the lesion/background decision of the argmax, then relabel every lesion pixel with the ONE disease
             that has the largest summed probability over the predicted lesion area (PlantSeg masks contain exactly one
             disease per image; verified in the dataset audit).
  cls      : as `single` but the disease is taken from the image-level classification head.
  cls+pix  : disease = argmax of log p_cls + log(normalised mean pixel disease prob over lesion area).
  hier     : as `cls`, but the disease comes from the hierarchical (disease-name x host) heads decoded jointly over the
             LEGAL pairs of the taxonomy (src/datasets/taxonomy.py), so an impossible (name, host) pair is never output.
  hier+pix : the same joint decoding with the pixel disease evidence added, like `cls+pix`.

The image-level head output is returned as a dict of probability tensors keyed 'cls' (115-way flat head), 'name'
(70-way) and 'host' (34-way); a plain tensor is accepted as the legacy flat-head form.
"""
import torch
import torch.nn.functional as F

from src.datasets.taxonomy import decode_hier

HIER = ("hier", "hier+pix")


@torch.no_grad()
def predict_lowres(model, x, flip=False, pad_to=32, amp_dtype=torch.bfloat16, scales=(1.0,)):
    """x: (1,3,h,w) normalised at the base eval scale. Returns softmax probs at (h,w) and a dict of image-level
    probabilities ('cls' and/or 'name'+'host' for hierarchical heads), or None if the model has no image head.

    Multi-scale TTA (as the official PlantSeg tta_pipeline: ratios x horizontal flip): the base-scale image is resized
    by each ratio, predicted, softmax probabilities are resized back to (h,w) and averaged over all views.
    """
    h, w = x.shape[2:]
    seg_sum, img_sum, n = 0, {}, 0
    for r in scales:
        xs = x if r == 1.0 else F.interpolate(x, (max(32, int(h * r + 0.5)), max(32, int(w * r + 0.5))),
                                               mode="bilinear", align_corners=False)
        hs, ws = xs.shape[2:]
        xp = F.pad(xs, (0, (-ws) % pad_to, 0, (-hs) % pad_to))
        views = [xp] + ([xp.flip(3)] if flip else [])
        for k, v in enumerate(views):
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                o = model(v)
            s = o["seg"].float()
            if k == 1:
                s = s.flip(3)
            p = s[:, :, :hs, :ws].softmax(1)
            if (hs, ws) != (h, w):
                p = F.interpolate(p, (h, w), mode="bilinear", align_corners=False)
            seg_sum = seg_sum + p
            for k in ("cls", "name", "host"):
                if k in o:
                    img_sum[k] = img_sum.get(k, 0) + o[k].float().softmax(1)
            n += 1
    out_img = {k: v / n for k, v in img_sum.items()} or None
    return seg_sum / n, out_img


def as_img_probs(img_probs):
    """Normalise the image-level output to a dict of probability tensors (legacy: a single flat tensor)."""
    if img_probs is None:
        return {}
    if isinstance(img_probs, dict):
        return {k: v for k, v in img_probs.items() if v is not None}
    return {"cls": img_probs}


def image_disease_pred(img_probs):
    """1-based flat disease id from the image-level heads, or None if the model has no image-level head.

    Flat head if present, otherwise the joint (name x host) decoding over legal pairs.
    """
    ip = as_img_probs(img_probs)
    if "cls" in ip:
        return int(ip["cls"][0].argmax()) + 1
    if "name" in ip and "host" in ip:
        return int(decode_hier(ip["name"], ip["host"])[0])
    return None


def _row_chunks(probs, out_hw, rows):
    """Yield (y0, y1, chunk_probs) of the bilinear (align_corners=False) upsampling of probs to out_hw."""
    _, C, h, w = probs.shape
    H, W = out_hw
    dev = probs.device
    # normalised x coordinate of each output column (align_corners=False convention), shared by all chunks
    xs = ((torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W) * 2 - 1
    for y0 in range(0, H, rows):
        y1 = min(H, y0 + rows)
        ys = ((torch.arange(y0, y1, device=dev, dtype=torch.float32) + 0.5) / H) * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1).unsqueeze(0)
        yield y0, y1, F.grid_sample(probs, grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def predict_labels(probs, cls_probs, out_hw, modes=("none",), max_elems=2 ** 27):
    """Full-resolution label maps for each fusion mode, computed chunk-wise. Returns {mode: (H,W) long tensor}."""
    C = probs.shape[1]
    H, W = out_hw
    rows = max(1, max_elems // (C * W))
    pred = torch.empty((H, W), dtype=torch.long, device=probs.device)
    dis_sum = torch.zeros(C - 1, device=probs.device, dtype=torch.float64)
    for y0, y1, p in _row_chunks(probs, out_hw, rows):
        a = p[0].argmax(0)
        pred[y0:y1] = a
        les = a != 0
        if les.any():
            dis_sum += p[0, 1:][:, les].sum(1).double()
    lesion = pred != 0
    ip = as_img_probs(cls_probs)
    flat = ip.get("cls")
    hier_ok = "name" in ip and "host" in ip
    out = {}
    for m in modes:
        if m.startswith("cls") and flat is None:
            continue  # model has no flat image head: mode not applicable (never partially counted)
        if m in HIER and not hier_ok:
            continue  # no hierarchical heads in this model
        if m == "none" or not lesion.any():
            out[m] = pred   # nothing judged diseased: every applicable fusion is the argmax map
            continue
        if m == "single":
            c = dis_sum.argmax() + 1
        elif m == "cls":
            c = flat[0].argmax() + 1
        elif m == "cls+pix":
            pix = dis_sum / dis_sum.sum()
            c = (flat[0].double().clamp_min(1e-8).log() + pix.clamp_min(1e-8).log()).argmax() + 1
        elif m in HIER:
            pix = (dis_sum / dis_sum.sum()).float()[None] if m == "hier+pix" else None
            c = int(decode_hier(ip["name"], ip["host"], pix)[0])
        else:
            raise ValueError(m)
        o = torch.zeros_like(pred)
        o[lesion] = c
        out[m] = o
    return out
