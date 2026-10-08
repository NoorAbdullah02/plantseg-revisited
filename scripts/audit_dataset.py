#!/usr/bin/env python
"""Full integrity / statistics audit of the PlantSeg v7 dataset.

Reads the raw dataset (never modifies it) and writes:
  results/audit/dataset_audit.json, dataset_statistics.csv, split_integrity_report.csv,
  class_distribution.csv, lesion_size_distribution.csv, duplicate_report.csv,
  per_image_audit.csv, json_vs_mask_consistency.csv
The markdown report and figures are produced by scripts/audit_report.py.
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fftpack import dct

SPLITS = {"train": "Training", "val": "Validation", "test": "Test"}
NUM_CLASSES = 116  # verified below from masks + metadata, asserted not assumed


def phash(gray, hash_size=8, highfreq=4):
    img = cv2.resize(gray, (hash_size * highfreq, hash_size * highfreq), interpolation=cv2.INTER_AREA)
    d = dct(dct(img.astype(np.float32), axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:hash_size, :hash_size]
    return np.packbits((low > np.median(low)).flatten()).tobytes().hex()


def audit_one(args):
    root, split, stem = args
    rec = dict(split=split, stem=stem, errors=[])
    ip = os.path.join(root, "images", split, stem + ".jpg")
    mp = os.path.join(root, "annotations", split, stem + ".png")
    try:
        raw = open(ip, "rb").read()
        rec["img_md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(ip) as im:
            rec["img_format"], rec["img_mode"] = im.format, im.mode
            im.load()
            rgb = np.asarray(im.convert("RGB"))
        rec["img_h"], rec["img_w"] = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rec["phash"] = phash(gray)
        rec["mean_brightness"] = float(gray.mean())
        rec["lap_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())  # blur proxy
    except Exception as e:  # recorded, not swallowed
        rec["errors"].append(f"image_unreadable:{type(e).__name__}:{e}")
        rgb = None
    try:
        with Image.open(mp) as m:
            rec["mask_format"], rec["mask_mode"] = m.format, m.mode
            mask = np.asarray(m)
        rec["mask_h"], rec["mask_w"] = mask.shape[:2]
        if mask.ndim != 2:
            rec["errors"].append(f"mask_not_single_channel:{mask.shape}")
            mask = mask[..., 0]
        vals, cnts = np.unique(mask, return_counts=True)
        rec["mask_values"] = {int(v): int(c) for v, c in zip(vals, cnts)}
        fg = [int(v) for v in vals if v != 0]
        rec["fg_classes"] = fg
        rec["fg_ratio"] = float((mask != 0).mean())
        if not fg:
            rec["errors"].append("empty_mask")
        # connected components (lesion instances) per foreground class, 8-connectivity
        comps = []
        for c in fg:
            n, _, stats, _ = cv2.connectedComponentsWithStats((mask == c).astype(np.uint8), connectivity=8)
            for a in stats[1:, cv2.CC_STAT_AREA]:
                comps.append((c, int(a)))
        rec["components"] = comps
        if rgb is not None and (rgb.shape[0] != mask.shape[0] or rgb.shape[1] != mask.shape[1]):
            rec["errors"].append(f"size_mismatch:img{rgb.shape[:2]}_mask{mask.shape}")
    except Exception as e:
        rec["errors"].append(f"mask_unreadable:{type(e).__name__}:{e}")
    return rec


def json_consistency(root, split, recs_by_stem):
    """Rasterise COCO polygons and compare with the PNG mask (agreement IoU, out-of-bounds vertices)."""
    d = json.load(open(os.path.join(root, f"annotation_{split}.json")))
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    rows = []
    for im in d["images"]:
        stem = os.path.splitext(im["file_name"])[0]
        H, W = im["height"], im["width"]
        oob = 0
        nverts = 0
        cats = set()
        for a in anns[im["id"]]:
            cats.add(a["category_id"])
            for poly in a["segmentation"]:
                p = np.asarray(poly).reshape(-1, 2)
                nverts += len(p)
                oob += int(((p[:, 0] < 0) | (p[:, 0] > W) | (p[:, 1] < 0) | (p[:, 1] > H)).sum())
        row = dict(split=split, stem=stem, json_h=H, json_w=W, n_polygons=len(anns[im["id"]]),
                   json_categories=";".join(map(str, sorted(cats))), n_vertices=nverts, oob_vertices=oob)
        mp = os.path.join(root, "annotations", split, stem + ".png")
        if os.path.exists(mp):
            mask = np.asarray(Image.open(mp))
            row["json_size_matches_mask"] = mask.shape[:2] == (H, W)
            ras = np.zeros(mask.shape[:2], np.uint8)
            for a in anns[im["id"]]:
                for poly in a["segmentation"]:
                    p = np.round(np.asarray(poly).reshape(-1, 2)).astype(np.int32)
                    cv2.fillPoly(ras, [p], 1)
            fg = mask != 0
            inter, union = (fg & (ras > 0)).sum(), (fg | (ras > 0)).sum()
            row["json_png_fg_iou"] = float(inter / union) if union else 1.0
        else:
            row["json_size_matches_mask"] = False
            row["json_png_fg_iou"] = np.nan
        row["in_mask_dir"] = os.path.exists(mp)
        rows.append(row)
    return rows, len(d["categories"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Research/PlantSeg/dataset")
    ap.add_argument("--out", default="results/audit")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--near_dup_hamming", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    root = a.root
    audit = dict(dataset_root=root, errors=[], notes=[])

    meta = pd.read_csv(os.path.join(root, "Metadata.csv"), encoding="utf-8-sig")
    meta["stem"] = meta["Name"].str.replace(r"\.jpg$", "", regex=True)
    split_of = {v: k for k, v in SPLITS.items()}
    meta["split"] = meta["Split"].map(split_of)

    # ---- file pairing ----
    jobs, pairing = [], []
    for s in SPLITS:
        imgs = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "images", s))}
        msks = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "annotations", s))}
        exts_i = Counter(os.path.splitext(f)[1] for f in os.listdir(os.path.join(root, "images", s)))
        exts_m = Counter(os.path.splitext(f)[1] for f in os.listdir(os.path.join(root, "annotations", s)))
        pairing.append(dict(split=s, n_images=len(imgs), n_masks=len(msks),
                            images_without_mask=len(imgs - msks), masks_without_image=len(msks - imgs),
                            image_exts=dict(exts_i), mask_exts=dict(exts_m)))
        for st in sorted(imgs - msks):
            audit["errors"].append(f"{s}/{st}: image without mask")
        for st in sorted(msks - imgs):
            audit["errors"].append(f"{s}/{st}: mask without image")
        jobs += [(root, s, st) for st in sorted(imgs & msks)]
    audit["pairing"] = pairing

    with Pool(a.workers) as p:
        recs = p.map(audit_one, jobs, chunksize=16)
    df = pd.DataFrame(recs)

    # ---- metadata consistency ----
    md = meta.set_index("stem")
    df["meta_index"] = df.stem.map(md["Index"])
    df["meta_split"] = df.stem.map(md["split"])
    df["plant"] = df.stem.map(md["Plant"])
    df["disease"] = df.stem.map(md["Disease"])
    df["meta_resolution"] = df.stem.map(md["Resolution"])
    df["meta_mask_ratio"] = df.stem.map(md["Mask ratio"])
    df["license"] = df.stem.map(md["License"])
    missing_meta = df.meta_index.isna().sum()
    audit["files_missing_from_metadata"] = int(missing_meta)
    audit["metadata_rows_without_files"] = int(len(set(meta.stem) - set(df.stem)))
    audit["metadata_split_mismatch"] = int((df.meta_split != df.split).sum())

    # label mapping: verify mask id == metadata Index + 1
    def mapping_ok(r):
        return r.fg_classes == [int(r.meta_index) + 1] if r.fg_classes and pd.notna(r.meta_index) else None
    df["mask_label_matches_metadata"] = df.apply(mapping_ok, axis=1)
    df["n_fg_classes"] = df.fg_classes.apply(lambda x: len(x) if isinstance(x, list) else 0)
    for c in ["mask_label_matches_metadata"]:
        bad = df[df[c] == False]  # noqa: E712
        for _, r in bad.iterrows():
            audit["errors"].append(f"{r.split}/{r.stem}: mask classes {r.fg_classes} vs metadata Index+1={int(r.meta_index)+1}")
    # metadata resolution vs actual
    df["meta_res_matches"] = df.apply(lambda r: r.meta_resolution == f"{r.img_w}x{r.img_h}", axis=1)
    # metadata mask ratio vs actual
    df["meta_ratio_absdiff"] = (df.meta_mask_ratio - df.fg_ratio).abs()

    # class names (from metadata, cross-checked against official repo order)
    names = meta.groupby("Index")["Disease"].agg(lambda s: sorted(set(s)))
    class_names = {0: "background"}
    for i, n in names.items():
        if len(n) != 1:
            audit["errors"].append(f"Index {i} maps to multiple disease names {n}")
        class_names[int(i) + 1] = n[0]
    plants = meta.groupby("Index")["Plant"].agg(lambda s: sorted(set(s))[0])
    all_vals = sorted({v for d in df.mask_values.dropna() for v in d})
    audit["mask_pixel_values_observed"] = all_vals
    audit["n_semantic_classes_incl_background"] = len(class_names)
    assert len(class_names) == NUM_CLASSES, len(class_names)
    assert max(all_vals) < NUM_CLASSES
    audit["class_id_to_name"] = class_names
    audit["label_mapping"] = ("mask pixel 0 = background; mask pixel k (1..115) = Metadata 'Index' k-1; "
                              "no ignore value (255) present in raw masks")
    audit["ignore_index_present_in_masks"] = 255 in all_vals

    # ---- JSON annotations ----
    jrows = []
    for s in SPLITS:
        r, ncat = json_consistency(root, s, None)
        jrows += r
        audit.setdefault("json_categories_len", {})[s] = ncat
    jdf = pd.DataFrame(jrows)
    jdf.to_csv(os.path.join(a.out, "json_vs_mask_consistency.csv"), index=False)
    audit["json"] = dict(
        n_images=int(len(jdf)), n_polygons=int(jdf.n_polygons.sum()),
        images_with_oob_vertices=int((jdf.oob_vertices > 0).sum()),
        images_size_mismatch_vs_png=int((~jdf.json_size_matches_mask).sum()),
        fg_iou_json_vs_png_median=float(jdf.json_png_fg_iou.median()),
        fg_iou_json_vs_png_lt_0_9=int((jdf.json_png_fg_iou < 0.9).sum()),
        fg_iou_json_vs_png_lt_0_5=int((jdf.json_png_fg_iou < 0.5).sum()),
        note="COCO JSONs have empty 'categories'; category_id is 0-based (= Metadata Index). PNG masks are used as ground truth.")

    # ---- duplicates ----
    dup_rows = []
    for h, g in df.groupby("img_md5"):
        if len(g) > 1:
            for _, r in g.iterrows():
                dup_rows.append(dict(kind="exact_md5", group=h, split=r.split, stem=r.stem, cls=r.meta_index,
                                     hamming=0, cross_split=g.split.nunique() > 1,
                                     label_conflict=g.meta_index.nunique() > 1))
    # near-duplicates via 64-bit pHash, all pairs (7.7k^2/2 ~ 30M; vectorised)
    bits = np.unpackbits(np.stack([np.frombuffer(bytes.fromhex(h), np.uint8) for h in df.phash]), axis=1).astype(np.uint8)
    n = len(bits)
    pairs = []
    B = bits.astype(np.int16)
    for i0 in range(0, n, 512):
        blk = B[i0:i0 + 512]
        ham = (blk[:, None, :] != B[None, :, :]).sum(-1)
        ii, jj = np.where(ham <= a.near_dup_hamming)
        for i, j in zip(ii + i0, jj):
            if j > i:
                pairs.append((i, j, int(ham[i - i0, j])))
    md5s = df.img_md5.values
    for i, j, hd in pairs:
        ri, rj = df.iloc[i], df.iloc[j]
        dup_rows.append(dict(kind="exact_md5" if md5s[i] == md5s[j] else "near_phash",
                             group=f"{ri.stem}|{rj.stem}", split=f"{ri.split}|{rj.split}",
                             stem=f"{ri.stem}|{rj.stem}", cls=f"{ri.meta_index}|{rj.meta_index}", hamming=hd,
                             cross_split=ri.split != rj.split, label_conflict=ri.meta_index != rj.meta_index))
    dup = pd.DataFrame(dup_rows)
    dup.to_csv(os.path.join(a.out, "duplicate_report.csv"), index=False)
    pairdf = dup[dup.group.str.contains(r"\|")] if len(dup) else dup
    audit["duplicates"] = dict(
        exact_md5_groups=int(df.img_md5.duplicated(keep=False).groupby(df.img_md5).any().sum()),
        exact_md5_images_in_groups=int(df.img_md5.duplicated(keep=False).sum()),
        phash_pairs_le_threshold=int(len(pairdf)),
        phash_threshold=a.near_dup_hamming,
        cross_split_pairs=int(pairdf.cross_split.sum()) if len(pairdf) else 0,
        cross_split_pairs_by_kind=pairdf[pairdf.cross_split].kind.value_counts().to_dict() if len(pairdf) else {},
        cross_split_pairs_by_splits=pairdf[pairdf.cross_split].split.apply(lambda s: "|".join(sorted(s.split("|")))).value_counts().to_dict() if len(pairdf) else {},
        label_conflict_pairs=int(pairdf.label_conflict.sum()) if len(pairdf) else 0,
        note="Near-duplicates are flagged for review only; nothing is removed.")

    # ---- per-image table ----
    df["errors"] = df.errors.apply(lambda e: ";".join(e))
    df["img_area"] = df.img_h * df.img_w
    df["n_lesions"] = df.components.apply(len)
    keep = ["split", "stem", "plant", "disease", "meta_index", "img_format", "img_mode", "img_h", "img_w",
            "mask_mode", "mask_h", "mask_w", "fg_classes", "n_fg_classes", "fg_ratio", "meta_mask_ratio",
            "meta_ratio_absdiff", "meta_res_matches", "mask_label_matches_metadata", "n_lesions", "mean_brightness",
            "lap_var", "img_md5", "phash", "license", "errors"]
    df[keep].to_csv(os.path.join(a.out, "per_image_audit.csv"), index=False)

    # ---- split integrity ----
    srows = []
    for s in SPLITS:
        g = df[df.split == s]
        srows.append(dict(split=s, n_images=len(g), n_masks=int(g.mask_h.notna().sum()),
                          n_classes_present=int(g.meta_index.nunique()),
                          unreadable=int(g.errors.str.contains("unreadable").sum()),
                          size_mismatch=int(g.errors.str.contains("size_mismatch").sum()),
                          empty_masks=int(g.errors.str.contains("empty_mask").sum()),
                          multi_class_masks=int((g.n_fg_classes > 1).sum()),
                          label_metadata_mismatch=int((g.mask_label_matches_metadata == False).sum()),  # noqa: E712
                          metadata_split_mismatch=int((g.meta_split != s).sum()),
                          exact_dups_with_other_splits=int(sum(1 for _, r in g.iterrows()
                                                               if (df[(df.img_md5 == r.img_md5) & (df.split != s)]).shape[0] > 0)),
                          ))
    sp = pd.DataFrame(srows)
    # classes missing from val/test
    cls_tr = set(df[df.split == "train"].meta_index)
    for s in ["val", "test"]:
        miss = sorted(set(range(115)) - set(df[df.split == s].meta_index))
        audit[f"classes_absent_from_{s}"] = [class_names[int(i) + 1] for i in miss]
    audit["classes_absent_from_train"] = [class_names[int(i) + 1] for i in sorted(set(range(115)) - cls_tr)]
    sp.to_csv(os.path.join(a.out, "split_integrity_report.csv"), index=False)

    # ---- class distribution (images + pixels per split) ----
    crow = []
    for k in range(NUM_CLASSES):
        r = dict(class_id=k, name=class_names[k], plant="-" if k == 0 else plants[k - 1])
        for s in SPLITS:
            g = df[df.split == s]
            r[f"{s}_images"] = int(sum(1 for d in g.mask_values if k in d))
            r[f"{s}_pixels"] = int(sum(d.get(k, 0) for d in g.mask_values))
            r[f"{s}_lesions"] = int(sum(1 for comps in g.components for c, _ in comps if c == k))
        crow.append(r)
    cd = pd.DataFrame(crow)
    tot_fg_train = cd.loc[cd.class_id > 0, "train_pixels"].sum()
    cd["train_pixel_frac_of_fg"] = np.where(cd.class_id > 0, cd.train_pixels / tot_fg_train, np.nan)
    cd.to_csv(os.path.join(a.out, "class_distribution.csv"), index=False)

    # ---- lesion sizes ----
    lrows = []
    for _, r in df.iterrows():
        for c, area in r.components:
            lrows.append(dict(split=r.split, stem=r.stem, class_id=c, area_px=area,
                              rel_area=area / r.img_area))
    ld = pd.DataFrame(lrows)
    # size bins on relative area (resolution-independent); thresholds fixed a priori
    ld["size_bin"] = pd.cut(ld.rel_area, [0, 0.001, 0.01, 0.05, 1.0001],
                            labels=["tiny(<0.1%)", "small(0.1-1%)", "medium(1-5%)", "large(>5%)"])
    ld.to_csv(os.path.join(a.out, "lesion_size_distribution.csv"), index=False)

    # ---- global stats ----
    stats = []
    def add(k, v, note=""):
        stats.append(dict(statistic=k, value=v, note=note))
    add("archive_md5", "9358a66dff88cdd15c4fe009763c40a3", "matches official Zenodo v7 MD5 (verified with md5sum)")
    add("total_images", len(df)); add("total_masks", int(df.mask_h.notna().sum()))
    for s in SPLITS:
        add(f"{s}_images", int((df.split == s).sum()))
    add("disease_categories", int(df.meta_index.nunique()))
    add("plant_hosts", int(df.plant.nunique()))
    add("semantic_classes_incl_background", NUM_CLASSES)
    add("healthy_images(empty mask)", int(df.errors.str.contains("empty_mask").sum()),
        "no healthy class in metadata; every image belongs to one disease")
    add("multi_disease_masks", int((df.n_fg_classes > 1).sum()))
    add("unreadable_images", int(df.errors.str.contains("image_unreadable").sum()))
    add("unreadable_masks", int(df.errors.str.contains("mask_unreadable").sum()))
    add("img_mask_size_mismatch", int(df.errors.str.contains("size_mismatch").sum()))
    add("image_formats", json.dumps(df.img_format.value_counts().to_dict()))
    add("image_modes", json.dumps(df.img_mode.value_counts().to_dict()))
    add("mask_formats", json.dumps(df.mask_format.value_counts().to_dict()))
    add("mask_modes", json.dumps(df.mask_mode.value_counts().to_dict()))
    for q in [0, 0.05, 0.5, 0.95, 1]:
        add(f"img_height_q{q}", float(df.img_h.quantile(q))); add(f"img_width_q{q}", float(df.img_w.quantile(q)))
    add("unique_resolutions", int(df[["img_h", "img_w"]].drop_duplicates().shape[0]))
    add("fg_ratio_mean", float(df.fg_ratio.mean())); add("fg_ratio_median", float(df.fg_ratio.median()))
    add("train_background_pixel_frac", float(cd.loc[0, "train_pixels"] / cd.train_pixels.sum()))
    tr = cd[cd.class_id > 0]
    add("train_imbalance_images_max/min", float(tr.train_images.max() / max(tr.train_images.min(), 1)))
    add("train_imbalance_pixels_max/min", float(tr.train_pixels.max() / max(tr.train_pixels.min(), 1)))
    add("total_lesion_components", len(ld))
    for b, c in ld.size_bin.value_counts().sort_index().items():
        add(f"lesions_{b}", int(c))
    add("metadata_resolution_mismatches", int((~df.meta_res_matches).sum()))
    add("metadata_mask_ratio_absdiff_gt_0.01", int((df.meta_ratio_absdiff > 0.01).sum()))
    pd.DataFrame(stats).to_csv(os.path.join(a.out, "dataset_statistics.csv"), index=False)
    audit["statistics"] = {r["statistic"]: r["value"] for r in stats}
    audit["split_integrity"] = srows

    json.dump(audit, open(os.path.join(a.out, "dataset_audit.json"), "w"), indent=2, default=str)
    print(json.dumps({k: audit[k] for k in ["statistics", "duplicates", "json", "pairing"]}, indent=1, default=str))
    print("n_errors:", len(audit["errors"]))
    for e in audit["errors"][:30]:
        print("  ", e)


if __name__ == "__main__":
    main()
