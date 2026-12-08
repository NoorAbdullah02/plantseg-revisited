import os

import numpy as np
import pytest
import torch

from src.datasets.plantseg import (IGNORE_INDEX, NUM_CLASSES, PlantSegEval, PlantSegTrain, build_manifest, load_image,
                                   load_mask)

ROOT = os.environ.get("PLANTSEG_ROOT", "/Research/PlantSeg/dataset")
pytestmark = pytest.mark.skipif(not os.path.isdir(ROOT), reason="dataset not present")


@pytest.fixture(scope="module")
def manifests():
    return {s: build_manifest(ROOT, s) for s in ("train", "val", "test")}


def test_split_sizes_and_disjoint(manifests):
    assert [len(manifests[s]) for s in ("train", "val", "test")] == [5367, 846, 1561]
    tr, va, te = (set(manifests[s].stem) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    for s, m in manifests.items():
        assert all(f"/images/{s}/" in p for p in m.img) and all(f"/annotations/{s}/" in p for p in m["mask"])


def test_all_classes_in_train(manifests):
    assert sorted(manifests["train"].meta_class.unique()) == list(range(1, NUM_CLASSES))


def test_exif_pairs_align(manifests):
    # the 8 EXIF-rotated images whose raw size mismatched their masks
    for s, st in [("train", "apple_rust_google_0065"), ("test", "tomato_early_blight_google_0000")]:
        m = manifests[s].set_index("stem").loc[st]
        assert load_image(m.img).shape[:2] == load_mask(m["mask"]).shape


def test_train_sample_shapes_and_labels(manifests):
    ds = PlantSegTrain(manifests["train"].head(16), crop=512)
    for i in range(len(ds)):
        x, y, c, w, yt = ds[i]
        assert w.numel() == 0 and yt.numel() == 0
        assert x.shape == (3, 512, 512) and y.shape == (512, 512) and x.dtype == torch.float32
        u = set(torch.unique(y).tolist())
        assert u <= {0, c, IGNORE_INDEX}, (u, c)


def test_eval_sample(manifests):
    ds = PlantSegEval(manifests["val"].head(4))
    for i in range(len(ds)):
        x, y, stem = ds[i]
        assert min(x.shape[1:]) <= 512 and y.max() < NUM_CLASSES


def test_dedup_exclusion_file(manifests):
    p = "results/audit/test_images_with_trainval_duplicates.csv"
    if os.path.exists(p):
        assert len(build_manifest(ROOT, "test", exclude_csv=p)) == 1561 - 230


def test_pixel_weight_map_size_and_boundary():
    from src.datasets.plantseg import pixel_weight_map
    m = np.zeros((100, 100), np.uint8)
    m[10:13, 10:13] = 5          # tiny lesion (9 px)
    m[40:90, 40:90] = 5          # large lesion (2500 px > 1% of 10000)
    m[0, :] = IGNORE_INDEX
    w = pixel_weight_map(m, size_w=1.0, size_ref=0.01)
    assert np.isclose(w[11, 11], 1 + min(np.sqrt(100 / 9) - 1, 4.0))
    assert w[60, 60] == 1.0 and w[30, 30] == 1.0 and w[0, 5] == 0.0
    wb = pixel_weight_map(m, bnd_w=2.0, bnd_px=1)
    assert wb[40, 60] == 3.0 and wb[65, 65] == 1.0 and wb[30, 30] == 1.0


def test_train_dataset_returns_weights_when_enabled(manifests):
    ds = PlantSegTrain(manifests["train"].head(2), crop=512, pixel_weights=dict(size_w=1.0, bnd_w=1.0))
    x, y, c, w, yt = ds[0]
    assert w.shape == y.shape and (w[y == IGNORE_INDEX] == 0).all() and w.max() >= 1


def test_train_dataset_returns_teacher_label_when_enabled(manifests, tmp_path):
    from PIL import Image
    m = manifests["train"].head(2)
    pdir = tmp_path / "pseudo"
    pdir.mkdir()
    for stem in m.stem:
        mask = load_mask(m.set_index("stem").loc[stem, "mask"])
        Image.fromarray((mask.astype(np.int64) * 0 + 7).astype(np.uint8)).save(pdir / f"{stem}.png")
    ds = PlantSegTrain(m, crop=512, pseudo_label_dir=str(pdir))
    x, y, c, w, yt = ds[0]
    assert yt.shape == y.shape
    assert set(torch.unique(yt).tolist()) <= {7, IGNORE_INDEX}
