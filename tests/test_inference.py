import torch
import torch.nn.functional as F

from src.evaluation.inference import predict_labels


def test_chunked_upsampling_equals_interpolate():
    torch.manual_seed(0)
    probs = torch.rand(1, 7, 13, 17).softmax(1)
    for hw in [(100, 77), (13, 17), (250, 31)]:
        ref = F.interpolate(probs, hw, mode="bilinear", align_corners=False).argmax(1)[0]
        got = predict_labels(probs, None, hw, ("none",), max_elems=7 * hw[1] * 3)["none"]  # forces many chunks
        assert (ref == got).float().mean() > 0.9999


def test_single_fusion_relabels_lesion_with_one_disease():
    probs = torch.zeros(1, 4, 4, 4)
    probs[0, 0] = 0.1
    probs[0, 2, :, :2] = 0.6   # disease 2 strong on left half
    probs[0, 3, :, 2:] = 0.5   # disease 3 slightly weaker on right half
    probs[0, 0, :, 2:] = 0.1
    out = predict_labels(probs, None, (4, 4), ("none", "single"))
    assert set(out["none"].unique().tolist()) == {2, 3}
    assert set(out["single"].unique().tolist()) == {2}
    assert ((out["single"] != 0) == (out["none"] != 0)).all()  # lesion area unchanged


def test_cls_fusion_uses_image_head():
    probs = torch.zeros(1, 4, 2, 2); probs[0, 1] = 1.0
    cls = torch.tensor([[0.1, 0.1, 0.8]])  # disease index 2 -> class 3
    assert set(predict_labels(probs, cls, (2, 2), ("cls",))["cls"].unique().tolist()) == {3}


def test_cls_modes_skipped_without_head_even_without_lesion():
    probs = torch.zeros(1, 4, 2, 2); probs[0, 0] = 1.0  # no lesion predicted
    out = predict_labels(probs, None, (2, 2), ("none", "single", "cls", "cls+pix"))
    assert set(out) == {"none", "single"}
