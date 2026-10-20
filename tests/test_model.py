import torch

from src.datasets.plantseg import NUM_CLASSES
from src.models.segmentor import Segmentor


def test_output_has_116_channels_and_every_class_is_reachable():
    m = Segmentor("convnext_atto", num_classes=NUM_CLASSES, pretrained=False, cls_head=True).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 64, 96))
    assert out["seg"].shape == (1, NUM_CLASSES, 64, 96)
    assert out["cls"].shape == (1, NUM_CLASSES - 1)
    # every class can be the argmax: set the classifier bias so class k dominates, for all k
    for k in range(NUM_CLASSES):
        with torch.no_grad():
            m.decode.cls.weight.zero_(); m.decode.cls.bias.fill_(0.0); m.decode.cls.bias[k] = 10.0
            assert (m(torch.randn(1, 3, 32, 32))["seg"].argmax(1) == k).all()


def test_training_mode_returns_lowres_logits_and_aux():
    m = Segmentor("convnext_atto", num_classes=NUM_CLASSES, pretrained=False).train()
    out = m(torch.randn(2, 3, 64, 64))
    assert out["seg"].shape[1] == NUM_CLASSES and out["aux"].shape[1] == NUM_CLASSES and out["size"] == (64, 64)
