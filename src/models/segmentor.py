"""Encoder-decoder segmentor: timm backbone (hierarchical CNN or plain ViT with simple pyramid) + UPerNet head.

Optional components (each switched by config so ablations are exact):
  aux_head    : FCN auxiliary head on stage-3 features (as mmseg UPerNet configs, loss weight 0.4)
  cls_head    : image-level disease classifier on pooled last-stage features (H1: single-disease prior)
  hier_head   : image-level disease NAME (71) + HOST (34) heads on the same pooled features (P1); decoded to a flat
                115-class prediction through the taxonomy's legality mask in src/datasets/taxonomy.py
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UPerHead(nn.Module):
    def __init__(self, in_chs, ch=512, num_classes=116, pool_scales=(1, 2, 3, 6), dropout=0.1):
        super().__init__()
        self.ppm = nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(s), conv_bn_relu(in_chs[-1], ch, 1)) for s in pool_scales])
        self.bottleneck = conv_bn_relu(in_chs[-1] + len(pool_scales) * ch, ch)
        self.lateral = nn.ModuleList([conv_bn_relu(c, ch, 1) for c in in_chs[:-1]])
        self.fpn = nn.ModuleList([conv_bn_relu(ch, ch) for _ in in_chs[:-1]])
        self.fuse = conv_bn_relu(len(in_chs) * ch, ch)
        self.drop = nn.Dropout2d(dropout)
        self.cls = nn.Conv2d(ch, num_classes, 1)

    def forward(self, feats, return_feat=False):
        x = feats[-1]
        psp = [x] + [F.interpolate(p(x), x.shape[2:], mode="bilinear", align_corners=False) for p in self.ppm]
        lat = [l(f) for l, f in zip(self.lateral, feats[:-1])] + [self.bottleneck(torch.cat(psp, 1))]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], lat[i - 1].shape[2:], mode="bilinear", align_corners=False)
        outs = [self.fpn[i](lat[i]) for i in range(len(lat) - 1)] + [lat[-1]]
        outs = [outs[0]] + [F.interpolate(o, outs[0].shape[2:], mode="bilinear", align_corners=False) for o in outs[1:]]
        feat = self.fuse(torch.cat(outs, 1))
        logits = self.cls(self.drop(feat))
        return (logits, feat) if return_feat else logits


class FCNHead(nn.Module):
    def __init__(self, cin, ch=256, num_classes=116):
        super().__init__()
        self.conv = conv_bn_relu(cin, ch)
        self.drop = nn.Dropout2d(0.1)
        self.cls = nn.Conv2d(ch, num_classes, 1)

    def forward(self, x):
        return self.cls(self.drop(self.conv(x)))


class ViTPyramid(nn.Module):
    """Plain-ViT backbone -> 4-level pyramid (strides 4/8/16/32) via deconv/pool (ViTDet-style simple FPN)."""

    def __init__(self, name, pretrained, out_indices, grad_ckpt=False, drop_path=0.0):
        super().__init__()
        self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path,
                                     dynamic_img_size=True)
        if grad_ckpt:
            self.vit.set_grad_checkpointing(True)
        self.out_indices = out_indices
        d = self.vit.embed_dim
        self.up4 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, 2), nn.BatchNorm2d(d // 2), nn.GELU(),
                                 nn.ConvTranspose2d(d // 2, d // 4, 2, 2))
        self.up8 = nn.ConvTranspose2d(d, d // 2, 2, 2)
        self.id16 = nn.Identity()
        self.down32 = nn.MaxPool2d(2)
        self.channels = [d // 4, d // 2, d, d]

    def forward(self, x):
        fs = self.vit.forward_intermediates(x, indices=self.out_indices, intermediates_only=True)
        return [self.up4(fs[0]), self.up8(fs[1]), self.id16(fs[2]), self.down32(fs[3])]


class HFSegFormer(nn.Module):
    """SegFormer (Xie et al. 2021) encoder + its all-MLP decoder from HF transformers ('nvidia/mit-bX' ImageNet weights).
    Exposes backbone/decode attributes so param_groups can give the decoder the 10x head learning rate (mmseg recipe)."""

    def __init__(self, name, num_classes, pretrained, grad_ckpt):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            m = SegformerForSemanticSegmentation.from_pretrained(name, num_labels=num_classes, ignore_mismatched_sizes=True)
        else:
            m = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(name, num_labels=num_classes))
        if grad_ckpt:
            m.gradient_checkpointing_enable()
        self.backbone, self.decode = m.segformer, m.decode_head

    def forward(self, x):
        hs = self.backbone(x, output_hidden_states=True).hidden_states
        return self.decode(hs)


class Segmentor(nn.Module):
    def __init__(self, backbone, num_classes=116, pretrained=True, head_ch=512, aux=True, cls_head=False,
                 grad_ckpt=False, drop_path=0.3, vit_indices=None, hier_head=False, hier_sizes=None):
        super().__init__()
        self.hier_head = False
        self.hf = False
        if backbone.startswith("hf_segformer:"):
            hfm = HFSegFormer(backbone.split(":", 1)[1], num_classes, pretrained, grad_ckpt)
            # register encoder as `backbone` and decoder as `decode` only (so param_groups sees the right prefixes)
            self.hf, self.backbone, self.decode, self.aux, self.cls_head = True, hfm.backbone, hfm.decode, None, None
            self.name_head = self.host_head = None
            return
        self.is_vit = vit_indices is not None
        if self.is_vit:
            self.backbone = ViTPyramid(backbone, pretrained, vit_indices, grad_ckpt, drop_path)
            chs = self.backbone.channels
        else:
            self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                              drop_path_rate=drop_path, out_indices=(0, 1, 2, 3))
            if grad_ckpt:
                self.backbone.set_grad_checkpointing(True)
            chs = self.backbone.feature_info.channels()
        self.decode = UPerHead(chs, head_ch, num_classes)
        self.aux = FCNHead(chs[2], 256, num_classes) if aux else None
        self.cls_head = nn.Sequential(nn.LayerNorm(chs[-1]), nn.Dropout(0.2), nn.Linear(chs[-1], num_classes - 1)) if cls_head else None
        self.name_head = self.host_head = None
        if hier_head:
            if hier_sizes is None:
                from src.datasets.taxonomy import hier_sizes as _hs
                hier_sizes = _hs()
            n_names, n_hosts = hier_sizes
            self.name_head = nn.Sequential(nn.LayerNorm(chs[-1]), nn.Dropout(0.2), nn.Linear(chs[-1], n_names))
            self.host_head = nn.Sequential(nn.LayerNorm(chs[-1]), nn.Dropout(0.2), nn.Linear(chs[-1], n_hosts))
            self.hier_head = True

    def forward(self, x):
        H, W = x.shape[2:]
        if self.hf:
            seg = self.decode(self.backbone(x, output_hidden_states=True).hidden_states)
            return {"seg": seg, "size": (H, W)} if self.training else \
                {"seg": F.interpolate(seg, (H, W), mode="bilinear", align_corners=False)}
        feats = self.backbone(x)
        seg = self.decode(feats)
        if self.training:
            # low-resolution logits; SegLoss upsamples to (H, W) inside a checkpoint to save memory (identical math)
            out = {"seg": seg, "size": (H, W)}
            if self.aux is not None:
                out["aux"] = self.aux(feats[2])
        else:
            out = {"seg": F.interpolate(seg, (H, W), mode="bilinear", align_corners=False)}
        if self.cls_head is not None or self.hier_head:
            pooled = feats[-1].float().mean((2, 3))
            if self.cls_head is not None:
                out["cls"] = self.cls_head(pooled)   # 115 disease logits (index = class_id - 1)
            if self.hier_head:
                out["name"] = self.name_head(pooled)  # 71 disease-name logits (no background)
                out["host"] = self.host_head(pooled)  # 34 host logits
        return out


def param_groups(model, lr, wd, backbone_lr_mult=1.0, layer_decay=None):
    """AdamW groups: no weight decay on norms/biases; backbone lr scaled; optional layer-wise lr decay for ConvNeXt/ViT."""
    groups = {}
    num_layers = 12
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or n.endswith(".bias") or "pos_embed" in n or "cls_token" in n or "reg_token" in n
        scale = 1.0
        if n.startswith("backbone."):
            scale = backbone_lr_mult
            if layer_decay is not None:
                lid = _layer_id(n, num_layers)
                scale *= layer_decay ** (num_layers + 1 - lid)
        key = (no_wd, round(scale, 6))
        g = groups.setdefault(key, {"params": [], "weight_decay": 0.0 if no_wd else wd, "lr": lr * scale, "lr_scale": scale})
        g["params"].append(p)
    return list(groups.values())


def _layer_id(name, num_layers):
    """ConvNeXt (mmseg 'stage_wise' style mapped to 12 ids) / ViT blocks."""
    if "stem" in name or "patch_embed" in name or "pos_embed" in name or "cls_token" in name or "reg_token" in name:
        return 0
    if ".stages_" in name or ".stages." in name:
        import re
        m = re.search(r"stages[._](\d+)", name)
        s = int(m.group(1))
        b = re.search(r"blocks\.(\d+)", name)
        if s in (0, 1):
            return s + 1
        if s == 2:
            return 3 + (int(b.group(1)) // 3 if b else 0)
        return num_layers
    import re
    b = re.search(r"blocks\.(\d+)\.", name)
    if b:
        return int(b.group(1)) + 1
    return num_layers + 1
