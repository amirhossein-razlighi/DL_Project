"""Image-only models: a timm backbone (feature extractor) plus a small regression head.

Every model in this project has `forward(img, tab)` and a `kind` attribute:
  "image" -> uses img only, "tab" -> uses tab only, "both" -> uses both.
Modules named `backbone` get the (lower) backbone learning rate; everything else is "head".
"""
import timm
import torch
from torch import nn


def make_backbone(name, pretrained, image_size):
    """timm model with the classifier removed (returns a feature vector)."""
    kwargs = {}
    if "vit" in name:  # ViTs need to know the input size (DINOv2 ViT-S/14 works at 224 or 112)
        kwargs["img_size"] = image_size
    return timm.create_model(name, pretrained=pretrained, num_classes=0, **kwargs)


def make_mlp(in_dim, hidden, out_dim, dropout=0.0):
    """hidden = 0 -> a single Linear layer, else Linear-ReLU-Dropout-Linear."""
    if not hidden:
        return nn.Linear(in_dim, out_dim)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))


class ImageRegressor(nn.Module):
    kind = "image"

    def __init__(self, backbone_name, pretrained, image_size, head_hidden=256, dropout=0.1):
        super().__init__()
        self.backbone = make_backbone(backbone_name, pretrained, image_size)
        self.head = make_mlp(self.backbone.num_features, head_hidden, 1, dropout)

    def forward(self, img, tab=None):
        return self.head(self.backbone(img)).squeeze(-1)
