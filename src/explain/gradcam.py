"""Grad-CAM for the image models (ResNet CNNs, timm ViTs, and fusion models).

The regression output (predicted log price) is the CAM target, so the heatmap shows which image regions
push the predicted price UP (positive gradient-weighted activation). For fusion models the tabular vector
of the ad is held fixed while the gradient is taken w.r.t. the image branch.
"""
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn
from torchvision import transforms as T

from src.data.datasets import IMAGENET_MEAN, IMAGENET_STD

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def eval_transform(cfg):
    """Eval transform used at test time: resize to a square, ToTensor, normalize (ImageNet or CLIP stats).
    train.py always uses ImageNet stats; `data.norm: clip` is honoured if a config sets it."""
    size = cfg["data"]["image_size"]
    mean, std = (CLIP_MEAN, CLIP_STD) if cfg["data"].get("norm") == "clip" else (IMAGENET_MEAN, IMAGENET_STD)
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])


class ImageOnly(nn.Module):
    """Wraps any model so forward(img) -> (B, 1); the tabular vector is fixed (used for fusion models)."""

    def __init__(self, model, tab=None):
        super().__init__()
        self.model, self.tab = model, tab

    def forward(self, img):
        tab = None if self.tab is None else self.tab.expand(img.shape[0], -1)
        return self.model(img, tab).reshape(-1, 1)


def vit_reshape_transform(backbone):
    """Token sequence (B, prefix + H*W, C) -> feature map (B, C, H, W); CLS/register tokens are dropped."""
    n_prefix = backbone.num_prefix_tokens
    h, w = backbone.patch_embed.grid_size  # 7x7 for B/32 at 224, 16x16 for /14 at 224

    def transform(x):
        x = x[:, n_prefix:, :]
        return x.reshape(x.shape[0], h, w, x.shape[2]).permute(0, 3, 1, 2)
    return transform


def target_layer_and_transform(model):
    """Last conv block for CNNs; last transformer block's norm1 (with token reshape) for ViTs."""
    bb = model.backbone
    if hasattr(bb, "blocks") and hasattr(bb, "patch_embed"):
        return bb.blocks[-1].norm1, vit_reshape_transform(bb)
    if hasattr(bb, "layer4"):
        return bb.layer4[-1], None
    raise ValueError(f"don't know the last conv/transformer block of {type(bb).__name__}")


def gradcam_maps(model, imgs, tabs=None):
    """imgs: (N,3,H,W) normalized tensor, tabs: (N,D) tensor or None.
    Returns (preds (N,), cams (N,H,W) in [0,1]). One image at a time so each gets its own tabular vector."""
    model.eval()
    layer, transform = target_layer_and_transform(model)
    preds, cams = [], []
    for i in range(len(imgs)):
        tab = None if tabs is None else tabs[i:i + 1]
        wrapped = ImageOnly(model, tab)
        x = imgs[i:i + 1]
        with GradCAM(model=wrapped, target_layers=[layer], reshape_transform=transform) as cam:
            maps = cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])
        with torch.no_grad():
            preds.append(wrapped(x).item())
        cams.append(maps[0])
    return np.array(preds), np.stack(cams)


def overlay(rgb_uint8, cam):
    """Heatmap on top of the photo (rgb_uint8: HxWx3, cam: HxW in [0,1])."""
    return show_cam_on_image(rgb_uint8.astype(np.float32) / 255.0, cam, use_rgb=True)
