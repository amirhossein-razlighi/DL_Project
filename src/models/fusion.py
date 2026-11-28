"""Models that use the tabular features: tabular-only MLP, late fusion and FiLM fusion."""
import torch
from torch import nn

from src.models.image_models import make_backbone, make_mlp


def tab_mlp(tab_dim, hidden=128, dropout=0.1):
    """tab_dim -> 128 -> 128, used as the tabular encoder."""
    return nn.Sequential(nn.Linear(tab_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.ReLU())


class TabularMLP(nn.Module):
    """Tabular only (sanity check against XGBoost)."""
    kind = "tab"

    def __init__(self, tab_dim, hidden=128, dropout=0.1):
        super().__init__()
        self.encoder = tab_mlp(tab_dim, hidden, dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, img, tab):
        return self.head(self.encoder(tab)).squeeze(-1)


class LateFusion(nn.Module):
    """concat(image features, tabular features) -> MLP head. `image_dropout` zeroes the image
    features of a random fraction of the samples during training so the model can't ignore the table."""
    kind = "both"

    def __init__(self, backbone_name, pretrained, image_size, tab_dim, head_hidden=256, dropout=0.1,
                 tab_hidden=128, image_dropout=0.0):
        super().__init__()
        self.backbone = make_backbone(backbone_name, pretrained, image_size)
        self.tab_encoder = tab_mlp(tab_dim, tab_hidden, dropout)
        self.head = make_mlp(self.backbone.num_features + tab_hidden, head_hidden, 1, dropout)
        self.image_dropout = image_dropout

    def forward(self, img, tab):
        f_img = self.backbone(img)
        if self.training and self.image_dropout > 0:
            keep = (torch.rand(f_img.shape[0], 1, device=f_img.device) >= self.image_dropout).to(f_img.dtype)
            f_img = f_img * keep
        f_tab = self.tab_encoder(tab)
        return self.head(torch.cat([f_img, f_tab], dim=1)).squeeze(-1)


class FiLMFusion(nn.Module):
    """The tabular MLP predicts a per-channel gamma and beta that modulate the image features:
    f = f_img * (1 + gamma) + beta. The last layer starts at zero, so training begins as image-only."""
    kind = "both"

    def __init__(self, backbone_name, pretrained, image_size, tab_dim, head_hidden=256, dropout=0.1,
                 tab_hidden=128):
        super().__init__()
        self.backbone = make_backbone(backbone_name, pretrained, image_size)
        feat = self.backbone.num_features
        self.tab_encoder = tab_mlp(tab_dim, tab_hidden, dropout)
        self.film = nn.Linear(tab_hidden, 2 * feat)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.head = make_mlp(feat, head_hidden, 1, dropout)

    def forward(self, img, tab):
        f_img = self.backbone(img)
        gamma, beta = self.film(self.tab_encoder(tab)).chunk(2, dim=1)
        return self.head(f_img * (1 + gamma) + beta).squeeze(-1)
