"""late_fusion_plr: fine-tuned timm image backbone (CLIP) + deep tabular branch (PLR numeric embeddings,
categorical embeddings, identity embeddings with UNKNOWN dropout -> 3x512 MLP), concat -> MLP head.

The existing `late_fusion` is untouched. The tabular branch reuses `DeepFusion` (src/models/tabular_deep.py) in its
MLP form without the image token; this subclass just returns the 512-d hidden features instead of a scalar.
Input `tab` is the packed matrix from src/data/plr_features.py::PLRTabPreprocessor.
"""
import torch
from torch import nn

from src.models.image_models import make_backbone, make_mlp
from src.models.tabular_deep import DeepFusion


class PLRTabEncoder(DeepFusion):
    def __init__(self, n_num, cat_sizes, id_sizes, d=16, mlp_width=512, mlp_layers=3, mlp_drop=0.2, id_drop=0.4,
                 plr_sigma=0.1):
        super().__init__(n_num=n_num, cat_sizes=cat_sizes, id_sizes=id_sizes, img_dim=None, num_emb="plr", d=d,
                         backbone="mlp", mlp_width=mlp_width, mlp_layers=mlp_layers, mlp_drop=mlp_drop,
                         id_drop=id_drop, plr_sigma=plr_sigma)
        self.n_num, self.n_cat = n_num, len(cat_sizes)
        self.out_dim = mlp_width

    def features(self, tab):
        n, c = self.n_num, self.n_cat
        xnum, xmiss = tab[:, :n].float(), tab[:, n:2 * n] > 0.5
        xcat, xid = tab[:, 2 * n:2 * n + c].long(), tab[:, 2 * n + c:].long()
        B = xnum.shape[0]
        t = self.num(xnum)
        t = torch.where(xmiss.unsqueeze(-1), self.miss.expand(B, -1, -1), t)
        toks = [t] + [e(xcat[:, i]).unsqueeze(1) for i, e in enumerate(self.cat_emb)]
        if self.training and self.id_drop > 0:  # same identity-dropout rule as DeepFusion.forward
            xid = xid.clone()
            drop_g = torch.rand(B, device=xnum.device) < self.id_drop
            drop_m = drop_g & (torch.rand(B, device=xnum.device) < 0.5) | (torch.rand(B, device=xnum.device) < self.id_drop * 0.25)
            xid[drop_m, 0] = 0
            xid[drop_g, 1] = 0
        toks += [e(xid[:, i]).unsqueeze(1) for i, e in enumerate(self.id_emb)]
        x = torch.cat(toks, 1)
        return self.mlp[:-1](x.flatten(1))  # everything but the final Linear(w, 1)


class LateFusionPLR(nn.Module):
    """concat(image features, PLR tabular features) -> MLP head. `image_dropout` zeroes the image features of a
    random fraction of samples during training (so the model keeps using the table)."""
    kind = "both"

    def __init__(self, backbone_name, pretrained, image_size, tab_meta, head_hidden=256, dropout=0.1,
                 image_dropout=0.1, tab_d=16, id_drop=0.4):
        super().__init__()
        self.backbone = make_backbone(backbone_name, pretrained, image_size)
        self.tab_encoder = PLRTabEncoder(tab_meta["n_num"], tab_meta["cat_sizes"], tab_meta["id_sizes"], d=tab_d,
                                         id_drop=id_drop)
        self.head = make_mlp(self.backbone.num_features + self.tab_encoder.out_dim, head_hidden, 1, dropout)
        self.image_dropout = image_dropout

    def forward(self, img, tab):
        f_img = self.backbone(img)
        if self.training and self.image_dropout > 0:
            keep = (torch.rand(f_img.shape[0], 1, device=f_img.device) >= self.image_dropout).to(f_img.dtype)
            f_img = f_img * keep
        f_tab = self.tab_encoder.features(tab).to(f_img.dtype)
        return self.head(torch.cat([f_img, f_tab], dim=1)).squeeze(-1)
