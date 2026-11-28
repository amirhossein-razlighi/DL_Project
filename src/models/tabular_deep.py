"""Deep tabular / fusion models: numerical embeddings (PLE, PLR), categorical + identity embeddings,
FT-Transformer or MLP backbone, optional frozen-CLIP image token. Written from
Gorishniy et al. 2021 (FT-Transformer) and 2022 (embeddings for numerical features)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PLEEmbedding(nn.Module):
    """Piecewise-linear encoding with train-quantile bins, then a per-feature linear layer (+ReLU)."""

    def __init__(self, edges, d, act=True):
        super().__init__()
        # edges: [F, B+1] (non-decreasing; degenerate bins get width ~0)
        self.register_buffer("lo", edges[:, :-1].contiguous())
        self.register_buffer("w", (edges[:, 1:] - edges[:, :-1]).clamp_min(1e-6))
        n_f, n_b = self.lo.shape
        self.weight = nn.Parameter(torch.randn(n_f, n_b, d) / math.sqrt(n_b))
        self.bias = nn.Parameter(torch.zeros(n_f, d))
        self.act = act

    def forward(self, x):  # x [B,F]
        enc = ((x.unsqueeze(-1) - self.lo) / self.w)  # [B,F,nb]
        nb = enc.shape[-1]
        enc = torch.cat([enc[..., :1].clamp(max=1.0), enc[..., 1:nb - 1].clamp(0, 1), enc[..., nb - 1:].clamp(min=0)], -1) \
            if nb > 2 else enc.clamp(0, 1)
        out = torch.einsum("bfk,fkd->bfd", enc, self.weight) + self.bias
        return F.relu(out) if self.act else out


class PLREmbedding(nn.Module):
    """Periodic embedding: [sin(2 pi c x), cos(2 pi c x)] with trainable frequencies, per-feature linear, ReLU."""

    def __init__(self, n_f, d, k=16, sigma=0.1):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_f, k) * sigma)
        self.weight = nn.Parameter(torch.randn(n_f, 2 * k, d) / math.sqrt(2 * k))
        self.bias = nn.Parameter(torch.zeros(n_f, d))

    def forward(self, x):
        z = 2 * math.pi * self.freq * x.unsqueeze(-1)
        z = torch.cat([torch.sin(z), torch.cos(z)], -1)
        return F.relu(torch.einsum("bfk,fkd->bfd", z, self.weight) + self.bias)


class Block(nn.Module):
    def __init__(self, d, heads, ffn_mult, attn_drop, ffn_drop, resid_drop, first):
        super().__init__()
        self.first = first
        self.n1 = nn.Identity() if first else nn.LayerNorm(d)  # FT-T: no norm before the first attention
        self.attn = nn.MultiheadAttention(d, heads, dropout=attn_drop, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, int(d * ffn_mult)), nn.GELU(), nn.Dropout(ffn_drop),
                                nn.Linear(int(d * ffn_mult), d))
        self.rd = nn.Dropout(resid_drop)

    def forward(self, x):
        h = self.n1(x)
        x = x + self.rd(self.attn(h, h, h, need_weights=False)[0])
        return x + self.rd(self.ff(self.n2(x)))


class DeepFusion(nn.Module):
    """tokens = numeric (PLE/PLR) + categorical [+ identity] [+ image] -> FT-Transformer (CLS) or MLP -> 1.

    Missing numeric values: the token is replaced by a learned per-feature 'missing' vector.
    Identity tokens (maker, genmodel): index 0 = UNKNOWN; in training each is replaced by UNKNOWN at random
    (identity dropout). Image token: Linear(LayerNorm-free standardized CLIP) -> d; in training replaced by a
    learned 'no image' vector with probability p_img.
    """

    def __init__(self, n_num, cat_sizes, id_sizes=None, img_dim=None, edges=None, num_emb="plr", d=64,
                 n_layers=3, heads=4, ffn_mult=2.0, attn_drop=0.1, ffn_drop=0.1, resid_drop=0.0,
                 backbone="ft", mlp_width=512, mlp_layers=3, mlp_drop=0.2, id_drop=0.4, p_img=0.1,
                 plr_k=16, plr_sigma=0.1, n_img_tokens=1):
        super().__init__()
        self.d, self.backbone, self.id_drop, self.p_img = d, backbone, id_drop, p_img
        self.num = PLEEmbedding(edges, d) if num_emb == "ple" else PLREmbedding(n_num, d, plr_k, plr_sigma)
        self.miss = nn.Parameter(torch.randn(n_num, d) * 0.02)
        self.cat_emb = nn.ModuleList([nn.Embedding(n, d) for n in cat_sizes])
        self.id_emb = nn.ModuleList([nn.Embedding(n, d) for n in (id_sizes or [])])
        self.use_img = img_dim is not None
        n_tok = n_num + len(cat_sizes) + len(self.id_emb)
        if self.use_img:
            self.n_img_tokens = n_img_tokens
            self.img_proj = nn.Linear(img_dim, d * n_img_tokens)
            self.no_img = nn.Parameter(torch.randn(n_img_tokens, d) * 0.02)
            n_tok += n_img_tokens
        for e in list(self.cat_emb) + list(self.id_emb):
            nn.init.normal_(e.weight, std=0.05)
        if backbone == "ft":
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.blocks = nn.ModuleList([Block(d, heads, ffn_mult, attn_drop, ffn_drop, resid_drop, i == 0)
                                         for i in range(n_layers)])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
        else:
            layers, w_in = [nn.LayerNorm(n_tok * d)], n_tok * d
            for _ in range(mlp_layers):
                layers += [nn.Linear(w_in, mlp_width), nn.ReLU(), nn.Dropout(mlp_drop)]
                w_in = mlp_width
            self.mlp = nn.Sequential(*layers, nn.Linear(w_in, 1))

    def forward(self, xnum, xmiss, xcat, xid=None, img=None):
        B = xnum.shape[0]
        t = self.num(xnum)
        t = torch.where(xmiss.unsqueeze(-1), self.miss.expand(B, -1, -1), t)
        toks = [t] + [e(xcat[:, i]).unsqueeze(1) for i, e in enumerate(self.cat_emb)]
        if len(self.id_emb):
            if self.training and self.id_drop > 0:
                xid = xid.clone()
                drop_g = torch.rand(B, device=xnum.device) < self.id_drop        # genmodel
                drop_m = drop_g & (torch.rand(B, device=xnum.device) < 0.5) | (torch.rand(B, device=xnum.device) < self.id_drop * 0.25)  # maker (mostly with it)
                xid[drop_m, 0] = 0
                xid[drop_g, 1] = 0
            toks += [e(xid[:, i]).unsqueeze(1) for i, e in enumerate(self.id_emb)]
        if self.use_img:
            z = self.img_proj(img).view(B, self.n_img_tokens, self.d)
            if self.training and self.p_img > 0:
                z = torch.where((torch.rand(B, device=xnum.device) < self.p_img).view(B, 1, 1), self.no_img.expand(B, -1, -1), z)
            toks.append(z)
        x = torch.cat(toks, 1)
        if self.backbone == "ft":
            x = torch.cat([self.cls.expand(B, -1, -1), x], 1)
            for b in self.blocks:
                x = b(x)
            return self.head(x[:, 0]).squeeze(-1)
        return self.mlp(x.flatten(1)).squeeze(-1)

    def param_groups(self, wd):
        """No weight decay on embeddings, biases, norms (FT-Transformer recipe)."""
        dec, nodec = [], []
        for n, p in self.named_parameters():
            if p.ndim >= 2 and ".weight" in n and not any(k in n for k in ("emb", "num.weight", "n1", "n2", "head.0")):
                dec.append(p)
            else:
                nodec.append(p)
        return [dict(params=dec, weight_decay=wd), dict(params=nodec, weight_decay=0.0)]
