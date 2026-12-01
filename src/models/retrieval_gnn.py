"""Retrieval-augmented graph attention for price regression (a multimodal TabR-style GNN).

Every ad is a node. Its representation h comes from the deep tabular encoder of src/models/tabular_deep.py
(PLR/PLE numeric embeddings + categorical + identity tokens with UNKNOWN dropout + one frozen-CLIP image token -> MLP).
Edges are built on the fly: each query ad is linked to its top-k nearest TRAINING ads in a learned key space, and a
graph-attention layer aggregates messages from those neighbours. A neighbour's message carries its representation, its
(standardised) log price, and the key difference to the query:

    k = W_k h,   a_j = softmax_j( -||k_q - k_j||^2 ),   v_j = W_v h_j + E_y(y_j) + T(k_q - k_j)
    y_hat = P( h_q + sum_j a_j v_j )

This follows the retrieval module of TabR (Gorishniy et al., 2023), here with a multimodal encoder. Leakage is controlled
by the caller through the candidate pool and masks (train ads only; never the query itself or its identical-photo group;
optionally no same-genmodel neighbours, see scripts/run_retrieval_gnn.py).
"""
import torch
from torch import nn

from src.models.tabular_deep import DeepFusion


class RetrievalGNN(nn.Module):
    def __init__(self, encoder_kwargs, d=256, k=32, pred_hidden=512, dropout=0.1):
        super().__init__()
        self.encoder = DeepFusion(**encoder_kwargs)
        width = self.encoder.mlp[-1].in_features
        self.encoder.mlp[-1] = nn.Identity()  # use the encoder's hidden features, not its scalar output
        self.proj = nn.Sequential(nn.Linear(width, d), nn.LayerNorm(d))
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.label = nn.Linear(1, d)
        self.diff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d, bias=False))
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, pred_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(pred_hidden, 1))
        self.k = k

    def encode(self, xnum, xmiss, xcat, xid, img):
        return self.proj(self.encoder(xnum, xmiss, xcat, xid, img))

    def forward(self, q, cand_keys, cand_fn, cand_y, mask=None, return_attention=False):
        """q: tuple of query inputs. cand_keys: [N, d] keys of the candidate pool (no grad; used for the search).
        cand_fn(idx) -> encoded candidates h [len(idx), d] WITH grad (only the selected neighbours are re-encoded).
        cand_y: [N] standardised labels of the candidates. mask: [B, N] bool, True = forbidden neighbour."""
        h = self.encode(*q)
        kq = self.key(h)
        with torch.no_grad():
            dist = torch.cdist(kq.detach().float(), cand_keys.float()) ** 2  # [B, N]
            if mask is not None:
                dist = dist.masked_fill(mask, float("inf"))
            idx = dist.topk(self.k, dim=1, largest=False).indices  # [B, k]
        flat = idx.reshape(-1)
        hj = cand_fn(flat).view(*idx.shape, -1)  # [B, k, d]
        kj = self.key(hj)
        s = -((kq.unsqueeze(1) - kj) ** 2).sum(-1)  # [B, k]
        a = torch.softmax(s, dim=1)
        v = self.value(hj) + self.label(cand_y[idx].unsqueeze(-1).to(hj.dtype)) + self.diff(kq.unsqueeze(1) - kj)
        out = self.pred(h + (a.unsqueeze(-1) * v).sum(1)).squeeze(-1)
        if return_attention:
            return out, idx, a
        return out
