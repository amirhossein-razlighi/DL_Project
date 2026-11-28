"""Probe models on frozen embeddings: ridge and a small MLP (helpers for scripts/run_probes.py)."""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn


def ad_mae(adv_ids, y_true, y_pred):
    """MAE in log space after averaging predictions per ad (what write_predictions + evaluate will see)."""
    df = pd.DataFrame({"a": adv_ids, "t": y_true, "p": y_pred}).groupby("a").agg(t=("t", "first"), p=("p", "mean"))
    return float(np.abs(df["t"] - df["p"]).mean())


def standardize(train, *others):
    """Standardize with train mean/std; returns [train, *others] transformed."""
    mu, sd = train.mean(0, keepdims=True), train.std(0, keepdims=True)
    sd[sd == 0] = 1.0
    return [(a - mu) / sd for a in (train, *others)]


def fit_ridge(x_tr, y_tr, alpha):
    return Ridge(alpha=alpha).fit(x_tr, y_tr)


class MLP(nn.Module):
    def __init__(self, d_in, hidden=(512, 256), dropout=0.15):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict(model, x, device, bs=4096):
    model.eval()
    return torch.cat([model(x[i:i + bs].to(device)).cpu() for i in range(0, len(x), bs)]).numpy()


def train_mlp(x_tr, y_tr, x_va, y_va, ids_va, lr, wd, epochs, patience, hidden, dropout, device, batch_size=512, seed=42):
    """AdamW + cosine LR + early stopping on per-ad val MAE (log).

    The net predicts the residual around the train mean of y (model.y_mean; add it back).
    Returns (model with best weights, curve rows, best val MAE).
    """
    torch.manual_seed(seed)
    x_tr, y_tr = torch.as_tensor(x_tr, dtype=torch.float32), torch.as_tensor(y_tr, dtype=torch.float32)
    x_va = torch.as_tensor(x_va, dtype=torch.float32)
    y_mean = float(y_tr.mean())
    model = MLP(x_tr.shape[1], hidden, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(x_tr) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, curve = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        tot = 0.0
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            xb, yb = x_tr[b].to(device), y_tr[b].to(device)
            loss = nn.functional.smooth_l1_loss(model(xb) + y_mean, yb, beta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        val = ad_mae(ids_va, y_va, predict(model, x_va, device) + y_mean)
        curve.append({"epoch": ep, "train_loss": tot / len(x_tr), "val_mae_log": val})
        if val < best:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.y_mean = y_mean
    return model, curve, best
