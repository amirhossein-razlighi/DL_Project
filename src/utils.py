"""Small shared helpers (owned by the coordinator): seeding, device choice, writing predictions."""
import os
import random
import re

import numpy as np
import pandas as pd

SEED = 42
SPLIT_COLS = {"by_ad": "split_by_ad", "by_model": "split_by_model"}
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device(prefer=None):
    """'cuda' if available, else 'mps' (Apple GPU), else 'cpu'. `prefer` forces one."""
    import torch
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_predictions(adv_ids, y_true, y_pred, model_name, split, val=False, results_dir=None):
    """Write results/<model_name>_<split>.csv (or results/val/... when val=True) as in CONTRACTS.md.

    Inputs may have several rows per ad (one per image): predictions are averaged per ad (in log space).
    y_true / y_pred are log-prices. Returns the written path.
    """
    assert split in SPLIT_COLS, split
    assert re.fullmatch(r"[a-z0-9_]+", model_name), f"bad model name {model_name!r}"
    df = pd.DataFrame({"adv_id": list(map(str, adv_ids)),
                       "y_true": np.asarray(y_true, dtype=float),
                       "y_pred": np.asarray(y_pred, dtype=float)})
    df = df.groupby("adv_id", as_index=False, sort=True).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    assert np.isfinite(df[["y_true", "y_pred"]].to_numpy()).all(), "NaN/inf in predictions"
    out_dir = results_dir or os.path.join(REPO_ROOT, "results")
    if val:
        out_dir = os.path.join(out_dir, "val")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}_{split}.csv")
    df[["adv_id", "y_true", "y_pred"]].to_csv(path, index=False)
    return path
