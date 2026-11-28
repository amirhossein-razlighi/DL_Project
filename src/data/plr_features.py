"""Tabular preprocessing for the PLR tabular branch of `late_fusion_plr`.

Same recipe as scripts/run_deep_fusion.py (fit on the training rows only):
  numeric -> QuantileTransformer(normal) , NaN kept as a mask (the model swaps in a learned 'missing' vector)
  categorical -> index (NaN -> "Unknown", <20 train ads -> 0 = unseen/rare)
  identity (maker, genmodel_id) -> index, 0 = UNKNOWN (the model randomly drops identity during training)
`transform` packs everything into ONE float32 matrix so the existing dataset/trainer plumbing keeps working:
  [ xnum (n_num) | xmiss (n_num) | xcat (n_cat) | xid (2) ]   (integer columns are exact in float32)
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from src.data.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ID_COLS = ("maker", "genmodel_id")
SEED = 42


class PLRTabPreprocessor:
    def __init__(self):
        self.qt = None
        self.cat_vocab = None
        self.id_vocab = None

    def fit(self, df):
        x = df[NUMERIC_FEATURES].astype(float)
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(df)), output_distribution="normal",
                                      subsample=10 ** 9, random_state=SEED).fit(x)
        self.cat_vocab = []
        for c in CATEGORICAL_FEATURES:
            vc = df[c].fillna("Unknown").value_counts()
            self.cat_vocab.append({k: i + 1 for i, k in enumerate(sorted(k for k, n in vc.items() if n >= 20))})
        self.id_vocab = [{k: i + 1 for i, k in enumerate(sorted(df[c].unique()))} for c in ID_COLS]
        return self

    @property
    def n_num(self):
        return len(NUMERIC_FEATURES)

    @property
    def n_cat(self):
        return len(CATEGORICAL_FEATURES)

    @property
    def dim(self):
        return 2 * self.n_num + self.n_cat + len(ID_COLS)

    def meta(self):
        """Sizes the model needs (stored in the checkpoint config so the model can be rebuilt)."""
        return {"n_num": self.n_num, "cat_sizes": [len(v) + 1 for v in self.cat_vocab],
                "id_sizes": [len(v) + 1 for v in self.id_vocab]}

    def transform(self, df):
        z = self.qt.transform(df[NUMERIC_FEATURES].astype(float))
        miss = np.isnan(z)
        xnum = np.nan_to_num(z, nan=0.0).clip(-5, 5)
        xcat = np.stack([df[c].fillna("Unknown").map(v).fillna(0).astype(int).to_numpy()
                         for c, v in zip(CATEGORICAL_FEATURES, self.cat_vocab)], 1)
        xid = np.stack([df[c].map(v).fillna(0).astype(int).to_numpy() for c, v in zip(ID_COLS, self.id_vocab)], 1)
        return np.concatenate([xnum, miss.astype(np.float32), xcat, xid], 1).astype(np.float32)

    def save(self, path):
        with open(path, "wb") as f:  # pickle (the quantile transformer is not JSON-friendly)
            pickle.dump({"qt": self.qt, "cat_vocab": self.cat_vocab, "id_vocab": self.id_vocab}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        pre = cls()
        pre.qt, pre.cat_vocab, pre.id_vocab = d["qt"], d["cat_vocab"], d["id_vocab"]
        return pre
