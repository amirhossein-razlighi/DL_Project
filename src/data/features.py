"""Tabular feature definitions and the shared preprocessor (fit on train only)."""
import json

import numpy as np

NUMERIC_FEATURES = [
    "age", "reg_year", "adv_year", "runned_miles", "engin_size", "engine_power", "annual_tax",
    "average_mpg", "top_speed", "seat_num", "door_num", "wheelbase", "height", "width", "length",
]
CATEGORICAL_FEATURES = ["bodytype", "gearbox", "fuel_type", "color"]
# identity features, NOT in the lists above; baselines may opt in to use them
ID_FEATURES = ["maker", "genmodel_id"]

MIN_CAT_COUNT = 20            # categories with fewer train ads -> "Other"
MISSING_IND_THRESHOLD = 0.02  # add <col>_missing indicator if train missing rate exceeds this


class TabularPreprocessor:
    """Numeric: median impute (+ missing indicator where useful) + standardize.
    Categorical: one-hot, NaN -> "Unknown", rare (<20 train ads) -> "Other"."""

    def __init__(self, numeric=None, categorical=None):
        self.numeric = list(numeric or NUMERIC_FEATURES)
        self.categorical = list(categorical or CATEGORICAL_FEATURES)
        self.fitted = False

    def fit(self, df):
        self.median, self.mean, self.std, self.indicator_cols = {}, {}, {}, []
        for c in self.numeric:
            s = df[c].astype(float)
            self.median[c] = float(s.median())
            filled = s.fillna(self.median[c])
            self.mean[c] = float(filled.mean())
            self.std[c] = float(filled.std()) or 1.0
            if s.isna().mean() > MISSING_IND_THRESHOLD:
                self.indicator_cols.append(c)
        self.categories = {}
        for c in self.categorical:
            vc = df[c].fillna("Unknown").value_counts()
            keep = sorted(k for k, n in vc.items() if n >= MIN_CAT_COUNT)
            self.categories[c] = keep + ["Other"]
        self.fitted = True
        return self

    @property
    def feature_names(self):
        names = list(self.numeric) + [c + "_missing" for c in self.indicator_cols]
        for c in self.categorical:
            names += [f"{c}={k}" for k in self.categories[c]]
        return names

    @property
    def dim(self):
        return len(self.feature_names)

    def transform(self, df):
        assert self.fitted, "call fit() first"
        cols = []
        for c in self.numeric:
            s = df[c].astype(float)
            cols.append(((s.fillna(self.median[c]) - self.mean[c]) / self.std[c]).to_numpy())
        for c in self.indicator_cols:
            cols.append(df[c].isna().astype(float).to_numpy())
        for c in self.categorical:
            v = df[c].fillna("Unknown")
            v = v.where(v.isin(set(self.categories[c])), "Other")
            for k in self.categories[c]:
                cols.append((v == k).astype(float).to_numpy())
        return np.stack(cols, axis=1).astype(np.float32)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def save(self, path):
        keys = ["numeric", "categorical", "median", "mean", "std", "indicator_cols", "categories"]
        with open(path, "w") as f:
            json.dump({k: getattr(self, k) for k in keys}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            state = json.load(f)
        p = cls(state["numeric"], state["categorical"])
        for k, v in state.items():
            setattr(p, k, v)
        p.fitted = True
        return p
