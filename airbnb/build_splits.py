"""Leakage-safe splits for the Airbnb data. Unit = group: listings linked by the SAME host_id or a byte-identical photo
(union-find over both), so a host's listings and reused/relisted photos never straddle two splits.

  split_random : random 70/15/15 over groups (seed 42).
  split_by_hood: 12% of neighbourhoods (neighbourhood_cleansed, seed 42) go entirely to test and a further 12% entirely
                 to val; the rest is train. Unlike the car project, val is ALSO neighbourhood-disjoint. A group that
                 spans neighbourhoods of different parts keeps only its members in the highest-priority part
                 (test > val > train); the other members get "drop" (counted in the README).
Writes splits.parquet (adv_id, split_random, split_by_hood) and airbnb/SPLITS_FINGERPRINT.txt
(md5 of splits.sort_values("adv_id").to_csv(index=False)).
"""
import hashlib
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
HOOD_FRAC = 0.12


def groups_of(ads, imgs):
    """Union-find over host_id and photo md5 -> group id per ad."""
    ids = ads["adv_id"].tolist()
    idx = {a: i for i, a in enumerate(ids)}
    parent = list(range(len(ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for key in (ads["host_id"].to_numpy(), imgs.set_index("adv_id").loc[ids, "md5"].to_numpy()):
        first = {}
        for i, k in enumerate(key):
            if k in first:
                union(i, first[k])
            else:
                first[k] = i
    return pd.Series([find(i) for i in range(len(ids))], index=ids)


def fingerprint(splits):
    return hashlib.md5(splits.sort_values("adv_id").to_csv(index=False).encode()).hexdigest()


def build_splits(ads, imgs, out_dir=None):
    out_dir = out_dir or os.path.join(ROOT, "data", "airbnb")
    g = groups_of(ads, imgs)
    gid = g.loc[ads["adv_id"]].to_numpy()
    rng = np.random.default_rng(SEED)
    ug = np.array(sorted(set(gid)))
    # random split over groups
    perm = rng.permutation(ug)
    n = len(perm)
    part = {x: "train" for x in perm[: int(0.70 * n)]}
    part.update({x: "val" for x in perm[int(0.70 * n): int(0.85 * n)]})
    part.update({x: "test" for x in perm[int(0.85 * n):]})
    split_random = pd.Series([part[x] for x in gid], index=ads["adv_id"])
    # held-out neighbourhoods
    hoods = np.array(sorted(ads["neighbourhood"].unique()))
    rng2 = np.random.default_rng(SEED)
    pick = rng2.permutation(hoods)
    k = max(2, int(round(HOOD_FRAC * len(hoods))))
    test_h, val_h = set(pick[:k]), set(pick[k: 2 * k])
    hood_part = ads["neighbourhood"].map(lambda h: "test" if h in test_h else ("val" if h in val_h else "train"))
    rank = {"test": 2, "val": 1, "train": 0}
    df = pd.DataFrame({"adv_id": ads["adv_id"].to_numpy(), "gid": gid, "hp": hood_part.to_numpy()})
    df["r"] = df["hp"].map(rank)
    top = df.groupby("gid")["r"].transform("max")
    split_by_hood = np.where(df["r"] == top, df["hp"], "drop")
    # train part: nothing else to do (hoods are the unit); `drop` only removes cross-hood group members
    splits = pd.DataFrame({"adv_id": ads["adv_id"].to_numpy(), "split_random": split_random.to_numpy(),
                           "split_by_hood": split_by_hood})
    splits.to_parquet(os.path.join(out_dir, "splits.parquet"))
    fp = fingerprint(splits)
    with open(os.path.join(ROOT, "airbnb", "SPLITS_FINGERPRINT.txt"), "w") as f:
        f.write(fp + "\n")
    print("splits fingerprint:", fp)
    print("held-out neighbourhoods  test:", sorted(map(str, test_h)), " val:", sorted(map(str, val_h)))
    print(splits["split_random"].value_counts().to_dict(), splits["split_by_hood"].value_counts().to_dict())
    print("largest group:", int(pd.Series(gid).value_counts().max()), "listings; groups:", len(ug))
    return splits
