"""Build data/ads_clean.parquet, data/images.parquet, data/splits.parquet.

    uv run python scripts/build_splits.py [--force] [--limit-ads N --out-dir data/smoke]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.clean import build_all  # noqa: E402
from src.data.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--limit-ads", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="overwrite existing splits.parquet")
    args = ap.parse_args()

    splits_path = os.path.join(args.out_dir, "splits.parquet")
    if os.path.exists(splits_path) and not args.force:
        sys.exit(f"{splits_path} exists; refusing to overwrite (use --force)")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Cleaning:")
    ads, images, splits = build_all(limit_ads=args.limit_ads)
    ads.to_parquet(os.path.join(args.out_dir, "ads_clean.parquet"), index=False)
    images.to_parquet(os.path.join(args.out_dir, "images.parquet"), index=False)
    splits.to_parquet(splits_path, index=False)

    print(f"\nFinal: {len(ads):,} ads, {len(images):,} images, {ads.maker.nunique()} makers, "
          f"{ads.genmodel_id.nunique()} genmodels")
    m = ads.merge(splits, on="adv_id")
    m["n_img"] = m["adv_id"].map(images.groupby("adv_id").size())
    for col in ["split_by_ad", "split_by_model"]:
        print(f"\n{col}:")
        for s in ["train", "val", "test"]:
            g = m[m[col] == s]
            print(f"  {s:<5s} ads {len(g):>7,d} ({len(g)/len(m):5.1%})  images {int(g.n_img.sum()):>7,d}"
                  f"  genmodels {g.genmodel_id.nunique():>4d}")
    print("\nMissing rates:")
    for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        print(f"  {c:<14s} {ads[c].isna().mean():6.1%}")
    print(f"\nWrote files to {args.out_dir}/")


if __name__ == "__main__":
    main()
