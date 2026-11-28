"""PyTorch datasets for image, tabular and image+tabular models."""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_default_transforms(train, size=224):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                          T.ToTensor(), norm])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])


def load_tables(data_dir="data"):
    """Returns (ads_clean, images, splits) DataFrames."""
    d = data_dir if os.path.isabs(data_dir) else os.path.join(REPO_ROOT, data_dir)
    return (pd.read_parquet(f"{d}/ads_clean.parquet"), pd.read_parquet(f"{d}/images.parquet"),
            pd.read_parquet(f"{d}/splits.parquet"))


def _select(split_col, split, data_dir, subset=None):
    """Ads and images belonging to one split. `subset`: optional fn(ads_df) -> boolean mask to keep only some ads."""
    ads, images, splits = load_tables(data_dir)
    ads = ads.merge(splits[["adv_id", split_col]], on="adv_id")
    ads = ads[ads[split_col] == split].reset_index(drop=True)
    if subset is not None:
        ads = ads[subset(ads)].reset_index(drop=True)
    return ads, images[images["adv_id"].isin(set(ads["adv_id"]))].reset_index(drop=True)


def _open(path, transform):
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    img = Image.open(path).convert("RGB")
    return transform(img) if transform else img


class TabularDataset(Dataset):
    """One item per ad: (features, log_price, adv_id)."""

    def __init__(self, split_col, split, preprocessor, data_dir="data", subset=None):
        self.ads, _ = _select(split_col, split, data_dir, subset)
        self.x = torch.from_numpy(preprocessor.transform(self.ads))
        self.y = torch.tensor(self.ads["log_price"].to_numpy(), dtype=torch.float32)
        self.adv_ids = self.ads["adv_id"].tolist()

    def __len__(self):
        return len(self.ads)

    def __getitem__(self, i):
        return self.x[i], self.y[i], self.adv_ids[i]


class ImageDataset(Dataset):
    """One item per image: (image, log_price, adv_id)."""

    def __init__(self, split_col, split, transform, data_dir="data", subset=None):
        ads, images = _select(split_col, split, data_dir, subset)
        self.images = images.merge(ads[["adv_id", "log_price"]], on="adv_id").reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        r = self.images.iloc[i]
        return (_open(r["image_path"], self.transform),
                torch.tensor(r["log_price"], dtype=torch.float32), r["adv_id"])


class ImageTabularDataset(Dataset):
    """One item per image: (image, tabular_vector, log_price, adv_id)."""

    def __init__(self, split_col, split, transform, preprocessor, data_dir="data", subset=None):
        ads, images = _select(split_col, split, data_dir, subset)
        self.x = torch.from_numpy(preprocessor.transform(ads))
        row_of = pd.Series(range(len(ads)), index=ads["adv_id"])
        self.images = images.merge(ads[["adv_id", "log_price"]], on="adv_id").reset_index(drop=True)
        self.ad_row = row_of[self.images["adv_id"]].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        r = self.images.iloc[i]
        return (_open(r["image_path"], self.transform), self.x[self.ad_row[i]],
                torch.tensor(r["log_price"], dtype=torch.float32), r["adv_id"])
