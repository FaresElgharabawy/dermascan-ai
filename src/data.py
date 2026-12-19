"""HAM10000: read the metadata, map 7 diagnoses to cancer / not cancer, split, load images.

The dataset (Tschandl, Rosendahl & Kittler, 2018) has 10,015 dermoscopy images
and a metadata CSV with one row per image. Images sit in two folders,
HAM10000_images_part_1 and HAM10000_images_part_2, named <image_id>.jpg.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_DESCRIPTIONS = {
    "akiec": "Actinic keratosis / Bowen's disease (pre-cancerous)",
    "bcc": "Basal cell carcinoma (cancer)",
    "bkl": "Benign keratosis (benign)",
    "df": "Dermatofibroma (benign)",
    "mel": "Melanoma (cancer)",
    "nv": "Melanocytic nevus (benign mole)",
    "vasc": "Vascular lesion (benign)",
}

# The diagnosis codes counted as "cancer". mel and bcc are malignant. akiec is
# pre-cancerous: kept on the positive side because in screening a pre-cancerous
# lesion should be flagged, not cleared. Change this one line to flip the choice.
MALIGNANT_CLASSES = ("mel", "bcc", "akiec")

LABEL_NAMES = {0: "not cancer", 1: "cancer"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

METADATA_FILENAME = "HAM10000_metadata.csv"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_dataset_root(path: str | Path) -> Path:
    """Return the folder that holds HAM10000_metadata.csv.

    Accepts the dataset folder itself or a parent of it (kagglehub downloads land
    a couple of levels down), so you do not have to know the exact layout.
    """
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"dataset path does not exist: {path}")
    if (path / METADATA_FILENAME).is_file():
        return path
    for candidate in sorted(path.rglob(METADATA_FILENAME)):
        return candidate.parent
    raise FileNotFoundError(f"no {METADATA_FILENAME} under {path}")


def build_index(root: str | Path) -> pd.DataFrame:
    """Read the metadata CSV and attach image paths and the binary label."""
    root = find_dataset_root(root)
    meta = pd.read_csv(root / METADATA_FILENAME)
    meta.columns = [c.strip() for c in meta.columns]

    images: Dict[str, Path] = {}
    for folder in sorted(p for p in root.rglob("*") if p.is_dir() and any(p.glob("*.jpg"))):
        for jpg in folder.glob("*.jpg"):
            images.setdefault(jpg.stem, jpg)

    meta["path"] = meta["image_id"].map(lambda i: str(images.get(i, "")))
    if (meta["path"] == "").any():
        missing = int((meta["path"] == "").sum())
        raise FileNotFoundError(
            f"{missing} images listed in the metadata CSV were not found under {root}. "
            "Both HAM10000_images_part_1 and part_2 must be there."
        )

    meta["dx"] = meta["dx"].astype(str).str.strip()
    unknown = sorted(set(meta["dx"]) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"unexpected diagnosis codes: {unknown}")

    meta["label"] = meta["dx"].isin(MALIGNANT_CLASSES).astype(int)
    meta["dx_full"] = meta["dx"].map(CLASS_DESCRIPTIONS)
    # a few rows have no lesion_id; treat each as its own lesion
    meta["lesion_id"] = meta["lesion_id"].replace("", np.nan).fillna(meta["image_id"])

    keep = ["image_id", "lesion_id", "dx", "dx_full", "label", "path"]
    for optional in ("age", "sex", "localization"):
        if optional in meta.columns:
            keep.append(optional)
    return meta[keep].reset_index(drop=True)


def dataset_summary(frame: pd.DataFrame) -> Dict[str, object]:
    """Counts, and the pos_weight the loss needs for the class imbalance."""
    per_class = frame["dx"].value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
    n_pos = int((frame["label"] == 1).sum())
    n_neg = int((frame["label"] == 0).sum())
    return {
        "n_images": int(len(frame)),
        "n_lesions": int(frame["lesion_id"].nunique()),
        "per_class": {k: int(v) for k, v in per_class.items()},
        "n_cancer": n_pos,
        "n_not_cancer": n_neg,
        "pos_weight": round(n_neg / max(n_pos, 1), 4),
    }


def split_by_lesion(
    frame: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split on lesion_id, not on image.

    10,015 images come from 7,470 lesions: some lesions have several photos. A
    per-image split would put the same lesion in train and test and the scores
    would look far better than the model is.
    """
    rng = np.random.default_rng(seed)
    lesion_dx = frame.groupby("lesion_id")["dx"].agg(lambda s: s.value_counts().index[0]).reset_index()

    val_ids: List[str] = []
    test_ids: List[str] = []
    for _, group in lesion_dx.groupby("dx"):
        ids = group["lesion_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        if n < 3:  # keep tiny classes in train
            continue
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n_test + n_val >= n:
            continue
        test_ids += list(ids[:n_test])
        val_ids += list(ids[n_test:n_test + n_val])

    test_df = frame[frame["lesion_id"].isin(test_ids)].reset_index(drop=True)
    val_df = frame[frame["lesion_id"].isin(val_ids)].reset_index(drop=True)
    train_df = frame[~frame["lesion_id"].isin(val_ids + test_ids)].reset_index(drop=True)

    if set(train_df["lesion_id"]) & set(test_df["lesion_id"]):
        raise AssertionError("lesion leak between train and test")
    return train_df, val_df, test_df


def make_transforms(img_size: int = 224):
    """Augmentation for training, deterministic preprocessing for evaluation."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),          # dermoscopy has no fixed "up"
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(round(img_size * 1.14))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class HAM10000Dataset(Dataset):
    """One item: image tensor, binary label, file path, original dx code."""

    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.frame.iloc[index]
        with Image.open(row["path"]) as raw:
            image = raw.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        return {
            "image": image,
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
            "path": str(row["path"]),
            "dx": str(row["dx"]),
        }


def make_loaders(train_df, val_df, img_size: int = 224, batch_size: int = 32, num_workers: int = 2):
    train_tf, eval_tf = make_transforms(img_size)
    pin = torch.cuda.is_available()
    return {
        "train": DataLoader(HAM10000Dataset(train_df, train_tf), batch_size=batch_size,
                            shuffle=True, num_workers=num_workers, pin_memory=pin),
        "val": DataLoader(HAM10000Dataset(val_df, eval_tf), batch_size=batch_size,
                          shuffle=False, num_workers=num_workers, pin_memory=pin),
    }
