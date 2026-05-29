"""
Data loading, preprocessing, and PyTorch Dataset for the Statoil/C-CORE SAR dataset.

Each training record has:
  band_1, band_2 : 5625 floats → reshape to 75x75 (radar HH and HV polarisations, in dB)
  inc_angle      : incidence angle (float or "na")
  is_iceberg     : label (1=iceberg, 0=ship) — absent in test data
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import IMG_SIZE, N_CHANNELS


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> list[dict]:
    """Load a JSON file and return the list of records."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            "Place train.json and test.json in the data/ folder."
        )
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Incidence angle
# ---------------------------------------------------------------------------

def parse_inc_angles(records: list[dict]) -> np.ndarray:
    """
    Parse inc_angle values to a float array.
    'na', None, or non-numeric values become np.nan.
    """
    angles = []
    for r in records:
        raw = r.get("inc_angle", "na")
        try:
            angles.append(float(raw))
        except (ValueError, TypeError):
            angles.append(np.nan)
    return np.array(angles, dtype=np.float32)


def fill_inc_angles(angles: np.ndarray, median: float | None = None) -> tuple[np.ndarray, float]:
    """
    Fill NaN incidence angles with the median.
    Pass median=None on training data (computes it here).
    Pass a pre-computed median when processing validation/test data so no
    information leaks from those sets into the imputation value.
    Returns (filled_array, median_used).
    """
    if median is None:
        median = float(np.nanmedian(angles))
    filled = np.where(np.isnan(angles), median, angles)
    return filled.astype(np.float32), median


# ---------------------------------------------------------------------------
# Image construction
# ---------------------------------------------------------------------------

def build_images(records: list[dict]) -> np.ndarray:
    """
    Build N x 3 x 75 x 75 float32 image array from raw records.

    Channel layout:
      0 → band_1 (HH polarisation, dB)
      1 → band_2 (HV polarisation, dB)
      2 → band_1 − band_2 (difference captures cross-pol contrast)
    """
    n = len(records)
    images = np.zeros((n, N_CHANNELS, IMG_SIZE, IMG_SIZE), dtype=np.float32)

    for i, rec in enumerate(records):
        b1 = np.array(rec["band_1"], dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
        b2 = np.array(rec["band_2"], dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE)
        images[i, 0] = b1
        images[i, 1] = b2
        images[i, 2] = b1 - b2

    return images


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def compute_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std from a training image array."""
    mean = images.mean(axis=(0, 2, 3))   # shape (C,)
    std  = images.std(axis=(0, 2, 3))
    std  = np.where(std == 0, 1.0, std)  # avoid divide-by-zero
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_images(
    images: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Normalise images to zero mean / unit std using supplied statistics."""
    return ((images - mean[None, :, None, None]) / std[None, :, None, None]).astype(np.float32)


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(
    records: list[dict],
    train_mean: np.ndarray | None = None,
    train_std: np.ndarray | None = None,
    inc_median: float | None = None,
    inc_mean: float | None = None,
    inc_std: float | None = None,
    normalize_inc_angle: bool = False,
) -> dict:
    """
    Run the full preprocessing pipeline for a set of records.

    Pass train_mean / train_std / inc_median as None when processing the
    training set — they will be computed here and returned so you can reuse
    them on the validation/test set (preventing data leakage).

    Returns a dict with:
      images       : float32 ndarray, shape N x 3 x 75 x 75, normalised
      inc_angles   : float32 ndarray, shape (N,), filled
      labels       : int ndarray or None (None for unlabelled test data)
      train_mean   : per-channel mean used for normalisation
      train_std    : per-channel std  used for normalisation
      inc_median   : median used for angle imputation
    """
    images = build_images(records)

    raw_angles = parse_inc_angles(records)
    inc_angles, inc_median = fill_inc_angles(raw_angles, median=inc_median)

    if normalize_inc_angle:
        if inc_mean is None:
            inc_mean = float(inc_angles.mean())
        if inc_std is None:
            inc_std = float(inc_angles.std())
        if inc_std == 0:
            inc_std = 1.0
        inc_angles = ((inc_angles - inc_mean) / inc_std).astype(np.float32)

    if train_mean is None or train_std is None:
        train_mean, train_std = compute_stats(images)

    images = normalize_images(images, train_mean, train_std)

    labels = None
    if "is_iceberg" in records[0]:
        labels = np.array([r["is_iceberg"] for r in records], dtype=np.float32)

    return dict(
        images=images,
        inc_angles=inc_angles,
        labels=labels,
        train_mean=train_mean,
        train_std=train_std,
        inc_median=inc_median,
        inc_mean=inc_mean,
        inc_std=inc_std,
    )


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class _AddGaussianNoise:
    """Additive Gaussian noise — small perturbation to simulate sensor variability."""
    def __init__(self, std: float = 0.05):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + torch.randn_like(tensor) * self.std


class _RandomIntensityScale:
    """Multiplicative intensity jitter — mimics incidence-angle-induced brightness changes."""
    def __init__(self, low: float = 0.90, high: float = 1.10):
        self.low, self.high = low, high

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        scale = random.uniform(self.low, self.high)
        return tensor * scale


def _augment_transform(strong: bool = False) -> transforms.Compose:
    """
    SAR-safe augmentations.
    strong=False  → baseline flips + 90° rotation (used in baseline training)
    strong=True   → adds 180° rotation, intensity jitter, and Gaussian noise
    """
    base = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
    ]
    if strong:
        base += [
            transforms.RandomApply([transforms.RandomRotation((180, 180))], p=0.33),
            transforms.RandomApply([_RandomIntensityScale(0.88, 1.12)],     p=0.5),
            transforms.RandomApply([_AddGaussianNoise(std=0.04)],            p=0.5),
        ]
    return transforms.Compose(base)


class IcebergDataset(Dataset):
    """
    PyTorch Dataset for the iceberg / ship SAR chips.

    Parameters
    ----------
    images      : float32 ndarray, shape N x 3 x 75 x 75
    labels      : float32 ndarray of shape (N,), or None for test data
    inc_angles  : float32 ndarray of shape (N,)
    augment     : if True, apply random flips / rotations at load time
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray | None,
        inc_angles: np.ndarray,
        augment: bool = False,
        strong_augment: bool = False,
    ):
        self.images     = torch.from_numpy(images)
        self.labels     = torch.from_numpy(labels) if labels is not None else None
        self.inc_angles = torch.from_numpy(inc_angles)
        self.augment    = augment or strong_augment
        self._aug       = _augment_transform(strong=strong_augment) if (augment or strong_augment) else None

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        img = self.images[idx]          # 3 x 75 x 75

        if self.augment and self._aug is not None:
            img = self._aug(img)

        item = {"image": img, "inc_angle": self.inc_angles[idx]}

        if self.labels is not None:
            item["label"] = self.labels[idx]

        return item
