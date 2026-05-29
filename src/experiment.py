"""
Experiment helpers shared by training, evaluation, and cross-validation scripts.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from src.config import RESULTS_DIR, VAL_SPLIT


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def archive_existing(path: Path) -> Path | None:
    """Move an existing artifact aside before writing a replacement."""
    path = Path(path)
    if not path.exists():
        return None
    archive_dir = path.parent / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived = archive_dir / f"{path.stem}_{utc_timestamp()}{path.suffix}"
    shutil.move(str(path), str(archived))
    return archived


def result_dir(model_name: str) -> Path:
    path = RESULTS_DIR / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_stratified_split(records: list[dict], seed: int, val_split: float = VAL_SPLIT):
    labels = np.array([r["is_iceberg"] for r in records], dtype=np.int64)
    train_idx, val_idx = train_test_split(
        np.arange(len(records)),
        test_size=val_split,
        stratify=labels,
        random_state=seed,
    )
    assert set(train_idx).isdisjoint(set(val_idx)), "Train/validation split overlap detected"
    return train_idx.tolist(), val_idx.tolist()


def class_balance(labels: np.ndarray) -> dict:
    labels = labels.astype(int)
    n = int(len(labels))
    ships = int((labels == 0).sum())
    icebergs = int((labels == 1).sum())
    return {
        "total": n,
        "ships": ships,
        "icebergs": icebergs,
        "ship_fraction": ships / n if n else 0.0,
        "iceberg_fraction": icebergs / n if n else 0.0,
    }


def save_json(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    model_name: str,
    model_class: str,
    mode: str,
    config: dict,
    preprocessing: dict,
    best_epoch: int,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": model_name,
            "model_class": model_class,
            "mode": mode,
            "config": config,
            "preprocessing": preprocessing,
            "best_epoch": int(best_epoch),
            "timestamp_utc": utc_timestamp(),
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt
    return {
        "model_state_dict": ckpt,
        "model_name": path.stem,
        "model_class": "IcebergCNN",
        "mode": "image_only",
        "config": {},
        "preprocessing": {},
        "best_epoch": None,
        "timestamp_utc": None,
    }
