"""
Train the baseline CNN on a fixed stratified validation split.

Usage:
    python scripts/train_baseline.py --epochs 25 --batch-size 32 --lr 0.001
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import TRAIN_JSON, MODELS_DIR, SEED, BATCH_SIZE, LR, EPOCHS, VAL_SPLIT
from src.data import load_json, preprocess, IcebergDataset
from src.evaluate import evaluate, plot_confusion_matrix, plot_roc_curve, plot_sample_predictions, predict
from src.experiment import (
    archive_existing, class_balance, make_stratified_split, result_dir,
    save_checkpoint, save_json, utc_timestamp,
)
from src.model import IcebergCNN, count_parameters
from src.train import plot_training_curves, set_seed, train


MODEL_NAME = "baseline_cnn"
MODEL_PATH = MODELS_DIR / "baseline_cnn.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline iceberg CNN")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--val-split", type=float, default=VAL_SPLIT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split-seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    records = load_json(TRAIN_JSON)
    assert all("is_iceberg" in r for r in records), "train.json must contain labels"
    train_idx, val_idx = make_stratified_split(records, args.split_seed, args.val_split)
    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]

    train_data = preprocess(train_records)
    val_data = preprocess(
        val_records,
        train_mean=train_data["train_mean"],
        train_std=train_data["train_std"],
        inc_median=train_data["inc_median"],
    )

    print(f"Train balance: {class_balance(train_data['labels'])}")
    print(f"Val balance  : {class_balance(val_data['labels'])}")

    train_ds = IcebergDataset(train_data["images"], train_data["labels"], train_data["inc_angles"], augment=True)
    val_ds = IcebergDataset(val_data["images"], val_data["labels"], val_data["inc_angles"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = IcebergCNN().to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    archived = archive_existing(MODEL_PATH)
    if archived:
        print(f"Archived previous checkpoint: {archived}")

    temp_path = MODELS_DIR / f"{MODEL_NAME}_state_only.tmp"
    history = train(
        model,
        train_loader,
        val_loader,
        device,
        epochs=args.epochs,
        lr=args.lr,
        model_save_path=temp_path,
        patience=args.patience,
        use_inc_angle=False,
    )

    best_epoch = int(np.argmin(history["val_log_loss"])) + 1
    model.load_state_dict(torch.load(temp_path, map_location=device))
    temp_path.unlink(missing_ok=True)

    preprocessing = {
        "train_mean": train_data["train_mean"].tolist(),
        "train_std": train_data["train_std"].tolist(),
        "inc_median": float(train_data["inc_median"]),
        "inc_mean": None,
        "inc_std": None,
        "train_idx": train_idx,
        "val_idx": val_idx,
    }
    config = vars(args) | {
        "model_name": MODEL_NAME,
        "model_class": "IcebergCNN",
        "mode": "image_only",
        "device": str(device),
        "timestamp_utc": utc_timestamp(),
    }
    save_checkpoint(MODEL_PATH, model, MODEL_NAME, "IcebergCNN", "image_only", config, preprocessing, best_epoch)

    probs, labels = predict(model, val_loader, device)
    metrics = evaluate(probs, labels)
    metrics_payload = {
        "model_name": MODEL_NAME,
        "model_path": str(MODEL_PATH),
        "config": config,
        "best_epoch": best_epoch,
        "train_loss": float(history["train_loss"][best_epoch - 1]),
        "validation_loss": float(history["val_loss"][best_epoch - 1]),
        "validation_accuracy": metrics["accuracy"],
        "validation_log_loss": metrics["log_loss"],
        "validation_roc_auc": metrics["roc_auc"],
        "train_class_balance": class_balance(train_data["labels"]),
        "validation_class_balance": class_balance(val_data["labels"]),
        "history": history,
    }

    out_dir = result_dir(MODEL_NAME)
    save_json(metrics_payload, out_dir / "metrics.json")
    plot_training_curves(history, out_dir / "training_curves.png", title="Baseline CNN")
    plot_confusion_matrix(labels, probs, out_dir / "confusion_matrix.png")
    plot_roc_curve(labels, probs, out_dir / "roc_curve.png")
    plot_sample_predictions(val_data["images"], labels, probs, out_dir / "sample_predictions.png")

    print("\nValidation metrics")
    print(f"  Accuracy : {metrics['accuracy']:.6f}")
    print(f"  Log-loss : {metrics['log_loss']:.6f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.6f}")
    print(f"Best checkpoint: {MODEL_PATH}")
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main()
