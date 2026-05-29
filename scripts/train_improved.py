"""
Train the improved custom CNN.

Usage:
    python scripts/train_improved.py --epochs 50 --batch-size 32 --lr 0.001 --patience 10
    python scripts/train_improved.py --mode image_plus_angle --epochs 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import TRAIN_JSON, MODELS_DIR, SEED, BATCH_SIZE, LR, VAL_SPLIT
from src.data import IcebergDataset, load_json, preprocess
from src.evaluate import evaluate, plot_confusion_matrix, plot_roc_curve, plot_sample_predictions, predict
from src.experiment import (
    archive_existing, class_balance, make_stratified_split, result_dir,
    save_checkpoint, save_json, utc_timestamp,
)
from src.model import ImprovedIcebergCNN, count_parameters
from src.train import plot_training_curves, set_seed, train


def parse_args():
    parser = argparse.ArgumentParser(description="Train improved custom iceberg CNN")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split-seed", type=int, default=SEED)
    parser.add_argument("--val-split", type=float, default=VAL_SPLIT)
    parser.add_argument("--mode", choices=["image_only", "image_plus_angle"], default="image_only")
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    model_name = "improved_cnn" if args.mode == "image_only" else "image_plus_angle"
    model_path = MODELS_DIR / f"{model_name}.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    records = load_json(TRAIN_JSON)
    assert all("is_iceberg" in r for r in records), "train.json must contain labels"
    train_idx, val_idx = make_stratified_split(records, args.split_seed, args.val_split)
    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]

    use_angle = args.mode == "image_plus_angle"
    train_data = preprocess(train_records, normalize_inc_angle=use_angle)
    val_data = preprocess(
        val_records,
        train_mean=train_data["train_mean"],
        train_std=train_data["train_std"],
        inc_median=train_data["inc_median"],
        inc_mean=train_data["inc_mean"],
        inc_std=train_data["inc_std"],
        normalize_inc_angle=use_angle,
    )

    print(f"Train balance: {class_balance(train_data['labels'])}")
    print(f"Val balance  : {class_balance(val_data['labels'])}")

    train_ds = IcebergDataset(
        train_data["images"],
        train_data["labels"],
        train_data["inc_angles"],
        strong_augment=True,
    )
    val_ds = IcebergDataset(val_data["images"], val_data["labels"], val_data["inc_angles"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ImprovedIcebergCNN(mode=args.mode).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    archived = archive_existing(model_path)
    if archived:
        print(f"Archived previous checkpoint: {archived}")

    temp_path = MODELS_DIR / f"{model_name}_state_only.tmp"
    history = train(
        model,
        train_loader,
        val_loader,
        device,
        epochs=args.epochs,
        lr=args.lr,
        model_save_path=temp_path,
        patience=args.patience,
        use_inc_angle=use_angle,
        label_smoothing=args.label_smoothing,
        max_grad_norm=1.0,
    )

    best_epoch = int(np.argmin(history["val_log_loss"])) + 1
    model.load_state_dict(torch.load(temp_path, map_location=device))
    temp_path.unlink(missing_ok=True)

    preprocessing = {
        "train_mean": train_data["train_mean"].tolist(),
        "train_std": train_data["train_std"].tolist(),
        "inc_median": float(train_data["inc_median"]),
        "inc_mean": None if train_data["inc_mean"] is None else float(train_data["inc_mean"]),
        "inc_std": None if train_data["inc_std"] is None else float(train_data["inc_std"]),
        "train_idx": train_idx,
        "val_idx": val_idx,
    }
    config = vars(args) | {
        "model_name": model_name,
        "model_class": "ImprovedIcebergCNN",
        "mode": args.mode,
        "device": str(device),
        "timestamp_utc": utc_timestamp(),
    }
    save_checkpoint(model_path, model, model_name, "ImprovedIcebergCNN", args.mode, config, preprocessing, best_epoch)

    probs, labels = predict(model, val_loader, device, use_inc_angle=use_angle)
    metrics = evaluate(probs, labels)
    metrics_payload = {
        "model_name": model_name,
        "model_path": str(model_path),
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

    out_dir = result_dir(model_name)
    save_json(metrics_payload, out_dir / "metrics.json")
    plot_training_curves(history, out_dir / "training_curves.png", title=model_name)
    plot_confusion_matrix(labels, probs, out_dir / "confusion_matrix.png")
    plot_roc_curve(labels, probs, out_dir / "roc_curve.png")
    plot_sample_predictions(val_data["images"], labels, probs, out_dir / "sample_predictions.png")

    if model_name == "improved_cnn":
        best_model = MODELS_DIR / "best_model.pt"
        archive_existing(best_model)
        save_checkpoint(best_model, model, model_name, "ImprovedIcebergCNN", args.mode, config, preprocessing, best_epoch)

    print("\nValidation metrics")
    print(f"  Accuracy : {metrics['accuracy']:.6f}")
    print(f"  Log-loss : {metrics['log_loss']:.6f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.6f}")
    print(f"Best checkpoint: {model_path}")
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main()
