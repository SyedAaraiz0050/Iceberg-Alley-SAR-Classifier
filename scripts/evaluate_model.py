"""
Evaluate a trained checkpoint on its saved validation split.

Usage:
    python scripts/evaluate_model.py --model models/baseline_cnn.pt --model-name baseline_cnn
    python scripts/evaluate_model.py --model models/improved_cnn.pt --model-name improved_cnn
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, MODELS_DIR, TRAIN_JSON
from src.data import IcebergDataset, load_json, preprocess
from src.evaluate import evaluate, plot_confusion_matrix, plot_roc_curve, plot_sample_predictions, predict
from src.experiment import class_balance, load_checkpoint, result_dir, save_json, utc_timestamp
from src.model import IcebergCNN, ImprovedIcebergCNN


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained iceberg checkpoint")
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "baseline_cnn.pt")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def build_model(model_class: str, mode: str):
    if model_class == "ImprovedIcebergCNN":
        return ImprovedIcebergCNN(mode=mode)
    if model_class == "IcebergCNN":
        return IcebergCNN()
    raise ValueError(f"Unsupported model_class in checkpoint: {model_class}")


def legacy_preprocessing(model_path: Path) -> dict:
    stats_path = model_path.parent / "preprocessing_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(
            "Checkpoint has no embedded preprocessing metadata and "
            f"{stats_path} was not found."
        )
    with open(stats_path) as f:
        stats = json.load(f)
    return {
        "train_mean": stats["train_mean"],
        "train_std": stats["train_std"],
        "inc_median": stats["inc_median"],
        "inc_mean": None,
        "inc_std": None,
        "train_idx": stats["train_idx"],
        "val_idx": stats["val_idx"],
    }


def main():
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    checkpoint = load_checkpoint(args.model, device)
    model_name = args.model_name or checkpoint["model_name"]
    model_class = checkpoint["model_class"]
    mode = checkpoint["mode"]
    use_angle = mode == "image_plus_angle"

    preprocessing = checkpoint.get("preprocessing") or legacy_preprocessing(args.model)
    records = load_json(TRAIN_JSON)
    assert all("is_iceberg" in r for r in records), "Only labeled train.json can be used for validation"
    train_idx = preprocessing["train_idx"]
    val_idx = preprocessing["val_idx"]
    assert set(train_idx).isdisjoint(set(val_idx)), "Train/validation split overlap detected"

    val_records = [records[i] for i in val_idx]
    val_data = preprocess(
        val_records,
        train_mean=np.array(preprocessing["train_mean"], dtype=np.float32),
        train_std=np.array(preprocessing["train_std"], dtype=np.float32),
        inc_median=preprocessing["inc_median"],
        inc_mean=preprocessing.get("inc_mean"),
        inc_std=preprocessing.get("inc_std"),
        normalize_inc_angle=use_angle,
    )

    print(f"Checkpoint: {args.model}")
    print(f"Checkpoint timestamp: {checkpoint.get('timestamp_utc')}")
    print(f"Model class: {model_class}")
    print(f"Mode: {mode}")
    print(f"Val balance: {class_balance(val_data['labels'])}")

    model = build_model(model_class, mode)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    val_ds = IcebergDataset(val_data["images"], val_data["labels"], val_data["inc_angles"])
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    probs, labels = predict(model, val_loader, device, use_inc_angle=use_angle)
    metrics = evaluate(probs, labels)

    out_dir = result_dir(model_name)
    payload = {
        "model_name": model_name,
        "model_path": str(args.model),
        "model_class": model_class,
        "mode": mode,
        "best_epoch": checkpoint.get("best_epoch"),
        "checkpoint_timestamp_utc": checkpoint.get("timestamp_utc"),
        "evaluated_at_utc": utc_timestamp(),
        "validation_accuracy": metrics["accuracy"],
        "validation_log_loss": metrics["log_loss"],
        "validation_roc_auc": metrics["roc_auc"],
        "validation_class_balance": class_balance(labels),
    }
    save_json(payload, out_dir / "evaluation_metrics.json")
    plot_confusion_matrix(labels, probs, out_dir / "confusion_matrix.png")
    plot_roc_curve(labels, probs, out_dir / "roc_curve.png")
    plot_sample_predictions(val_data["images"], labels, probs, out_dir / "sample_predictions.png")

    print("\nValidation metrics")
    print(f"  Accuracy : {metrics['accuracy']:.6f}")
    print(f"  Log-loss : {metrics['log_loss']:.6f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.6f}")
    print(f"Metrics saved: {out_dir / 'evaluation_metrics.json'}")


if __name__ == "__main__":
    main()
