"""
Stratified k-fold cross-validation for custom CNN experiments.

Usage:
    python scripts/cross_validate.py --model improved_cnn --folds 5 --epochs 40 --batch-size 32
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, StratifiedKFold
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, LR, MODELS_DIR, SEED, TRAIN_JSON
from src.data import IcebergDataset, load_json, preprocess
from src.evaluate import evaluate, predict
from src.experiment import class_balance, result_dir, save_json, utc_timestamp
from src.model import IcebergCNN, ImprovedIcebergCNN, count_parameters
from src.train import set_seed, train


def parse_args():
    parser = argparse.ArgumentParser(description="Run stratified k-fold cross-validation")
    parser.add_argument("--model", choices=["baseline_cnn", "improved_cnn", "image_plus_angle"], default="improved_cnn")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--splitter",
        choices=["stratified", "group_inc_angle"],
        default="stratified",
        help="Use random StratifiedKFold or GroupKFold grouped by raw inc_angle.",
    )
    return parser.parse_args()


def make_model(name: str):
    if name == "baseline_cnn":
        return IcebergCNN(), False
    if name == "improved_cnn":
        return ImprovedIcebergCNN(mode="image_only"), False
    return ImprovedIcebergCNN(mode="image_plus_angle"), True


def inc_angle_groups(records: list[dict]) -> np.ndarray:
    """
    Group records by raw incidence-angle token.

    Missing/invalid values are deliberately kept as one '__missing__' group for
    splitting. Imputation happens later inside each training fold, using that
    fold's training median only.
    """
    groups = []
    for record in records:
        raw = record.get("inc_angle", "na")
        try:
            value = float(raw)
            groups.append(f"{value:.6f}")
        except (TypeError, ValueError):
            groups.append("__missing__")
    return np.array(groups)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    records = load_json(TRAIN_JSON)
    labels_all = np.array([r["is_iceberg"] for r in records], dtype=np.int64)
    if args.splitter == "group_inc_angle":
        splitter = GroupKFold(n_splits=args.folds)
        groups = inc_angle_groups(records)
        splits = splitter.split(np.zeros(len(labels_all)), labels_all, groups=groups)
        print("Splitter: GroupKFold grouped on raw inc_angle")
        print(f"Unique inc_angle groups: {len(np.unique(groups))}")
        print(f"Missing-angle group size: {int((groups == '__missing__').sum())}")
    else:
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits = splitter.split(np.zeros(len(labels_all)), labels_all)
        print("Splitter: StratifiedKFold with shuffled random folds")
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"\nFold {fold}/{args.folds}")
        assert set(train_idx).isdisjoint(set(val_idx)), "Fold split overlap detected"
        if args.splitter == "group_inc_angle":
            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])
            assert train_groups.isdisjoint(val_groups), "inc_angle group overlap detected"
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]
        _, use_angle = make_model(args.model)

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

        strong = args.model != "baseline_cnn"
        train_ds = IcebergDataset(
            train_data["images"], train_data["labels"], train_data["inc_angles"],
            augment=not strong, strong_augment=strong,
        )
        val_ds = IcebergDataset(val_data["images"], val_data["labels"], val_data["inc_angles"])
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model, use_angle = make_model(args.model)
        model.to(device)
        print(f"Model parameters: {count_parameters(model):,}")
        temp_path = MODELS_DIR / f"{args.model}_fold{fold}.tmp"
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
            label_smoothing=0.03 if args.model != "baseline_cnn" else 0.0,
            max_grad_norm=1.0,
        )
        best_epoch = int(np.argmin(history["val_log_loss"])) + 1
        model.load_state_dict(torch.load(temp_path, map_location=device))
        temp_path.unlink(missing_ok=True)
        probs, labels = predict(model, val_loader, device, use_inc_angle=use_angle)
        metrics = evaluate(probs, labels)
        metrics["fold"] = fold
        metrics["best_epoch"] = best_epoch
        fold_metrics.append(metrics)
        print(
            f"Fold {fold}: acc={metrics['accuracy']:.6f} "
            f"logloss={metrics['log_loss']:.6f} auc={metrics['roc_auc']:.6f}"
        )

    keys = ["accuracy", "log_loss", "roc_auc"]
    summary = {
        "model": args.model,
        "folds": args.folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "splitter": args.splitter,
        "grouping": "raw inc_angle; invalid/missing values as '__missing__'" if args.splitter == "group_inc_angle" else None,
        "timestamp_utc": utc_timestamp(),
        "fold_metrics": fold_metrics,
        "mean": {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys},
        "std": {k: float(np.std([m[k] for m in fold_metrics], ddof=1)) for k in keys},
    }

    suffix = "group_inc_angle" if args.splitter == "group_inc_angle" else "stratified"
    save_json(summary, result_dir(args.model) / f"cv_{suffix}_summary.json")
    if args.splitter == "stratified":
        save_json(summary, result_dir(args.model) / "cv_summary.json")
        save_json(summary, Path("docs/results/cv_summary.json"))
    else:
        save_json(summary, Path("docs/results/cv_group_inc_angle_summary.json"))
    print("\nCross-validation summary")
    for key in keys:
        print(f"  {key}: {summary['mean'][key]:.6f} +/- {summary['std'][key]:.6f}")


if __name__ == "__main__":
    main()
