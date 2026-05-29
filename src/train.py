"""
Core training and validation loop for the iceberg classifier.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import log_loss, roc_auc_score

from src.config import PATIENCE


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def smooth_bce(logits: torch.Tensor, labels: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    """
    BCEWithLogitsLoss with optional label smoothing.
    smoothing=0.1 shifts hard 0/1 labels to 0.05/0.95, reducing overconfidence.
    """
    if smoothing > 0:
        labels = labels * (1 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy_with_logits(logits, labels)


def mixup_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Mixup data augmentation (Zhang et al., 2018).
    Creates convex combinations of pairs of training examples.
    Very effective for small datasets — prevents sharp decision boundaries.
    Returns (mixed_images, labels_a, labels_b, lambda).
    """
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1 - lam) * images[idx]
    return mixed, labels, labels[idx], lam


def mixup_loss(
    logits: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    lam: float,
    smoothing: float = 0.0,
) -> torch.Tensor:
    return lam * smooth_bce(logits, labels_a, smoothing) + \
           (1 - lam) * smooth_bce(logits, labels_b, smoothing)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    training: bool,
    use_inc_angle: bool = False,
    label_smoothing: float = 0.0,
    use_mixup: bool = False,
    mixup_alpha: float = 0.3,
    max_grad_norm: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Run one pass over a DataLoader.
    Returns (mean_loss, all_probs, all_labels).
    optimizer=None → evaluation mode.
    use_inc_angle   → pass batch["inc_angle"] as second arg to model.forward
    """
    model.train(training)
    total_loss = 0.0
    all_probs  = []
    all_labels = []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            if training and use_mixup:
                images, labels_a, labels_b, lam = mixup_batch(images, labels, alpha=mixup_alpha)

            if use_inc_angle:
                inc_angle = batch["inc_angle"].to(device)
                logits = model(images, inc_angle)
            else:
                logits = model(images)

            if training and use_mixup:
                loss = mixup_loss(logits, labels_a, labels_b, lam, smoothing=label_smoothing)
            else:
                loss = smooth_bce(logits, labels, smoothing=label_smoothing if training else 0.0)

            if training:
                optimizer.zero_grad()
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

            total_loss += loss.item() * len(images)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

    all_probs  = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    return total_loss / len(loader.dataset), all_probs, all_labels


def compute_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds    = (probs >= 0.5).astype(int)
    accuracy = float((preds == labels).mean())
    logloss  = float(log_loss(labels, probs))
    roc_auc  = float(roc_auc_score(labels, probs))
    return {"accuracy": accuracy, "log_loss": logloss, "roc_auc": roc_auc}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    model_save_path: Path,
    patience: int = PATIENCE,
    use_inc_angle: bool = False,
    label_smoothing: float = 0.0,
    max_grad_norm: float | None = 1.0,
) -> dict:
    """
    Train the model and return a history dict.
    Best model by val log-loss is saved to model_save_path.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_logloss = float("inf")
    patience_counter = 0
    history = {k: [] for k in [
        "train_loss", "val_loss", "val_accuracy", "val_log_loss", "val_roc_auc"
    ]}

    for epoch in range(1, epochs + 1):
        train_loss, _, _ = _run_epoch(
            model, train_loader, optimizer, device,
            training=True, use_inc_angle=use_inc_angle,
            label_smoothing=label_smoothing, max_grad_norm=max_grad_norm
        )
        val_loss, val_probs, val_labels = _run_epoch(
            model, val_loader, None, device,
            training=False, use_inc_angle=use_inc_angle
        )
        metrics = compute_metrics(val_probs, val_labels)
        scheduler.step(metrics["log_loss"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(metrics["accuracy"])
        history["val_log_loss"].append(metrics["log_loss"])
        history["val_roc_auc"].append(metrics["roc_auc"])

        print(
            f"Epoch {epoch:>3}/{epochs}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"acc={metrics['accuracy']:.4f}  "
            f"logloss={metrics['log_loss']:.4f}  "
            f"auc={metrics['roc_auc']:.4f}"
        )

        if metrics["log_loss"] < best_val_logloss:
            best_val_logloss = metrics["log_loss"]
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"  >> Best saved (val_logloss={best_val_logloss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping after {epoch} epochs.")
                break

    return history


def save_history(history: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)


def plot_training_curves(history: dict, save_path: Path, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    if title:
        fig.suptitle(title, fontsize=12)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(epochs, history["val_log_loss"], color="tomato")
    axes[1].set_title("Val Log-Loss"); axes[1].set_xlabel("Epoch")

    axes[2].plot(epochs, history["val_roc_auc"], color="steelblue")
    axes[2].set_title("Val ROC-AUC"); axes[2].set_xlabel("Epoch")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved: {save_path}")
