"""
Evaluation utilities: metrics, confusion matrix, ROC curve, sample predictions,
and Grad-CAM visual explanations.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    confusion_matrix, log_loss, roc_auc_score, roc_curve, accuracy_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def predict_with_tta(
    model: nn.Module,
    images: torch.Tensor,
    inc_angles: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
    use_inc_angle: bool = False,
) -> np.ndarray:
    """
    Test-time augmentation: average predictions over 4 geometric variants.
    Typically adds 1-2% accuracy over a single forward pass at zero training cost.
    Variants: original, horizontal flip, vertical flip, both flips (= 180 rotation).
    """
    augments = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),      # horizontal flip
        lambda x: torch.flip(x, dims=[2]),      # vertical flip
        lambda x: torch.flip(x, dims=[2, 3]),   # 180 rotation
    ]

    model.eval()
    all_aug_probs = []

    for aug_fn in augments:
        probs_list = []
        for start in range(0, len(images), batch_size):
            batch_imgs   = aug_fn(images[start:start + batch_size]).to(device)
            batch_angles = inc_angles[start:start + batch_size].to(device)
            with torch.no_grad():
                if use_inc_angle:
                    logits = model(batch_imgs, batch_angles)
                else:
                    logits = model(batch_imgs)
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
        all_aug_probs.append(np.concatenate(probs_list))

    return np.mean(all_aug_probs, axis=0)


def predict(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_inc_angle: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference. Returns (probs, labels). Labels may be None if unlabelled."""
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            if use_inc_angle and "inc_angle" in batch:
                logits = model(imgs, batch["inc_angle"].to(device))
            else:
                logits = model(imgs)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            if "label" in batch:
                all_labels.append(batch["label"].numpy())

    probs  = np.concatenate(all_probs)
    labels = np.concatenate(all_labels) if all_labels else None
    return probs, labels


def evaluate(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "log_loss": float(log_loss(labels, probs)),
        "roc_auc":  float(roc_auc_score(labels, probs)),
    }


def plot_confusion_matrix(labels: np.ndarray, probs: np.ndarray, save_path: Path):
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Ship", "Iceberg"]); ax.set_yticklabels(["Ship", "Iceberg"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (validation set)")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_roc_curve(labels: np.ndarray, probs: np.ndarray, save_path: Path):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (validation set)")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_sample_predictions(
    images: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    save_path: Path,
    n: int = 8,
):
    """
    Show n samples with their predicted probability and true label.
    Green border = correct; red border = wrong.
    """
    indices = np.random.choice(len(images), size=min(n, len(images)), replace=False)
    preds   = (probs >= 0.5).astype(int)

    fig, axes = plt.subplots(2, n // 2, figsize=(14, 5))
    axes = axes.flatten()

    for ax, idx in zip(axes, indices):
        # Show HH channel (channel 0) of the original (pre-normalised) image
        # for visual clarity; values are normalised here so we just clip.
        img = images[idx, 0]
        ax.imshow(img, cmap="gray")
        correct = (preds[idx] == int(labels[idx]))
        color   = "green" if correct else "red"
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)
        true_name = "Iceberg" if int(labels[idx]) == 1 else "Ship"
        pred_name = "Iceberg" if preds[idx] == 1 else "Ship"
        ax.set_title(f"True:{true_name}\nPred:{pred_name} ({probs[idx]:.2f})", fontsize=8)
        ax.axis("off")

    plt.suptitle("Sample Predictions  (green=correct  red=wrong)", fontsize=11)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Native PyTorch Grad-CAM.

    Hooks into a caller-supplied target layer to capture activations during
    the forward pass (via retain_grad) and gradients during backward.
    Works with any single-logit model in eval mode.

    Usage:
        cam = GradCAM(model, model.features[3])   # last conv in ImprovedIcebergCNN
        heatmap_75x75, prob = cam.generate(tensor_1x3x75x75)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._activations: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, input, output):
        self._activations = output
        if output.requires_grad:
            output.retain_grad()

    def generate(self, image_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        """
        Run one forward+backward pass and return (cam, p_iceberg).

        image_tensor : (1, 3, 75, 75) float tensor, already on model device.
        cam          : float32 ndarray (75, 75), values in [0, 1].
        p_iceberg    : scalar probability that the chip is an iceberg.
        """
        self.model.eval()
        self.model.zero_grad()

        with torch.enable_grad():
            logit = self.model(image_tensor)
            logit.backward()

        prob = torch.sigmoid(logit.detach()).item()

        acts  = self._activations.detach()    # (1, C, H, W)
        grads = self._activations.grad        # (1, C, H, W) or None

        if grads is None:
            return np.full((75, 75), 0.5, dtype=np.float32), prob

        weights = grads.mean(dim=[2, 3], keepdim=True)           # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)          # (1, 1, H, W)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(75, 75), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy().astype(np.float32)

        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo + 1e-9)

        return cam, prob


def make_gradcam_overlay(band1_raw: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """
    Blend a Grad-CAM heatmap onto the HH-polarization SAR channel.

    band1_raw : (75, 75) raw dB values (pre-normalization).
    cam       : (75, 75) float in [0, 1].
    Returns   : (75, 75, 3) uint8 RGB image suitable for display.
    """
    import matplotlib.cm as mpl_cm

    # Percentile stretch for better SAR contrast
    lo, hi = np.percentile(band1_raw, 2), np.percentile(band1_raw, 98)
    gray   = np.clip((band1_raw - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    gray_rgb = np.stack([gray, gray, gray], axis=-1).astype(np.float32)

    # Jet colormap on the CAM heatmap
    heatmap = mpl_cm.jet(cam)[:, :, :3].astype(np.float32)

    # Alpha-blend: enough heatmap to read, enough grayscale SAR to orient
    overlay = 0.55 * gray_rgb + 0.45 * heatmap
    return (np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8)
