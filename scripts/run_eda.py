"""
Exploratory Data Analysis for the Statoil/C-CORE SAR dataset.

Run from the project root:
    python scripts/run_eda.py

Outputs figures to docs/figures/.
"""

import sys
from pathlib import Path

# Allow imports from src/ regardless of where the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on any machine
import matplotlib.pyplot as plt

from src.config import TRAIN_JSON, FIGURES_DIR
from src.data import load_json, parse_inc_angles, fill_inc_angles, build_images


def print_summary(records, inc_angles_raw, inc_angles_filled):
    labels  = np.array([r["is_iceberg"] for r in records])
    n_total = len(labels)
    n_ice   = int(labels.sum())
    n_ship  = n_total - n_ice
    n_nan   = int(np.isnan(inc_angles_raw).sum())

    valid = inc_angles_filled[~np.isnan(inc_angles_raw)]  # only real values for range stats

    print("=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"Total training samples  : {n_total}")
    print(f"  Ships                 : {n_ship}  ({100*n_ship/n_total:.1f}%)")
    print(f"  Icebergs              : {n_ice}   ({100*n_ice/n_total:.1f}%)")
    print(f"Missing incidence angles: {n_nan}")
    if len(valid) > 0:
        print(f"Incidence angle (valid) : min={valid.min():.2f}  "
              f"median={np.median(valid):.2f}  max={valid.max():.2f}")
    print("=" * 50)
    return labels


def plot_class_balance(labels, out_dir: Path):
    counts = [int((labels == 0).sum()), int((labels == 1).sum())]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Ship", "Iceberg"], counts, color=["steelblue", "tomato"], edgecolor="white")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(count), ha="center", va="bottom", fontsize=11)
    ax.set_title("Class Balance (training set)", fontsize=13)
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(counts) * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = out_dir / "class_balance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_sample_images(records, labels, images, out_dir: Path):
    """Plot 4 examples each of ships and icebergs for band_1 and band_2."""
    for class_val, class_name in [(0, "ship"), (1, "iceberg")]:
        idxs = np.where(labels == class_val)[0][:4]

        for band_idx, band_name in [(0, "band1_HH"), (1, "band2_HV")]:
            fig, axes = plt.subplots(1, 4, figsize=(12, 3))
            fig.suptitle(f"{class_name.capitalize()} — {band_name}", fontsize=12)
            for ax, idx in zip(axes, idxs):
                ax.imshow(images[idx, band_idx], cmap="gray")
                ax.set_title(f"#{idx}", fontsize=9)
                ax.axis("off")
            plt.tight_layout()
            path = out_dir / f"samples_{class_name}_{band_name}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Saved: {path}")


def plot_composite_samples(records, labels, images, out_dir: Path):
    """
    3-channel composite (HH / HV / HH-HV) for 2 ships and 2 icebergs.
    Each channel shown as a separate column.
    """
    channel_names = ["HH (band_1)", "HV (band_2)", "HH − HV"]
    examples = [(0, "Ship"), (0, "Ship"), (1, "Iceberg"), (1, "Iceberg")]
    # pick first two of each class
    idxs = []
    for cls, _ in examples:
        candidates = np.where(labels == cls)[0]
        # take the next unused index from this class
        used = sum(1 for idx in idxs if labels[idx] == cls)
        idxs.append(candidates[used])

    fig, axes = plt.subplots(4, 3, figsize=(9, 12))
    for row, (idx, (_, label_name)) in enumerate(zip(idxs, examples)):
        for col in range(3):
            ax = axes[row, col]
            ax.imshow(images[idx, col], cmap="gray")
            ax.axis("off")
            if row == 0:
                ax.set_title(channel_names[col], fontsize=10)
        axes[row, 0].set_ylabel(label_name, fontsize=10, rotation=0, labelpad=50, va="center")

    fig.suptitle("3-Channel Composite: Ships vs Icebergs", fontsize=13)
    plt.tight_layout()
    path = out_dir / "composite_samples.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train.json …")
    records = load_json(TRAIN_JSON)

    inc_raw   = parse_inc_angles(records)
    inc_filled, median = fill_inc_angles(inc_raw, median=None)

    labels = print_summary(records, inc_raw, inc_filled)

    print("\nBuilding images …")
    images = build_images(records)   # raw (not normalised) — better for visual inspection
    print(f"Image array shape: {images.shape}  dtype: {images.dtype}")

    print("\nSaving figures …")
    plot_class_balance(labels, FIGURES_DIR)
    plot_sample_images(records, labels, images, FIGURES_DIR)
    plot_composite_samples(records, labels, images, FIGURES_DIR)

    print("\nEDA complete.")


if __name__ == "__main__":
    main()
