# Iceberg Alley SAR Classifier

A PyTorch deep-learning classifier that determines whether a pre-cropped satellite radar image chip contains a **ship** or an **iceberg**. Built on the Statoil/C-CORE Iceberg Classifier dataset with rigorous validation methodology, leakage-aware cross-validation, and Grad-CAM visual explanations.

---

## Background

Newfoundland sits at the southern end of **Iceberg Alley** — the corridor where icebergs calved off Greenland drift south through the Labrador Sea toward shipping lanes and offshore oil infrastructure. Automated monitoring uses **Synthetic Aperture Radar (SAR)**, which operates in darkness and through clouds and fog, unlike optical cameras. The challenge: SAR returns from ships and icebergs can appear visually similar, making automatic classification difficult but operationally valuable.

Equinor (formerly Statoil) and the St. John's-based research firm **C-CORE** tackled this in practice and released a labelled dataset through a Kaggle competition to advance the field.

---

## Dataset

Source: Statoil/C-CORE Iceberg Classifier Challenge (Kaggle)

- **1,604 labelled training records**
- Each record: two 75 × 75 SAR images in dB — `band_1` (HH polarisation) and `band_2` (HV polarisation)
- `inc_angle`: radar incidence angle; 133 records have this missing
- **Label:** `0 = ship`, `1 = iceberg`
- The unlabelled `test.json` is not used for any reported performance metric

| Class | Count |
|-------|------:|
| Ship | 851 |
| Iceberg | 753 |

EDA visualisations: `docs/figures/`

---

## Method

### Input representation

A 3-channel 75 × 75 tensor is constructed from each record:

| Channel | Content |
|---------|---------|
| 0 | `band_1` — HH polarisation (dB) |
| 1 | `band_2` — HV polarisation (dB) |
| 2 | `band_1 − band_2` — cross-pol difference |

Per-channel mean and standard deviation are computed from the training split only and reused on validation data (no leakage into normalisation statistics).

### Architectures

Three models were trained and evaluated:

**Baseline CNN** (`IcebergCNN`) — three convolutional blocks with BatchNorm, ReLU, MaxPool, and dropout, followed by a dense classifier.

**Improved CNN** (`ImprovedIcebergCNN`, image-only) — custom CNN with SiLU activations, global average pooling instead of flattening, stronger SAR-compatible augmentation, gradient clipping, and AdamW. **This is the model served in the demo.**

**Improved CNN + angle** (`ImprovedIcebergCNN`, image + angle) — same architecture with a small MLP branch for the normalised incidence angle concatenated into the classifier head. Evaluated separately because incidence angle is leakage-sensitive in this dataset (see [Validation](#validation)).

### Augmentation

Random horizontal and vertical flips, 90° and 180° rotations (all geometrically valid for SAR), plus optional intensity jitter and low-level Gaussian noise. These augmentations are SAR-safe: ships and icebergs do not have orientation-dependent labels.

### Training

- Stratified 80/20 split, seed 42
- BCEWithLogitsLoss with mild label smoothing (0.03)
- AdamW optimiser, ReduceLROnPlateau scheduler
- Early stopping on validation log-loss
- CUDA-accelerated training

---

## Validation

### Single stratified split (seed 42 — 321 validation samples)

| Model | Accuracy | Log-loss | ROC-AUC | Best epoch |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.8910 | 0.2581 | 0.9603 | 24 |
| **Improved CNN — image only** | **0.9003** | **0.2406** | **0.9645** | **22** |
| Improved CNN + angle | 0.9065 | 0.2313 | 0.9662 | 46 |

### 5-fold stratified cross-validation (improved CNN, image-only)

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | 0.9015 | 0.0199 |
| Log-loss | 0.2398 | 0.0324 |
| ROC-AUC | 0.9667 | 0.0100 |

### Leakage-aware validation — GroupKFold by raw incidence angle

This Kaggle dataset has a documented concern: incidence angle correlates with how the train/test split was structured. To evaluate the angle branch honestly, folds are grouped by raw `inc_angle` so records sharing the same angle value cannot appear in both training and validation within a fold. Missing angles are grouped separately for splitting; imputation uses only each fold's training median.

| Model | Accuracy | Log-loss | ROC-AUC |
|---|---:|---:|---:|
| Improved CNN, image only | 0.8909 ± 0.0295 | 0.2611 ± 0.0612 | 0.9564 ± 0.0246 |
| Improved CNN + angle | 0.8997 ± 0.0327 | 0.2492 ± 0.0618 | 0.9589 ± 0.0235 |

Under random stratified CV the angle branch looked clearly better. Under GroupKFold the improvement shrinks substantially and all 95% confidence intervals cross zero (n = 5 folds). The **image-only model is the served default** because its performance is defensible without incidence-angle caveats.

Evaluation plots for the improved CNN: `docs/results/improved_cnn/`

---

## Demo

The Gradio app runs locally with no additional setup beyond the install step.

```bash
python app/app.py
```

Open **http://127.0.0.1:7860** in a browser.

### Input

Upload a JSON file in Kaggle format. Required fields:

```json
[{
  "band_1": [<5625 float values in dB>],
  "band_2": [<5625 float values in dB>]
}]
```

Three example chips (1 ship, 2 icebergs) are in `app/examples/` and appear as clickable examples in the UI — no Kaggle download needed to try the demo.

### Outputs

- Predicted class with confidence score
- Grad-CAM heatmap showing which pixels most influenced the decision, overlaid on the HH-band chip

### Visual explanation

Grad-CAM is implemented natively in PyTorch. It hooks into the last convolutional layer of the improved CNN (Conv2d 128 → 192 channels, 9 × 9 spatial before adaptive pooling) and upsamples the importance map to 75 × 75 for display.

The demo serves the **image-only model** by design. The incidence-angle branch is not used because a live uploaded chip has no trustworthy angle value, and the grouped cross-validation showed the angle benefit is within noise bounds.

---

## Project Structure

```
iceberg-sar-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── config.py          # paths and training constants
│   ├── data.py            # loading, preprocessing, PyTorch Dataset
│   ├── model.py           # IcebergCNN, ImprovedIcebergCNN
│   ├── train.py           # training loop, mixup, label smoothing
│   ├── evaluate.py        # metrics, plots, Grad-CAM
│   └── experiment.py      # checkpoint save/load, split helpers
├── scripts/
│   ├── run_eda.py         # EDA figures
│   ├── train_baseline.py  # train baseline CNN
│   ├── train_improved.py  # train improved CNN (image-only or + angle)
│   ├── evaluate_model.py  # evaluate a saved checkpoint
│   ├── cross_validate.py  # k-fold and grouped CV
│   └── create_examples.py # extract demo example chips from train.json
├── app/
│   ├── app.py             # Gradio demo
│   ├── model.pt           # deployed checkpoint (2 MB, image-only)
│   ├── requirements.txt   # inference-only dependencies
│   └── examples/          # three labelled SAR chips for the demo UI
└── docs/
    ├── figures/           # EDA visualisations (class balance, sample chips)
    └── results/
        └── improved_cnn/  # confusion matrix, ROC curve, training curves
```

---

## Setup

```bash
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Install training dependencies
pip install -r requirements.txt

# For GPU training (CUDA 12.8 — adjust cu version to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Data

Download `train.json` from the Kaggle competition page and place it at `data/train.json`. The `data/` folder is gitignored. `test.json` is not required.

### Run the demo (no training data needed)

```bash
python app/app.py
```

### Train from scratch

```bash
# Baseline
python scripts/train_baseline.py --epochs 25 --batch-size 32 --lr 0.001

# Improved image-only (default)
python scripts/train_improved.py --epochs 50 --batch-size 32 --lr 0.001 --patience 10

# Improved + incidence angle (explicit leakage experiment)
python scripts/train_improved.py --mode image_plus_angle --epochs 50 --batch-size 32 --lr 0.001 --patience 10
```

### Evaluate a checkpoint

```bash
python scripts/evaluate_model.py --model models/improved_cnn.pt --model-name improved_cnn
```

### Cross-validation

```bash
# Random stratified 5-fold
python scripts/cross_validate.py --model improved_cnn --folds 5 --epochs 40 --batch-size 32

# Leakage-aware grouped by raw incidence angle
python scripts/cross_validate.py --model improved_cnn --folds 5 --epochs 40 --batch-size 32 --splitter group_inc_angle
```

---

## Limitations

- **Pre-cropped chips only.** The dataset provides chips already centred on one object. This project classifies chips; it does not detect or localise objects in full SAR scenes.
- **Small dataset.** 1,604 labelled examples limits generalisation. Performance on chips from different SAR sensors, imaging geometries, or seasonal conditions is unknown.
- **Historical Kaggle data.** The competition test set had known structural issues. All reported metrics use `train.json` splits only.
- **Not operational software.** This is a research and portfolio demonstration, not certified marine safety software.

---

## Next Steps

- Deploy to Hugging Face Spaces for a public live URL.
- Record a short demo clip.
- Evaluate with external SAR data to probe out-of-distribution performance.

---

## Dataset

Statoil/C-CORE Iceberg Classifier Challenge. Kaggle, 2017.
https://www.kaggle.com/c/statoil-iceberg-classifier-challenge
