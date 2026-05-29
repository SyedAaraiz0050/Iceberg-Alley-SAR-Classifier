"""
Iceberg Alley SAR Classifier — Gradio demo

Run locally:
    python app/app.py

Input:  A JSON SAR record in Kaggle Statoil/C-CORE format (band_1, band_2).
Output: Predicted class + confidence, Grad-CAM heatmap.

The demo serves the image-only model (models/improved_cnn.pt) intentionally.
The incidence-angle branch showed no statistically distinguishable improvement
under leakage-aware GroupKFold cross-validation, and a live upload has no
reliable inc_angle value.  See docs/EXPERIMENTS.md — Paired GroupKFold Delta.
"""

import json
import sys
from pathlib import Path

# Resolve repo root so src/ is importable regardless of working directory.
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import gradio as gr

from src.model import ImprovedIcebergCNN
from src.experiment import load_checkpoint
from src.evaluate import GradCAM, make_gradcam_overlay

# ---------------------------------------------------------------------------
# Model boot  (runs once at startup)
# ---------------------------------------------------------------------------
_DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_APP_DIR    = Path(__file__).resolve().parent
_CHECKPOINT = _APP_DIR / "model.pt"


def _boot() -> tuple:
    ckpt  = load_checkpoint(_CHECKPOINT, _DEVICE)
    model = ImprovedIcebergCNN(mode="image_only")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(_DEVICE).eval()
    prep = ckpt["preprocessing"]
    mean = np.array(prep["train_mean"], dtype=np.float32)
    std  = np.array(prep["train_std"],  dtype=np.float32)
    return model, mean, std


_MODEL, _MEAN, _STD = _boot()
# Hook into features[3] — the last Conv2d (128->192 ch, 9x9 spatial) before
# adaptive pooling.  Grad-CAM here produces a 9x9 importance map upsampled
# to 75x75 for overlay.
_GRADCAM = GradCAM(_MODEL, _MODEL.features[3])

# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _parse(filepath: str) -> dict:
    with open(filepath, "r") as f:
        data = json.load(f)
    return data[0] if isinstance(data, list) else data


def _preprocess(record: dict) -> tuple[torch.Tensor, np.ndarray]:
    """Build normalised 3-channel tensor; also return raw band1 for display."""
    b1 = np.array(record["band_1"], dtype=np.float32).reshape(75, 75)
    b2 = np.array(record["band_2"], dtype=np.float32).reshape(75, 75)
    # Channel layout matches training: HH, HV, HH-HV
    img = np.stack([b1, b2, b1 - b2], axis=0)
    img = (img - _MEAN[:, None, None]) / _STD[:, None, None]
    tensor = torch.from_numpy(img).unsqueeze(0).to(_DEVICE)
    return tensor, b1


def classify(file_path: str | None):
    """
    Main inference function wired to the Gradio interface.
    Returns (label_dict, heatmap_rgb, note_markdown).
    """
    if file_path is None:
        return {}, None, ""

    # --- parse ---
    try:
        record = _parse(file_path)
    except Exception as exc:
        return {}, None, f"Could not read file: {exc}"

    if "band_1" not in record or "band_2" not in record:
        return {}, None, "JSON must contain `band_1` and `band_2` fields."

    if len(record["band_1"]) != 5625 or len(record["band_2"]) != 5625:
        return {}, None, "Each band must have 5,625 values (75 x 75)."

    # --- inference ---
    try:
        tensor, band1 = _preprocess(record)
        cam, prob     = _GRADCAM.generate(tensor)
        heatmap       = make_gradcam_overlay(band1, cam)
    except Exception as exc:
        return {}, None, f"Inference error: {exc}"

    # --- format outputs ---
    label = "Iceberg" if prob >= 0.5 else "Ship"
    alt   = "Ship"    if label == "Iceberg" else "Iceberg"
    conf  = prob      if prob  >= 0.5       else 1.0 - prob

    pred_dict = {label: float(conf), alt: float(1.0 - conf)}

    lines = []
    true_label = record.get("is_iceberg")
    if true_label is not None:
        true_name = "Iceberg" if int(true_label) == 1 else "Ship"
        verdict   = "Correct" if true_name == label else "**Incorrect**"
        lines.append(f"True label: **{true_name}** — {verdict}")

    lines.append(
        f"*P(iceberg) = {prob:.3f}*"
        f" &nbsp;|&nbsp; Accuracy 90.0% &nbsp;|&nbsp; ROC-AUC 0.965"
    )

    return pred_dict, heatmap, "\n\n".join(lines)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
_EXAMPLES_DIR = _APP_DIR / "examples"
_example_paths = sorted(_EXAMPLES_DIR.glob("*.json")) if _EXAMPLES_DIR.exists() else []
_examples = [[str(p)] for p in _example_paths]

_DESCRIPTION = """\
Upload a SAR record from the **Statoil / C-CORE Iceberg Classifier** dataset.
Each record contains two 75 × 75 radar images (HH and HV polarisations).
The model classifies the chip as **Ship** or **Iceberg** and highlights
which pixels most influenced the decision via **Grad-CAM**.

**Input format:** JSON file with `band_1` and `band_2` arrays of 5,625 values.
No incidence-angle value is needed or used by this model.
"""

_MODEL_CARD_MD = """\
| | |
|---|---|
| **Architecture** | `ImprovedIcebergCNN` (image-only, custom CNN) |
| **Input** | 3-channel 75 × 75 SAR chip — HH, HV, HH−HV |
| **Val accuracy** | **90.0 %** &nbsp;(stratified 80/20 split) |
| **Val log-loss** | 0.241 |
| **ROC-AUC** | **0.965** |
| **5-fold CV accuracy** | 0.901 ± 0.020 |
| **Visual explanation** | Grad-CAM (last conv layer, 9 × 9 → 75 × 75) |
| **Inc-angle branch** | Tested, not served — see leakage note below |
"""

_LEAKAGE_NOTE = """\
#### Incidence-angle leakage note
The dataset has a documented leakage concern: records sharing the same raw
incidence angle tend to appear in both training and validation under random
shuffled splits.  When folds are grouped by raw angle (`GroupKFold`), the
improvement from adding the angle branch shrinks substantially and all
confidence intervals cross zero (n = 5 folds).  The demo therefore serves
the image-only model, which avoids this caveat.  Full experiment tables are
in `docs/EXPERIMENTS.md`.
"""

_LIMITATION_MD = """\
---
**Limitations** — This is a portfolio research demo, not operational marine
safety software.  Inputs must be pre-cropped 75 × 75 SAR chips in Kaggle
format; full-scene detection is out of scope.  The model was trained on
≈ 1,600 labelled examples from one historical Kaggle competition; performance
on operational SAR data is unknown.
"""

with gr.Blocks(title="Iceberg Alley SAR Classifier") as demo:

    gr.Markdown("# Iceberg Alley SAR Classifier")
    gr.Markdown(
        "**Ship vs. iceberg from satellite radar** — ML demo inspired by "
        "Newfoundland's Iceberg Alley, built on the Statoil / C-CORE Kaggle dataset."
    )

    with gr.Row():
        # ---- left column: input ----
        with gr.Column(scale=1):
            gr.Markdown("### Upload a SAR Record")
            gr.Markdown(_DESCRIPTION)
            file_in = gr.File(
                label="JSON SAR Record",
                file_types=[".json"],
            )
            if _examples:
                gr.Examples(
                    examples=_examples,
                    inputs=[file_in],
                    label="Try an example chip",
                )

        # ---- right column: result ----
        with gr.Column(scale=1):
            gr.Markdown("### Result")
            label_out = gr.Label(
                label="Prediction",
                num_top_classes=2,
            )
            cam_out = gr.Image(
                label="Grad-CAM — where the model looked (jet overlay on HH band)",
                type="numpy",
            )
            note_out = gr.Markdown()

    with gr.Accordion("Model card", open=False):
        gr.Markdown(_MODEL_CARD_MD)
        gr.Markdown(_LEAKAGE_NOTE)

    gr.Markdown(_LIMITATION_MD)

    file_in.change(
        fn=classify,
        inputs=file_in,
        outputs=[label_out, cam_out, note_out],
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Device   : {_DEVICE}")
    print(f"Checkpoint: {_CHECKPOINT}")
    print("Launching demo at http://127.0.0.1:7860")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft(),
    )
