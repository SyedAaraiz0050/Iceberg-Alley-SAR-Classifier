from pathlib import Path

# All paths are relative to the project root — no hardcoded machine paths.
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR     = ROOT / "data"
MODELS_DIR   = ROOT / "models"
DOCS_DIR     = ROOT / "docs"
RESULTS_DIR  = DOCS_DIR / "results"
FIGURES_DIR  = DOCS_DIR / "figures"

TRAIN_JSON = DATA_DIR / "train.json"
TEST_JSON  = DATA_DIR / "test.json"

BASELINE_MODEL = MODELS_DIR / "baseline_cnn.pt"
BASELINE_METRICS = RESULTS_DIR / "baseline_metrics.json"
TRAINING_CURVES  = RESULTS_DIR / "training_curves.png"

# Training hyperparameter defaults
SEED        = 42
IMG_SIZE    = 75
N_CHANNELS  = 3
BATCH_SIZE  = 32
LR          = 1e-3
EPOCHS      = 20
PATIENCE    = 7       # early stopping patience (epochs without improvement)
VAL_SPLIT   = 0.2
