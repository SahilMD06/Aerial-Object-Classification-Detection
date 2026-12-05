"""
Central configuration for the Aerial Object Classification & Detection project.

Every path the code uses is defined here. Dataset locations default to the
folders on Sahil's laptop, but can be overridden without touching code by
setting environment variables:

    PowerShell:  $env:CLS_DATA_DIR = "D:/data/classification_dataset"
                 $env:DET_DATA_DIR = "D:/data/object_detection_Dataset"
    cmd.exe:     set CLS_DATA_DIR=D:/data/classification_dataset
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Project paths (resolved relative to this file, so they work from any cwd)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
CLS_MODELS_DIR = MODELS_DIR / "classification"
YOLO_MODELS_DIR = MODELS_DIR / "yolov8"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
YOLO_RUNS_DIR = PROJECT_ROOT / "runs"
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "assets" / "sample_images"
DATA_YAML = PROJECT_ROOT / "data.yaml"

# --------------------------------------------------------------------------
# Dataset paths
# --------------------------------------------------------------------------
_DEFAULT_CLS = (
    "C:/Users/sahil/Downloads/classification_dataset-20261128T154017Z-1-001/"
    "classification_dataset"
)
_DEFAULT_DET = (
    "C:/Users/sahil/Downloads/object_detection_Dataset-20261128T164113Z-1-001/"
    "object_detection_Dataset"
)
CLS_DATA_DIR = Path(os.getenv("CLS_DATA_DIR", _DEFAULT_CLS))
DET_DATA_DIR = Path(os.getenv("DET_DATA_DIR", _DEFAULT_DET))

# --------------------------------------------------------------------------
# Classification settings
# --------------------------------------------------------------------------
# Keras reads class folders alphabetically -> bird = 0, drone = 1.
# The sigmoid output of every classifier is therefore P(drone).
CLASS_NAMES = ["bird", "drone"]
SPLITS = ["train", "valid", "test"]
IMG_SIZE = (224, 224)
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png")
BATCH_SIZE = 32
SEED = 42

EPOCHS_CNN = 40
LR_CNN = 1e-3
EPOCHS_TL_HEAD = 10            # phase 1: frozen backbone, train new head only
LR_TL_HEAD = 1e-3
EPOCHS_TL_FINETUNE = 15        # phase 2: unfreeze top backbone layers
LR_TL_FINETUNE = 1e-5
FINETUNE_LAYERS = 30           # number of backbone layers to unfreeze
EARLY_STOP_PATIENCE = 6
REDUCE_LR_PATIENCE = 3

# Transfer-learning backbones supported by src/models.py
TL_BACKBONES = ["mobilenetv2", "efficientnetb0", "resnet50"]
DEFAULT_TL_BACKBONE = "mobilenetv2"

# Class weights are applied when the majority/minority ratio exceeds this
IMBALANCE_THRESHOLD = 1.05

# Expected image counts (from the project brief), used by the integrity check
EXPECTED_COUNTS = {
    "train": {"bird": 1414, "drone": 1248},
    "valid": {"bird": 217, "drone": 225},
    "test": {"bird": 121, "drone": 94},
}

# --------------------------------------------------------------------------
# Detection settings (YOLOv8)
# --------------------------------------------------------------------------
DET_CLASS_NAMES = ["bird", "drone"]     # class_id 0 = bird, 1 = drone
YOLO_BASE_WEIGHTS = "yolov8n.pt"         # use yolov8s.pt on a GPU for more accuracy
YOLO_EPOCHS = 50
YOLO_IMG_SIZE = 640
YOLO_BATCH = 16
YOLO_PATIENCE = 15


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for d in (CLS_MODELS_DIR, YOLO_MODELS_DIR, FIGURES_DIR, METRICS_DIR,
              SAMPLE_IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def check_path(path: Path, name: str) -> Path:
    """Return ``path`` if it exists, otherwise raise a helpful error."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found at '{path}'. Update src/config.py or set the "
            f"matching environment variable (CLS_DATA_DIR / DET_DATA_DIR)."
        )
    return path
