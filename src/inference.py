"""
Inference helpers used by the Streamlit app (and usable from the CLI).

    python -m src.inference path/to/image.jpg                # best classifier
    python -m src.inference path/to/image.jpg --model custom_cnn
    python -m src.inference path/to/image.jpg --detect       # YOLOv8
"""

from __future__ import annotations

import argparse
import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from src import config

ImageInput = Union[str, Path, bytes, Image.Image]


def open_image(source: ImageInput) -> Image.Image:
    """Open a path, raw bytes or PIL image as an RGB PIL image.

    Raises:
        ValueError: if the input is not a readable image.
    """
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        else:
            img = Image.open(config.check_path(Path(source), "image"))
        img.load()
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not read the image: {exc}") from exc


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------
@dataclass
class ClassificationResult:
    label: str          # "bird" or "drone"
    confidence: float   # probability of the predicted label, 0-1
    prob_drone: float
    prob_bird: float


class Classifier:
    """Wraps a saved Keras classifier whose output is P(drone)."""

    def __init__(self, model_path: Union[str, Path]):
        from src.models import load_classifier  # imports TensorFlow lazily

        self.path = config.check_path(Path(model_path), "classifier")
        self.model = load_classifier(self.path)

    def predict(self, image: ImageInput) -> ClassificationResult:
        from src.preprocessing import load_image_for_model

        arr = load_image_for_model(open_image(image))
        p_drone = float(self.model.predict(arr, verbose=0).ravel()[0])
        label = "drone" if p_drone >= 0.5 else "bird"
        conf = p_drone if label == "drone" else 1.0 - p_drone
        return ClassificationResult(label, conf, p_drone, 1.0 - p_drone)


def classifier_paths() -> dict:
    """Map display names to saved classifier files that exist on disk."""
    names = {
        "best_model": "Best model (auto-selected)",
        "custom_cnn": "Custom CNN",
        "tl_mobilenetv2": "Transfer Learning — MobileNetV2",
        "tl_efficientnetb0": "Transfer Learning — EfficientNetB0",
        "tl_resnet50": "Transfer Learning — ResNet50",
    }
    return {label: config.CLS_MODELS_DIR / f"{key}.keras"
            for key, label in names.items()
            if (config.CLS_MODELS_DIR / f"{key}.keras").exists()}


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
@dataclass
class Detection:
    label: str
    confidence: float
    box_xyxy: List[float]   # pixel coordinates x1, y1, x2, y2


class Detector:
    """Wraps a YOLOv8 ``best.pt`` model.

    By default the model runs in a dedicated worker process (see
    ``yolo_worker.py``) so it can coexist with a TensorFlow classifier in
    the same app. Pass ``isolate=False`` to run it in-process instead.
    """

    def __init__(self, weights: Union[str, Path] = config.YOLO_MODELS_DIR / "best.pt",
                 isolate: bool = True):
        from src import yolo_worker

        self.path = config.check_path(Path(weights), "YOLOv8 weights")
        self._client = None
        self._model = None
        if isolate:
            self._client = yolo_worker.YoloClient(self.path, config.PROJECT_ROOT)
        else:
            from ultralytics import YOLO

            self._model = YOLO(str(self.path))

    def predict(self, image: ImageInput, conf: float = 0.25,
                iou: float = 0.45) -> Tuple[np.ndarray, List[Detection]]:
        """Return (annotated RGB numpy image, list of Detection)."""
        from src import yolo_worker

        buf = io.BytesIO()
        open_image(image).save(buf, format="PNG")
        if self._client is not None:
            annotated, raw = self._client.predict(buf.getvalue(), conf, iou,
                                                  config.YOLO_IMG_SIZE)
        else:
            annotated, raw = yolo_worker._predict(self._model, buf.getvalue(),
                                                  conf, iou, config.YOLO_IMG_SIZE)
        return annotated, [Detection(lbl, c, b) for lbl, c, b in raw]

    def close(self) -> None:
        """Stop the worker process (if any)."""
        if self._client is not None:
            self._client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="best_model",
                        help="classifier key, e.g. custom_cnn or tl_mobilenetv2")
    parser.add_argument("--detect", action="store_true")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    if args.detect:
        annotated, dets = Detector(isolate=False).predict(args.image, conf=args.conf)
        out = args.image.with_name(f"{args.image.stem}_detected.jpg")
        Image.fromarray(annotated).save(out)
        for d in dets:
            print(f"{d.label:6s} {d.confidence:.2%}  box={[round(v) for v in d.box_xyxy]}")
        print(f"Annotated image saved to {out}")
    else:
        res = Classifier(config.CLS_MODELS_DIR / f"{args.model}.keras").predict(args.image)
        print(f"{res.label.upper()} ({res.confidence:.2%})")


if __name__ == "__main__":
    main()
