"""
Train a Bird-vs-Drone classifier.

Usage (from the project root):
    python -m src.train_classifier --model custom_cnn
    python -m src.train_classifier --model mobilenetv2
    python -m src.train_classifier --model efficientnetb0
    python -m src.train_classifier --model all          # CNN + default TL

Outputs for a model key such as ``custom_cnn`` or ``tl_mobilenetv2``:
    models/classification/<key>.keras            best checkpoint (val_loss)
    reports/metrics/<key>_history.csv            per-epoch metrics
    reports/metrics/<key>_train_meta.json        training time, epochs, weights
    reports/figures/<key>_curves.png             accuracy / loss curves
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import keras

from src import config
from src.models import (build_custom_cnn, build_transfer_model, compile_model,
                        load_classifier, unfreeze_top_layers)
from src.preprocessing import compute_class_weights, load_splits
from src.visualize import plot_history


def model_key(name: str) -> str:
    """Map a CLI model name to the file key used for outputs."""
    return "custom_cnn" if name == "custom_cnn" else f"tl_{name}"


def make_callbacks(ckpt_path: Path, csv_path: Path, append: bool = False):
    """EarlyStopping, ModelCheckpoint, ReduceLROnPlateau and CSVLogger."""
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss",
                                      patience=config.EARLY_STOP_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss",
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                          patience=config.REDUCE_LR_PATIENCE,
                                          min_lr=1e-7, verbose=1),
        keras.callbacks.CSVLogger(str(csv_path), append=append),
    ]


def _history_df(hist: keras.callbacks.History, phase: str) -> pd.DataFrame:
    df = pd.DataFrame(hist.history)
    df["phase"] = phase
    return df


def train(name: str, data: Optional[Dict] = None,
          epochs_scale: float = 1.0, max_per_split: Optional[int] = None,
          data_dir: Path = config.CLS_DATA_DIR) -> dict:
    """Train one model and save its checkpoint, history, curves and metadata.

    Args:
        name: ``custom_cnn`` or one of ``config.TL_BACKBONES``.
        data: Output of ``load_splits`` (loaded if not given).
        epochs_scale: Multiply every epoch budget (e.g. 0.05 for a smoke test).
        max_per_split: Optional cap on images per split (smoke tests).
        data_dir: Dataset root.

    Returns:
        The metadata dict that is also written to ``<key>_train_meta.json``.
    """
    config.ensure_dirs()
    keras.utils.set_random_seed(config.SEED)
    key = model_key(name)
    ckpt = config.CLS_MODELS_DIR / f"{key}.keras"
    csv_path = config.METRICS_DIR / f"{key}_history.csv"

    if data is None:
        data = load_splits(data_dir, max_per_split=max_per_split)
    train_ds, val_ds = data["train"]["ds"], data["valid"]["ds"]
    class_weight = compute_class_weights(data["train"]["labels"])
    print(f"Class weights: {class_weight}")

    def n_epochs(e: int) -> int:
        return max(1, round(e * epochs_scale))

    start = time.perf_counter()
    if name == "custom_cnn":
        model = compile_model(build_custom_cnn(), config.LR_CNN)
        model.summary()
        hist = model.fit(train_ds, validation_data=val_ds,
                         epochs=n_epochs(config.EPOCHS_CNN),
                         class_weight=class_weight,
                         callbacks=make_callbacks(ckpt, csv_path))
        history = _history_df(hist, "train")
        trainable_layers = None
    else:
        model, base = build_transfer_model(name)
        compile_model(model, config.LR_TL_HEAD)
        model.summary()
        callbacks = make_callbacks(ckpt, csv_path)
        # Phase 1 — feature extraction with a frozen backbone
        h1 = model.fit(train_ds, validation_data=val_ds,
                       epochs=n_epochs(config.EPOCHS_TL_HEAD),
                       class_weight=class_weight, callbacks=callbacks)
        # Phase 2 — fine-tune the top backbone layers at a low learning rate.
        # Re-use the same ModelCheckpoint so it only overwrites on a new best.
        trainable_layers = unfreeze_top_layers(base, config.FINETUNE_LAYERS)
        print(f"Fine-tuning: {trainable_layers} backbone layers unfrozen")
        compile_model(model, config.LR_TL_FINETUNE)
        ft_callbacks = make_callbacks(ckpt, csv_path, append=True)
        ft_callbacks[1] = callbacks[1]
        h2 = model.fit(train_ds, validation_data=val_ds,
                       epochs=n_epochs(config.EPOCHS_TL_FINETUNE),
                       class_weight=class_weight, callbacks=ft_callbacks)
        history = pd.concat([_history_df(h1, "head"),
                             _history_df(h2, "finetune")], ignore_index=True)
    train_time = time.perf_counter() - start

    history.index.name = "epoch"
    history.to_csv(csv_path)
    fig = plot_history(history, f"{key} — training curves",
                       config.FIGURES_DIR / f"{key}_curves.png")
    plt.close(fig)

    best_idx = int(history["val_loss"].idxmin())
    best_model = load_classifier(ckpt)
    meta = {
        "key": key,
        "architecture": name,
        "checkpoint": str(ckpt.relative_to(config.PROJECT_ROOT)),
        "training_time_sec": round(train_time, 1),
        "epochs_run": int(len(history)),
        "best_epoch": best_idx + 1,
        "best_train_accuracy": float(history.loc[best_idx, "accuracy"]),
        "best_val_accuracy": float(history.loc[best_idx, "val_accuracy"]),
        "best_val_loss": float(history.loc[best_idx, "val_loss"]),
        "best_val_f1": float(history.loc[best_idx, "val_f1"]),
        "total_params": int(best_model.count_params()),
        "finetuned_backbone_layers": trainable_layers,
        "class_weight": class_weight,
        "train_images": len(data["train"]["labels"]),
    }
    with open(config.METRICS_DIR / f"{key}_train_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all",
                        choices=["all", "custom_cnn", *config.TL_BACKBONES])
    parser.add_argument("--data-dir", type=Path, default=config.CLS_DATA_DIR)
    parser.add_argument("--epochs-scale", type=float, default=1.0,
                        help="scale every epoch budget (smoke test: 0.05)")
    parser.add_argument("--max-per-split", type=int, default=None,
                        help="cap images per split (smoke test)")
    args = parser.parse_args()

    names = (["custom_cnn", config.DEFAULT_TL_BACKBONE]
             if args.model == "all" else [args.model])
    data = load_splits(args.data_dir, max_per_split=args.max_per_split)
    for name in names:
        print(f"\n{'=' * 70}\nTraining {name}\n{'=' * 70}")
        train(name, data=data, epochs_scale=args.epochs_scale)


if __name__ == "__main__":
    main()
