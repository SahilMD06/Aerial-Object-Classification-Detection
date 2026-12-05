"""
Evaluate trained classifiers on the unseen test set, compare them and export
the best one for deployment.

Usage (from the project root):
    python -m src.evaluate                 # every model in models/classification
    python -m src.evaluate --select-on test

Outputs:
    reports/metrics/<key>_classification_report.txt / .json
    reports/figures/<key>_confusion_matrix.png
    reports/figures/<key>_misclassified.png
    reports/metrics/model_comparison.csv  (+ .md)
    reports/figures/model_comparison.png
    models/classification/best_model.keras + best_model.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

from src import config
from src.models import load_classifier
from src.preprocessing import load_splits
from src.visualize import (plot_confusion_matrix, plot_image_grid,
                           plot_model_comparison)

BEST_MODEL_PATH = config.CLS_MODELS_DIR / "best_model.keras"
BEST_META_PATH = config.CLS_MODELS_DIR / "best_model.json"


def _metrics(y_true, y_pred, prefix: str) -> Dict[str, float]:
    """Accuracy / precision / recall / F1 with drone as the positive class."""
    return {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}_recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}_f1": f1_score(y_true, y_pred, zero_division=0),
        f"{prefix}_macro_f1": f1_score(y_true, y_pred, average="macro",
                                       zero_division=0),
    }


def predict(model, ds) -> np.ndarray:
    """Return P(drone) for every image in a (non-shuffled) dataset."""
    return model.predict(ds, verbose=0).ravel()


def evaluate_model(key: str, data: Dict, threshold: float = 0.5) -> Dict:
    """Evaluate one saved model on the validation and test splits.

    Saves the confusion matrix, classification report and a grid of
    misclassified test images, and returns a flat dict of metrics.
    """
    path = config.CLS_MODELS_DIR / f"{key}.keras"
    model = load_classifier(config.check_path(path, f"model '{key}'"))
    names = config.CLASS_NAMES
    row: Dict = {"model": key}

    for split in ("valid", "test"):
        y_true = np.array(data[split]["labels"])
        t0 = time.perf_counter()
        probs = predict(model, data[split]["ds"])
        elapsed = time.perf_counter() - t0
        y_pred = (probs >= threshold).astype(int)
        row.update(_metrics(y_true, y_pred, split))
        if split != "test":
            continue

        row["test_ms_per_image"] = 1000 * elapsed / max(len(y_true), 1)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig = plot_confusion_matrix(
            cm, names, f"{key} — test set",
            config.FIGURES_DIR / f"{key}_confusion_matrix.png")
        plt.close(fig)

        report_txt = classification_report(y_true, y_pred, target_names=names,
                                           digits=4, zero_division=0)
        report_js = classification_report(y_true, y_pred, target_names=names,
                                          output_dict=True, zero_division=0)
        (config.METRICS_DIR / f"{key}_classification_report.txt").write_text(
            f"{key} — test set ({len(y_true)} images)\n\n{report_txt}\n"
            f"Confusion matrix (rows = actual, cols = predicted; {names}):\n"
            f"{cm}\n")
        with open(config.METRICS_DIR / f"{key}_classification_report.json",
                  "w") as f:
            json.dump(report_js, f, indent=2)
        print(f"\n{key} — test set\n{report_txt}")

        wrong = np.where(y_pred != y_true)[0][:18]
        if len(wrong):
            paths = [data["test"]["paths"][i] for i in wrong]
            titles = [f"true {names[y_true[i]]} / pred {names[y_pred[i]]}\n"
                      f"P(drone)={probs[i]:.2f}" for i in wrong]
            fig = plot_image_grid(paths, titles, ncols=6,
                                  suptitle=f"{key} — misclassified test images",
                                  save_path=config.FIGURES_DIR / f"{key}_misclassified.png")
            plt.close(fig)
        row["test_errors"] = int(len(np.where(y_pred != y_true)[0]))

    # Training metadata (time, epochs, best-epoch accuracies)
    meta_path = config.METRICS_DIR / f"{key}_train_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        row["training_time_min"] = meta["training_time_sec"] / 60
        row["epochs_run"] = meta["epochs_run"]
        row["total_params_M"] = meta["total_params"] / 1e6
        # Generalisation: how far accuracy drops from train -> val -> test
        row["train_val_gap"] = meta["best_train_accuracy"] - row["valid_accuracy"]
    row["val_test_gap"] = row["valid_accuracy"] - row["test_accuracy"]
    return row


def available_models() -> List[str]:
    """Model keys with a saved checkpoint (excluding the exported copy)."""
    return sorted(p.stem for p in config.CLS_MODELS_DIR.glob("*.keras")
                  if p.stem != "best_model")


def compare_and_export(keys: Optional[List[str]] = None,
                       select_on: str = "valid",
                       data_dir: Path = config.CLS_DATA_DIR,
                       data: Optional[Dict] = None) -> pd.DataFrame:
    """Evaluate every model, write the comparison table and export the best.

    Args:
        keys: Model keys to compare (default: all saved checkpoints).
        select_on: ``valid`` (recommended — the test set stays unseen by model
            selection) or ``test``. The best model has the highest F1 on that
            split; ties are broken by accuracy, then by fewer parameters.
        data_dir: Dataset root.
        data: Pre-loaded output of ``load_splits``.
    """
    config.ensure_dirs()
    keys = keys or available_models()
    if not keys:
        raise FileNotFoundError("No trained models found in "
                                f"{config.CLS_MODELS_DIR}. Train first.")
    data = data or load_splits(data_dir)
    df = pd.DataFrame([evaluate_model(k, data) for k in keys])

    sort_cols = [f"{select_on}_f1", f"{select_on}_accuracy"]
    ascending = [False, False]
    if "total_params_M" in df:
        sort_cols.append("total_params_M")
        ascending.append(True)
    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    df["selected"] = False
    df.loc[0, "selected"] = True

    out_csv = config.METRICS_DIR / "model_comparison.csv"
    df.round(4).to_csv(out_csv, index=False)
    (config.METRICS_DIR / "model_comparison.md").write_text(
        df.round(4).to_markdown(index=False))
    fig = plot_model_comparison(df, config.FIGURES_DIR / "model_comparison.png")
    plt.close(fig)

    best = df.iloc[0]
    shutil.copy2(config.CLS_MODELS_DIR / f"{best['model']}.keras",
                 BEST_MODEL_PATH)
    meta = {
        "source_model": best["model"],
        "selected_on": f"{select_on}_f1",
        "class_names": config.CLASS_NAMES,
        "positive_class": "drone",
        "output": "sigmoid probability of 'drone'",
        "input_size": list(config.IMG_SIZE),
        "input_range": [0.0, 1.0],
        "threshold": 0.5,
        "test_accuracy": float(best["test_accuracy"]),
        "test_f1": float(best["test_f1"]),
    }
    BEST_META_PATH.write_text(json.dumps(meta, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nModel comparison:\n", df.round(4))
    print(f"\nBest model: {best['model']} -> exported to {BEST_MODEL_PATH}")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=None,
                        help="model keys, e.g. custom_cnn tl_mobilenetv2")
    parser.add_argument("--select-on", choices=["valid", "test"], default="valid")
    parser.add_argument("--data-dir", type=Path, default=config.CLS_DATA_DIR)
    args = parser.parse_args()
    compare_and_export(args.models, args.select_on, args.data_dir)


if __name__ == "__main__":
    main()
