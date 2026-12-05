"""
Plotting helpers shared by the EDA, training and evaluation steps.
Every function saves its figure to disk (if ``save_path`` is given) and
returns the Matplotlib figure so notebooks can display it inline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import sys

import matplotlib

if "ipykernel" not in sys.modules:   # scripts: no GUI needed; notebooks: inline
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from PIL import Image  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
CLASS_COLORS = {"bird": "#2a9d8f", "drone": "#e76f51"}


def _save(fig, save_path: Optional[Path]):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------
def plot_class_distribution(summary: pd.DataFrame,
                            save_path: Optional[Path] = None):
    """Grouped bar chart of image counts per split and class."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=summary, x="split", y="count", hue="class",
                palette=CLASS_COLORS, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", padding=2, fontsize=9)
    ax.set_title("Classification dataset — images per split and class")
    ax.set_xlabel("")
    ax.set_ylabel("Images")
    return _save(fig, save_path)


def plot_image_grid(paths: Sequence[str], titles: Sequence[str],
                    ncols: int = 6, suptitle: str = "",
                    save_path: Optional[Path] = None):
    """Show images in a grid with a title under each one."""
    n = len(paths)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, p, t in zip(axes, paths, titles):
        try:
            ax.imshow(Image.open(p).convert("RGB"))
        except OSError:
            ax.text(0.5, 0.5, "unreadable", ha="center", va="center")
        ax.set_title(t, fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_image_sizes(sizes: pd.DataFrame, save_path: Optional[Path] = None):
    """Scatter of original image widths vs heights, coloured by class."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(data=sizes, x="width", y="height", hue="class",
                    palette=CLASS_COLORS, alpha=0.6, s=20, ax=ax)
    ax.set_title("Original image resolution (sample)")
    return _save(fig, save_path)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def plot_history(history: pd.DataFrame, title: str,
                 save_path: Optional[Path] = None):
    """Training vs validation accuracy and loss curves.

    ``history`` needs columns accuracy, val_accuracy, loss, val_loss and an
    optional ``phase`` column (a dashed line marks where fine-tuning starts).
    """
    epochs = np.arange(1, len(history) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(epochs, history[metric], label=f"train {metric}", lw=2)
        ax.plot(epochs, history[f"val_{metric}"], label=f"val {metric}", lw=2)
        if "phase" in history and history["phase"].nunique() > 1:
            start = int((history["phase"] == "finetune").idxmax()) + 1
            ax.axvline(start - 0.5, ls="--", c="grey", lw=1)
            ax.text(start - 0.3, ax.get_ylim()[1], " fine-tune", va="top",
                    fontsize=9, color="grey")
        ax.set_xlabel("Epoch")
        ax.set_title(metric.capitalize())
        ax.legend()
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, save_path)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, labels: List[str], title: str,
                          save_path: Optional[Path] = None):
    """Annotated confusion matrix with counts and row-normalised %."""
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    annot = np.array([[f"{c}\n{p:.1%}" for c, p in zip(r1, r2)]
                      for r1, r2 in zip(cm, pct)])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax,
                annot_kws={"fontsize": 12})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return _save(fig, save_path)


def plot_model_comparison(df: pd.DataFrame, save_path: Optional[Path] = None):
    """Grouped bars of test Accuracy / Precision / Recall / F1 per model."""
    metrics = ["test_accuracy", "test_precision", "test_recall", "test_f1"]
    long = df.melt(id_vars="model", value_vars=metrics,
                   var_name="metric", value_name="score")
    long["metric"] = long["metric"].str.replace("test_", "").str.capitalize()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=long, x="metric", y="score", hue="model", ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", padding=2, fontsize=8)
    ax.set_ylim(max(0.0, long["score"].min() - 0.1), 1.02)
    ax.set_xlabel("")
    ax.set_title("Model comparison on the test set")
    ax.legend(loc="lower right")
    return _save(fig, save_path)
