"""
Exploratory data analysis for both datasets.

Usage (from the project root):
    python -m src.eda                  # classification + detection EDA
    python -m src.eda --skip-corrupt-check

Outputs (reports/):
    metrics/cls_dataset_summary.csv     counts vs brief, corrupted files
    metrics/det_dataset_summary.csv     images, labels, boxes per class
    figures/cls_class_distribution.png
    figures/cls_samples_<split>.png
    figures/cls_image_sizes.png
    figures/cls_augmentation_preview.png
    figures/det_class_instances.png
    figures/det_box_sizes.png
    figures/det_samples.png
Also copies a few test images into assets/sample_images/ for the app.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from src import config
from src.preprocessing import (build_augmentation, compute_class_weights,
                               dataset_summary, image_size_stats,
                               list_split_files)
from src.visualize import (CLASS_COLORS, plot_class_distribution,
                           plot_image_grid, plot_image_sizes)

BOX_COLORS_BGR = {0: (143, 157, 42), 1: (81, 111, 231)}  # bird teal, drone orange


# --------------------------------------------------------------------------
# Classification EDA
# --------------------------------------------------------------------------
def classification_eda(data_dir: Path = config.CLS_DATA_DIR,
                       check_corrupt: bool = True) -> pd.DataFrame:
    """Integrity check, class balance, sample grids and size statistics."""
    config.ensure_dirs()
    config.check_path(data_dir, "Classification dataset")

    summary = dataset_summary(data_dir, check_corrupt=check_corrupt)
    summary.to_csv(config.METRICS_DIR / "cls_dataset_summary.csv", index=False)
    print("Classification dataset summary:\n", summary.to_string(index=False))
    if not summary["matches"].all():
        print("WARNING: some counts differ from the project brief.")
    if summary["corrupted"].sum():
        print(f"WARNING: {summary['corrupted'].sum()} corrupted image(s) "
              "found — they are skipped automatically during training.")

    # Class imbalance on the training split
    _, train_labels = list_split_files(data_dir, "train")
    counts = Counter(train_labels)
    ratio = max(counts.values()) / min(counts.values())
    weights = compute_class_weights(train_labels)
    print(f"Train imbalance ratio (majority/minority): {ratio:.3f}")
    print(f"Class weights to apply: {weights}")

    plt.close(plot_class_distribution(
        summary, config.FIGURES_DIR / "cls_class_distribution.png"))

    rng = np.random.default_rng(config.SEED)
    for split in config.SPLITS:
        paths, labels = list_split_files(data_dir, split)
        picks = []
        for cls in (0, 1):
            idx = [i for i, l in enumerate(labels) if l == cls]
            picks += list(rng.choice(idx, size=min(6, len(idx)), replace=False))
        plt.close(plot_image_grid(
            [paths[i] for i in picks],
            [config.CLASS_NAMES[labels[i]] for i in picks],
            ncols=6, suptitle=f"Sample images — {split}",
            save_path=config.FIGURES_DIR / f"cls_samples_{split}.png"))

    sizes = image_size_stats(data_dir, "train")
    print("Original image size (train sample):\n",
          sizes.groupby("class")[["width", "height"]]
          .agg(["min", "median", "max"]).to_string())
    plt.close(plot_image_sizes(sizes, config.FIGURES_DIR / "cls_image_sizes.png"))

    augmentation_preview(data_dir)
    return summary


def augmentation_preview(data_dir: Path = config.CLS_DATA_DIR, n_aug: int = 5):
    """Show one bird and one drone image with several random augmentations."""
    paths, labels = list_split_files(data_dir, "train")
    aug = build_augmentation()
    picks = [labels.index(0), labels.index(1)]
    fig, axes = plt.subplots(2, n_aug + 1, figsize=(2.4 * (n_aug + 1), 5))
    for row, i in enumerate(picks):
        img = tf.io.decode_image(tf.io.read_file(paths[i]), channels=3,
                                 expand_animations=False)
        img = tf.image.resize(img, config.IMG_SIZE) / 255.0
        axes[row, 0].imshow(img.numpy())
        axes[row, 0].set_title(f"original ({config.CLASS_NAMES[labels[i]]})",
                               fontsize=9)
        for j in range(1, n_aug + 1):
            crop = tf.image.random_crop(
                img, [int(config.IMG_SIZE[0] * 0.85), int(config.IMG_SIZE[1] * 0.85), 3])
            crop = tf.image.resize(crop, config.IMG_SIZE)
            out = tf.clip_by_value(aug(crop[None], training=True)[0], 0, 1)
            axes[row, j].imshow(out.numpy())
            axes[row, j].set_title(f"augmented #{j}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Augmentation preview (crop, flip, rotate, zoom, brightness)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "cls_augmentation_preview.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Detection EDA
# --------------------------------------------------------------------------
def read_yolo_labels(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Parse a YOLO label file into (cls, xc, yc, w, h) tuples."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) == 5:
            c, *xywh = parts
            boxes.append((int(c), *map(float, xywh)))
    return boxes


def detection_eda(data_dir: Path = config.DET_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Image/label pairing, class instances, box sizes and annotated samples."""
    config.ensure_dirs()
    config.check_path(data_dir, "Object detection dataset")
    rows, boxes = [], []
    for split in config.SPLITS:
        img_dir = config.check_path(data_dir / split / "images", f"{split}/images")
        lbl_dir = config.check_path(data_dir / split / "labels", f"{split}/labels")
        imgs = {p.stem: p for p in img_dir.iterdir()
                if p.suffix.lower() in config.IMG_EXTENSIONS}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")}
        cls_counter, empty, malformed = Counter(), 0, 0
        for stem, lp in lbls.items():
            raw = [ln for ln in lp.read_text().strip().splitlines() if ln.strip()]
            parsed = read_yolo_labels(lp)
            malformed += len(raw) - len(parsed)
            if not parsed:
                empty += 1
            for c, xc, yc, w, h in parsed:
                cls_counter[c] += 1
                boxes.append({"split": split,
                              "class": config.DET_CLASS_NAMES[c],
                              "width": w, "height": h, "area": w * h})
        rows.append({
            "split": split,
            "images": len(imgs),
            "labels": len(lbls),
            "images_without_label": len(set(imgs) - set(lbls)),
            "labels_without_image": len(set(lbls) - set(imgs)),
            "background_images": empty,
            "malformed_lines": malformed,
            "bird_boxes": cls_counter.get(0, 0),
            "drone_boxes": cls_counter.get(1, 0),
        })
    summary = pd.DataFrame(rows)
    box_df = pd.DataFrame(boxes)
    summary.to_csv(config.METRICS_DIR / "det_dataset_summary.csv", index=False)
    print("\nDetection dataset summary:\n", summary.to_string(index=False))

    # Class instances per split
    inst = summary.melt(id_vars="split", value_vars=["bird_boxes", "drone_boxes"],
                        var_name="class", value_name="boxes")
    inst["class"] = inst["class"].str.replace("_boxes", "")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=inst, x="split", y="boxes", hue="class",
                palette=CLASS_COLORS, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", padding=2, fontsize=9)
    ax.set_title("Detection dataset — bounding boxes per class")
    fig.savefig(config.FIGURES_DIR / "det_class_instances.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # Box size distribution (normalised width/height)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.scatterplot(data=box_df.sample(min(3000, len(box_df)),
                                       random_state=config.SEED),
                    x="width", y="height", hue="class", palette=CLASS_COLORS,
                    alpha=0.4, s=12, ax=axes[0])
    axes[0].set_title("Normalised box width vs height")
    sns.histplot(data=box_df, x="area", hue="class", palette=CLASS_COLORS,
                 bins=40, log_scale=True, element="step", ax=axes[1])
    axes[1].set_title("Box area (fraction of image, log scale)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "det_box_sizes.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    _plot_detection_samples(data_dir)
    return {"summary": summary, "boxes": box_df}


def draw_yolo_boxes(img_bgr: np.ndarray, boxes) -> np.ndarray:
    """Draw YOLO-format ground-truth boxes on a BGR image."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    for c, xc, yc, bw, bh in boxes:
        x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        color = BOX_COLORS_BGR.get(c, (255, 255, 255))
        thick = max(2, w // 300)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        cv2.putText(out, config.DET_CLASS_NAMES[c], (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 900), color, thick)
    return out


def _plot_detection_samples(data_dir: Path, n: int = 12):
    img_dir = data_dir / "train" / "images"
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in config.IMG_EXTENSIONS)
    rng = np.random.default_rng(config.SEED)
    picks = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax, i in zip(axes.ravel(), picks):
        p = paths[i]
        img = cv2.imread(str(p))
        if img is None:
            ax.axis("off")
            continue
        boxes = read_yolo_labels(data_dir / "train" / "labels" / f"{p.stem}.txt")
        ax.imshow(cv2.cvtColor(draw_yolo_boxes(img, boxes), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{len(boxes)} box(es)", fontsize=9)
        ax.axis("off")
    fig.suptitle("Detection samples with ground-truth boxes (train)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "det_samples.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def copy_sample_images(cls_dir: Path = config.CLS_DATA_DIR,
                       det_dir: Path = config.DET_DATA_DIR, per_class: int = 3):
    """Copy a few test images into assets/sample_images for the Streamlit app."""
    config.ensure_dirs()
    rng = np.random.default_rng(config.SEED)
    if cls_dir.exists():
        paths, labels = list_split_files(cls_dir, "test")
        for cls in (0, 1):
            idx = [i for i, l in enumerate(labels) if l == cls]
            n = min(per_class, len(idx))
            for k, i in enumerate(rng.choice(idx, n, replace=False)):
                shutil.copy2(paths[i], config.SAMPLE_IMAGES_DIR /
                             f"cls_{config.CLASS_NAMES[cls]}_{k + 1}.jpg")
    det_imgs = det_dir / "test" / "images"
    if det_imgs.exists():
        files = sorted(p for p in det_imgs.iterdir()
                       if p.suffix.lower() in config.IMG_EXTENSIONS)
        n = min(per_class * 2, len(files))
        for k, i in enumerate(rng.choice(len(files), n, replace=False)):
            shutil.copy2(files[i], config.SAMPLE_IMAGES_DIR / f"det_scene_{k + 1}.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cls-dir", type=Path, default=config.CLS_DATA_DIR)
    parser.add_argument("--det-dir", type=Path, default=config.DET_DATA_DIR)
    parser.add_argument("--skip-corrupt-check", action="store_true")
    args = parser.parse_args()
    classification_eda(args.cls_dir, check_corrupt=not args.skip_corrupt_check)
    detection_eda(args.det_dir)
    copy_sample_images(args.cls_dir, args.det_dir)
    print(f"\nFigures saved to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
