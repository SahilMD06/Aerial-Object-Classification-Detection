"""
Data loading, integrity checks, preprocessing and augmentation for the
Bird-vs-Drone classification dataset.

Pipeline (per image):
    decode -> resize to 224x224 -> scale to [0, 1]
    (train only) random crop -> flips -> rotation -> zoom -> brightness

Images are fed to every model already normalised to [0, 1]; any
backbone-specific scaling happens *inside* the model (see ``models.py``), so
inference code only ever needs ``load_image_for_model``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from src import config

AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------
# Directory integrity
# --------------------------------------------------------------------------
def list_split_files(data_dir: Path, split: str) -> Tuple[List[str], List[int]]:
    """Return image paths and integer labels for one split.

    Args:
        data_dir: Root of the classification dataset (contains train/valid/test).
        split: One of ``config.SPLITS``.

    Returns:
        (paths, labels) where label 0 = bird and 1 = drone.
    """
    split_dir = config.check_path(Path(data_dir) / split, f"'{split}' split")
    paths, labels = [], []
    for label, cls in enumerate(config.CLASS_NAMES):
        cls_dir = config.check_path(split_dir / cls, f"'{split}/{cls}' folder")
        files = sorted(p for p in cls_dir.iterdir()
                       if p.suffix.lower() in config.IMG_EXTENSIONS)
        paths.extend(str(p) for p in files)
        labels.extend([label] * len(files))
    return paths, labels


def find_corrupted_images(paths: List[str]) -> List[str]:
    """Return the subset of ``paths`` that cannot be opened as images."""
    bad = []
    for p in paths:
        try:
            with Image.open(p) as img:
                img.verify()               # cheap structural check
            with Image.open(p) as img:
                img.convert("RGB").load()  # full decode catches truncation
        except (UnidentifiedImageError, OSError, SyntaxError):
            bad.append(p)
    return bad


def dataset_summary(data_dir: Path = config.CLS_DATA_DIR,
                    check_corrupt: bool = True) -> pd.DataFrame:
    """Count images per split/class and compare against the brief.

    Returns a DataFrame with columns
    ``split, class, count, expected, matches, corrupted``.
    """
    rows = []
    for split in config.SPLITS:
        paths, labels = list_split_files(data_dir, split)
        bad = set(find_corrupted_images(paths)) if check_corrupt else set()
        counts = Counter(labels)
        for idx, cls in enumerate(config.CLASS_NAMES):
            expected = config.EXPECTED_COUNTS.get(split, {}).get(cls)
            n_bad = sum(1 for p, l in zip(paths, labels) if l == idx and p in bad)
            rows.append({
                "split": split,
                "class": cls,
                "count": counts.get(idx, 0),
                "expected": expected,
                "matches": counts.get(idx, 0) == expected,
                "corrupted": n_bad,
            })
    return pd.DataFrame(rows)


def image_size_stats(data_dir: Path = config.CLS_DATA_DIR,
                     split: str = "train", sample: int = 400) -> pd.DataFrame:
    """Return width/height of a random sample of images from one split."""
    paths, labels = list_split_files(data_dir, split)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(paths), size=min(sample, len(paths)), replace=False)
    rows = []
    for i in idx:
        try:
            with Image.open(paths[i]) as img:
                rows.append({"class": config.CLASS_NAMES[labels[i]],
                             "width": img.width, "height": img.height})
        except (UnidentifiedImageError, OSError):
            continue
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Class imbalance
# --------------------------------------------------------------------------
def compute_class_weights(labels: List[int]) -> Optional[Dict[int, float]]:
    """Return balanced class weights, or ``None`` if the data is balanced.

    Uses the scikit-learn "balanced" formula n_samples / (n_classes * n_c).
    """
    counts = Counter(labels)
    ratio = max(counts.values()) / max(min(counts.values()), 1)
    if ratio < config.IMBALANCE_THRESHOLD:
        return None
    n, k = len(labels), len(counts)
    return {c: n / (k * counts[c]) for c in sorted(counts)}


# --------------------------------------------------------------------------
# tf.data pipelines
# --------------------------------------------------------------------------
def _decode_and_resize(path: tf.Tensor, label: tf.Tensor):
    """Read an image file, resize to IMG_SIZE and return uint8 + float label."""
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, config.IMG_SIZE, antialias=True)
    img = tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8)   # compact for cache
    return img, tf.cast(label, tf.float32)[None]              # shape (1,)


def _to_unit_range(img: tf.Tensor, label: tf.Tensor):
    """Normalise uint8 pixels to float32 in [0, 1]."""
    return tf.cast(img, tf.float32) / 255.0, label


def _random_crop(img: tf.Tensor, label: tf.Tensor):
    """Randomly crop 80-100% of the image and resize back to IMG_SIZE."""
    h, w = config.IMG_SIZE
    scale = tf.random.uniform([], 0.80, 1.0)
    ch = tf.cast(tf.cast(h, tf.float32) * scale, tf.int32)
    cw = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)
    img = tf.image.random_crop(img, size=tf.stack([ch, cw, 3]))
    img = tf.image.resize(img, config.IMG_SIZE)
    return img, label


def build_augmentation() -> keras.Sequential:
    """Batch-level augmentation: flips, rotation, zoom and brightness."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.15, fill_mode="reflect"),
        keras.layers.RandomZoom((-0.15, 0.15), fill_mode="reflect"),
        keras.layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
    ], name="augmentation")


def make_dataset(paths: List[str], labels: List[int], training: bool,
                 batch_size: int = config.BATCH_SIZE,
                 cache: bool = True) -> tf.data.Dataset:
    """Build a batched, prefetched ``tf.data.Dataset``.

    Args:
        paths: Image file paths.
        labels: Integer labels aligned with ``paths``.
        training: If True, shuffle and apply the augmentation pipeline.
        batch_size: Batch size.
        cache: Cache decoded uint8 images in memory (~400 MB for train).
    """
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_decode_and_resize, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    ds = ds.map(_to_unit_range, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.shuffle(len(paths), seed=config.SEED,
                        reshuffle_each_iteration=True)
        ds = ds.map(_random_crop, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    if training:
        aug = build_augmentation()
        ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True),
                                                   0.0, 1.0), y),
                    num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def load_splits(data_dir: Path = config.CLS_DATA_DIR,
                batch_size: int = config.BATCH_SIZE,
                skip_corrupted: bool = True,
                max_per_split: Optional[int] = None) -> Dict[str, dict]:
    """Load train/valid/test as tf.data pipelines plus their raw file lists.

    Args:
        data_dir: Dataset root.
        batch_size: Batch size for all splits.
        skip_corrupted: Drop files that fail to decode.
        max_per_split: Optional cap per split (for quick smoke tests).

    Returns:
        ``{split: {"ds": Dataset, "paths": [...], "labels": [...]}}``
    """
    config.check_path(data_dir, "Classification dataset")
    out = {}
    for split in config.SPLITS:
        paths, labels = list_split_files(data_dir, split)
        if skip_corrupted:
            bad = set(find_corrupted_images(paths))
            if bad:
                print(f"[{split}] skipping {len(bad)} corrupted image(s)")
            keep = [(p, l) for p, l in zip(paths, labels) if p not in bad]
            paths, labels = map(list, zip(*keep)) if keep else ([], [])
        if max_per_split:
            rng = np.random.default_rng(config.SEED)
            idx = rng.permutation(len(paths))[:max_per_split]
            paths = [paths[i] for i in idx]
            labels = [labels[i] for i in idx]
        out[split] = {
            "ds": make_dataset(paths, labels, training=(split == "train"),
                               batch_size=batch_size),
            "paths": paths,
            "labels": labels,
        }
    return out


# --------------------------------------------------------------------------
# Single-image preprocessing (inference / Streamlit)
# --------------------------------------------------------------------------
def load_image_for_model(image: Image.Image) -> np.ndarray:
    """Convert a PIL image into a (1, 224, 224, 3) float32 array in [0, 1]."""
    img = image.convert("RGB").resize(config.IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[None, ...]
