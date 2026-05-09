"""
data/dataset.py
===============
Dataset loading, preprocessing, augmentation, and splitting.

All image processing uses minicv (the library from Milestone 1).
NumPy is used only for array operations and model math.

Pipeline
--------
1. Scan TRAIN_DIR and TEST_DIR for images.
2. Split train → train + validation (VAL_SPLIT fraction).
3. Preprocessing: resize to IMG_SIZE, normalize (minmax to [0,1]).
4. Augmentation: applied to training samples only (5 transforms).
5. Feature extraction: called from features/extractor.py.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Make sure minicv is importable (adjust path if needed)
MINICV_PATH = r"C:\Users\hagga\Documents\CSE480s\minicv_milestone1"
if MINICV_PATH not in sys.path:
    sys.path.insert(0, MINICV_PATH)

import minicv.io         as mio
import minicv.transforms as mtr
import minicv.utils      as mu
import minicv.filtering  as mf

from config import (
    TRAIN_DIR, TEST_DIR, CLASSES, IMG_SIZE,
    VAL_SPLIT, RANDOM_SEED
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ── 1. Scan dataset from disk ──────────────────────────────────────────────

def scan_dataset(root_dir: str):
    """Return (paths, labels) lists by scanning class sub-folders.

    Parameters
    ----------
    root_dir : str
        Directory containing one sub-folder per class.

    Returns
    -------
    paths  : list of str
    labels : list of int   (index into CLASSES)
    """
    paths, labels = [], []
    for label, cls in enumerate(CLASSES):
        cls_dir = os.path.join(root_dir, cls)
        if not os.path.isdir(cls_dir):
            print(f"  [warn] class folder not found: {cls_dir}")
            continue
        for fname in os.listdir(cls_dir):
            if Path(fname).suffix.lower() in EXTENSIONS:
                paths.append(os.path.join(cls_dir, fname))
                labels.append(label)
    return paths, labels


# ── 2. Train / Validation split ───────────────────────────────────────────

def train_val_split(paths, labels, val_frac=VAL_SPLIT, seed=RANDOM_SEED):
    """Stratified split of (paths, labels) into train and validation sets.

    Parameters
    ----------
    paths    : list of str
    labels   : list of int
    val_frac : float   fraction for validation
    seed     : int

    Returns
    -------
    train_paths, train_labels, val_paths, val_labels
    """
    rng = np.random.default_rng(seed)
    paths  = np.array(paths)
    labels = np.array(labels)

    train_idx, val_idx = [], []
    for cls in range(len(CLASSES)):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * val_frac))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())

    return (paths[train_idx].tolist(), labels[train_idx].tolist(),
            paths[val_idx].tolist(),   labels[val_idx].tolist())


# ── 3. Preprocessing ──────────────────────────────────────────────────────

def preprocess(img: np.ndarray, size=IMG_SIZE) -> np.ndarray:
    """Resize to *size* and normalise to [0, 1] (float64).

    Uses minicv.transforms.resize (bilinear) and minicv.utils.normalize.

    Parameters
    ----------
    img  : np.ndarray   raw uint8 image (H, W) or (H, W, 3)
    size : (int, int)   (height, width)

    Returns
    -------
    np.ndarray  float64, shape (H, W, 3), values in [0, 1]
    """
    h, w = size
    # Ensure RGB
    if img.ndim == 2:
        img = mio.gray_to_rgb(img)
    if img.shape[2] == 4:                         # drop alpha
        img = img[:, :, :3]

    img = mtr.resize(img, h, w, interpolation="bilinear")
    img = mu.normalize(img.astype(np.float64), mode="minmax")
    return img                                     # (H, W, 3) float64 [0,1]


# ── 4. Augmentation (training only, 5 transforms) ─────────────────────────

def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random augmentation transforms to a single image.

    Transforms (applied stochastically):
    1. Horizontal flip          (p=0.5)
    2. Random rotation          (p=0.5, angle in [-20, 20] deg)
    3. Random translation       (p=0.4, shift up to 8px)
    4. Gaussian noise addition  (p=0.4, sigma up to 0.05)
    5. Random brightness shift  (p=0.4, delta in [-0.15, 0.15])

    Parameters
    ----------
    img : np.ndarray   float64 (H, W, 3) in [0, 1]
    rng : np.random.Generator

    Returns
    -------
    np.ndarray   augmented image, same shape and dtype, clipped to [0, 1]
    """
    out = img.copy()

    # 1. Horizontal flip
    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()

    # 2. Random rotation
    if rng.random() < 0.5:
        angle = rng.uniform(-20, 20)
        out = mtr.rotate(out, angle, interpolation="bilinear")
        out = np.clip(out, 0.0, 1.0)

    # 3. Random translation
    if rng.random() < 0.4:
        tx = rng.uniform(-8, 8)
        ty = rng.uniform(-8, 8)
        out = mtr.translate(out, tx, ty, interpolation="bilinear")
        out = np.clip(out, 0.0, 1.0)

    # 4. Gaussian noise
    if rng.random() < 0.4:
        sigma = rng.uniform(0.005, 0.05)
        noise = rng.normal(0, sigma, out.shape)
        out   = np.clip(out + noise, 0.0, 1.0)

    # 5. Brightness shift
    if rng.random() < 0.4:
        delta = rng.uniform(-0.15, 0.15)
        out   = np.clip(out + delta, 0.0, 1.0)

    return out


# ── 5. Load all images into memory ────────────────────────────────────────

def load_split(paths, labels, augment_data=False,
               seed=RANDOM_SEED, verbose=True):
    """Load, preprocess (and optionally augment) a list of image paths.

    Parameters
    ----------
    paths        : list of str
    labels       : list of int
    augment_data : bool   if True apply augmentation to every image
    seed         : int
    verbose      : bool

    Returns
    -------
    images : np.ndarray  float64 (N, H, W, 3)
    labels : np.ndarray  int64   (N,)
    """
    rng = np.random.default_rng(seed)
    H, W = IMG_SIZE
    images_out = []
    labels_out = []
    failed     = 0

    for i, (p, lbl) in enumerate(zip(paths, labels)):
        if verbose and i % 500 == 0:
            print(f"  loading {i}/{len(paths)} ...", end="\r")
        try:
            img = mio.read_image(p)
            img = preprocess(img)
            if augment_data:
                img = augment(img, rng)
            images_out.append(img)
            labels_out.append(lbl)
        except Exception as e:
            failed += 1
            continue

    if verbose:
        print(f"  loaded {len(images_out)} images  ({failed} failed)      ")

    return (np.array(images_out, dtype=np.float64),
            np.array(labels_out,  dtype=np.int64))


# ── Class distribution plot ────────────────────────────────────────────────

def plot_class_distribution(labels, title="Class Distribution", save_path=None):
    """Bar chart of class counts.

    Parameters
    ----------
    labels    : array-like of int
    title     : str
    save_path : str or None
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.array(labels)
    counts = [int((labels == i).sum()) for i in range(len(CLASSES))]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(CLASSES, counts, color="#2E75B6", edgecolor="white")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Images")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                str(cnt), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.close()
    return counts
