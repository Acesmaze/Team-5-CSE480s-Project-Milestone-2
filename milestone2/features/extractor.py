"""
features/extractor.py
=====================
Feature extraction using minicv descriptors and MRMR feature selection.

Feature families (3 required)
------------------------------
1. HOG  — Histogram of Oriented Gradients  (gradient-based, shape)
2. LBP  — Local Binary Pattern histogram   (gradient-based, texture)
3. Color histogram — per-channel RGB histogram (global, colour)

All extraction uses minicv.features exclusively.
NumPy is used only for concatenation and array math.

MRMR
----
mrmr library is used for feature selection only (as allowed by the spec).
All feature *extraction* is done via minicv.
"""

import sys
import numpy as np

MINICV_PATH = r"C:\Users\hagga\Documents\CSE480s\minicv_milestone1"
if MINICV_PATH not in sys.path:
    sys.path.insert(0, MINICV_PATH)

import minicv.features as mfeat
import minicv.io       as mio

from config import HOG_CELL, HOG_BINS, HOG_BLOCK, LBP_RADIUS, LBP_POINTS, HIST_BINS, MRMR_K


# ── Feature index map ─────────────────────────────────────────────────────
# Documents the layout of the concatenated feature vector.
# Updated after first extraction call.
FEATURE_INDEX_MAP = {}


def extract_single(img: np.ndarray) -> np.ndarray:
    """Extract a concatenated feature vector from a single image.

    Parameters
    ----------
    img : np.ndarray
        Float64 image (H, W, 3) in [0, 1].  Scaled to [0, 255] internally
        for minicv descriptors that expect uint8 ranges.

    Returns
    -------
    np.ndarray
        1-D float64 feature vector.

    Feature layout (documented in FEATURE_INDEX_MAP after first call)
    -----------------------------------------------------------------
    [0 : H]          HOG descriptor
    [H : H+L]        LBP histogram
    [H+L : H+L+C]    Color histogram (3 channels × HIST_BINS bins)
    """
    # minicv expects values in [0, 255] range for HOG/LBP
    img255 = (img * 255.0).astype(np.float64)

    # Family 1: HOG
    hog_vec = mfeat.hog(
        img255,
        cell_size=HOG_CELL,
        n_bins=HOG_BINS,
        block_size=HOG_BLOCK,
    )

    # Family 2: LBP
    lbp_vec = mfeat.lbp(
        img255,
        radius=LBP_RADIUS,
        n_points=LBP_POINTS,
        normalize=True,
    )

    # Family 3: Color histogram (RGB, 3 channels)
    col_vec = mfeat.color_histogram(
        img255,
        bins=HIST_BINS,
        normalize=True,
    )

    vec = np.concatenate([hog_vec, lbp_vec, col_vec])

    # Build index map on first call
    if not FEATURE_INDEX_MAP:
        h = len(hog_vec)
        l = len(lbp_vec)
        c = len(col_vec)
        FEATURE_INDEX_MAP["HOG"]   = (0,     h,     h)
        FEATURE_INDEX_MAP["LBP"]   = (h,     h + l, l)
        FEATURE_INDEX_MAP["Color"] = (h + l, h + l + c, c)
        FEATURE_INDEX_MAP["total"] = h + l + c

    return vec


def extract_all(images: np.ndarray, verbose=True) -> np.ndarray:
    """Extract features for an entire dataset split.

    Parameters
    ----------
    images  : np.ndarray  (N, H, W, 3) float64
    verbose : bool

    Returns
    -------
    np.ndarray  (N, D) float64  — one row per image
    """
    features = []
    for i, img in enumerate(images):
        if verbose and i % 200 == 0:
            print(f"  extracting features {i}/{len(images)} ...", end="\r")
        features.append(extract_single(img))
    if verbose:
        print(f"  extracted {len(features)} feature vectors              ")
    return np.array(features, dtype=np.float64)


# ── MRMR Feature Selection ────────────────────────────────────────────────

def mrmr_select(X_train: np.ndarray, y_train: np.ndarray, k: int = MRMR_K):
    """Select the top-k features using MRMR.

    Library usage is permitted for MRMR only (spec section 4.2).

    Parameters
    ----------
    X_train : np.ndarray  (N, D)
    y_train : np.ndarray  (N,)
    k       : int         number of features to select

    Returns
    -------
    selected_indices : np.ndarray  (k,)  indices of selected features
    """
    try:
        import mrmr as _mrmr
        import pandas as pd

        df_X = pd.DataFrame(X_train)
        df_y = pd.Series(y_train)
        selected = _mrmr.mrmr_classif(X=df_X, y=df_y, K=k)
        return np.array(selected, dtype=np.int64)

    except ImportError:
        # Fallback: variance-based selection if mrmr not installed
        print("  [warn] mrmr not installed, using variance-based selection as fallback")
        variances = X_train.var(axis=0)
        return np.argsort(variances)[::-1][:k].astype(np.int64)


def apply_selection(X: np.ndarray, selected_indices: np.ndarray) -> np.ndarray:
    """Apply a pre-computed feature selection to a dataset.

    Parameters
    ----------
    X                : np.ndarray  (N, D)
    selected_indices : np.ndarray  (k,)

    Returns
    -------
    np.ndarray  (N, k)
    """
    return X[:, selected_indices]


# ── Augmentation panel helper ──────────────────────────────────────────────

def plot_augmentation_panel(original, augmented_list, save_path=None):
    """Show before/after augmentation panels.

    Parameters
    ----------
    original       : np.ndarray  (H, W, 3) float64
    augmented_list : list of np.ndarray  augmented versions
    save_path      : str or None
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(augmented_list) + 1
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    axes[0].imshow(np.clip(original, 0, 1))
    axes[0].set_title("Original")
    axes[0].axis("off")
    for i, aug in enumerate(augmented_list):
        axes[i + 1].imshow(np.clip(aug, 0, 1))
        axes[i + 1].set_title(f"Aug {i+1}")
        axes[i + 1].axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.close()
