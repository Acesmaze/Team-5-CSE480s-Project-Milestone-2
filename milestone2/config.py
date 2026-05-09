"""
config.py
=========
Central configuration for the entire Milestone 2 pipeline.
Edit the paths here to match your machine before running anything.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")

# Point these to your extracted Kaggle dataset
TRAIN_DIR     = r"C:\Users\hagga\Documents\CSE480s\nn_milestone2\archive\seg_train\seg_train"
TEST_DIR      = r"C:\Users\hagga\Documents\CSE480s\nn_milestone2\archive\seg_test\seg_test"

RESULTS_DIR   = os.path.join(BASE_DIR, "results")
LOG_DIR       = os.path.join(BASE_DIR, "logs")
CKPT_DIR      = os.path.join(BASE_DIR, "checkpoints")

# ── Dataset ────────────────────────────────────────────────────────────────
CLASSES       = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
NUM_CLASSES   = len(CLASSES)
IMG_SIZE      = (64, 64)          # resize all images to this
VAL_SPLIT     = 0.15              # fraction of train set used for validation
RANDOM_SEED   = 42

# ── Features ───────────────────────────────────────────────────────────────
HOG_CELL      = 8
HOG_BINS      = 9
HOG_BLOCK     = 2
LBP_RADIUS    = 1
LBP_POINTS    = 8
HIST_BINS     = 32
MRMR_K        = 200               # number of features to keep after MRMR

# ── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
EPOCHS        = 30
LR            = 1e-2              # initial learning rate

# KNN
KNN_K_VALUES  = [1, 3, 5, 7, 9, 11, 15]

# Softmax
SOFTMAX_EPOCHS   = 50
SOFTMAX_LR       = 1e-2
SOFTMAX_BATCH    = 64
SOFTMAX_L2       = 1e-4
SOFTMAX_PATIENCE = 7
SOFTMAX_GRAD_CLIP= 5.0

# CNN from scratch
CNN_EPOCHS    = 30
CNN_LR        = 1e-3
CNN_BATCH     = 64
CNN_L2        = 1e-4
CNN_PATIENCE  = 7
CNN_GRAD_CLIP = 5.0

# EfficientNet (paper model)
EFF_EPOCHS    = 20
EFF_LR        = 1e-3
EFF_BATCH     = 32
EFF_PATIENCE  = 5

# ── Directories (auto-created) ─────────────────────────────────────────────
for _d in [DATA_DIR, RESULTS_DIR, LOG_DIR, CKPT_DIR]:
    os.makedirs(_d, exist_ok=True)
