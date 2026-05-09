"""
train.py
========
Master training script for Milestone 2.

Runs the complete pipeline in order:
  1.  Load & split dataset
  2.  Plot class distribution
  3.  Load & preprocess images
  4.  Augmentation panel (before / after)
  5.  Extract features (HOG + LBP + Color histogram)
  6.  MRMR feature selection
  7.  Train KNN  (k-sweep on validation)
  8.  Train Softmax Regression
  9.  Train CNN from scratch
  10. Train EfficientNetB0 (paper model)
  11. Evaluate all models on test set
  12. Save comparison table + all plots

Usage
-----
    cd C:\\Users\\hagga\\Documents\\CSE480s\\milestone2
    python train.py
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Make sure minicv is importable ────────────────────────────────────────
MINICV_PATH = r"C:\Users\hagga\Documents\CSE480s\minicv_milestone1"
if MINICV_PATH not in sys.path:
    sys.path.insert(0, MINICV_PATH)

from config import (
    TRAIN_DIR, TEST_DIR, CLASSES, NUM_CLASSES, IMG_SIZE,
    VAL_SPLIT, RANDOM_SEED, MRMR_K,
    KNN_K_VALUES,
    SOFTMAX_EPOCHS, SOFTMAX_LR, SOFTMAX_BATCH, SOFTMAX_L2,
    SOFTMAX_PATIENCE, SOFTMAX_GRAD_CLIP,
    CNN_EPOCHS, CNN_LR, CNN_BATCH, CNN_L2, CNN_PATIENCE, CNN_GRAD_CLIP,
    RESULTS_DIR, LOG_DIR, CKPT_DIR
)

from data.dataset      import (scan_dataset, train_val_split,
                                load_split, plot_class_distribution,
                                augment)
from features.extractor import (extract_all, mrmr_select, apply_selection,
                                 plot_augmentation_panel, FEATURE_INDEX_MAP)
from models.knn         import KNN
from models.softmax     import SoftmaxRegression
from models.cnn_scratch import CNNScratch
from models.efficientnet_model import EfficientNetModel
from utils.evaluation   import (accuracy, confusion_matrix,
                                 classification_report,
                                 plot_confusion_matrix,
                                 plot_training_curves)


def main():
    print("=" * 60)
    print("  Milestone 2 — Full Pipeline")
    print("=" * 60)

    # ── 1. Scan dataset ───────────────────────────────────────────────────
    print("\n[1] Scanning dataset...")
    train_paths, train_labels = scan_dataset(TRAIN_DIR)
    test_paths,  test_labels  = scan_dataset(TEST_DIR)
    print(f"  Train: {len(train_paths)} images")
    print(f"  Test : {len(test_paths)} images")

    train_paths, train_labels, val_paths, val_labels = train_val_split(
        train_paths, train_labels
    )
    print(f"  After split — Train: {len(train_paths)}  Val: {len(val_paths)}")

    # ── 2. Class distribution ─────────────────────────────────────────────
    print("\n[2] Plotting class distribution...")
    plot_class_distribution(
        train_labels,
        title="Training Set Class Distribution",
        save_path=os.path.join(RESULTS_DIR, "class_distribution.png")
    )
    print("  saved class_distribution.png")

    # ── 3. Load & preprocess ──────────────────────────────────────────────
    print("\n[3] Loading and preprocessing images...")
    print("  Training set:")
    X_train, y_train = load_split(train_paths, train_labels, augment_data=False)
    print("  Validation set:")
    X_val,   y_val   = load_split(val_paths,   val_labels,   augment_data=False)
    print("  Test set:")
    X_test,  y_test  = load_split(test_paths,  test_labels,  augment_data=False)

    print(f"  X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")

    # ── 4. Augmentation panel ─────────────────────────────────────────────
    print("\n[4] Generating augmentation panel...")
    rng      = np.random.default_rng(RANDOM_SEED)
    sample   = X_train[0]
    aug_list = [augment(sample, rng) for _ in range(5)]
    plot_augmentation_panel(
        sample, aug_list,
        save_path=os.path.join(RESULTS_DIR, "augmentation_panel.png")
    )
    print("  saved augmentation_panel.png")

    # ── 5. Feature extraction ─────────────────────────────────────────────
    print("\n[5] Extracting features...")
    print("  Training features:")
    F_train = extract_all(X_train)
    print("  Validation features:")
    F_val   = extract_all(X_val)
    print("  Test features:")
    F_test  = extract_all(X_test)
    print(f"  Feature vector dim: {F_train.shape[1]}")
    print(f"  Feature layout: {FEATURE_INDEX_MAP}")

    # ── 6. MRMR feature selection ─────────────────────────────────────────
    print(f"\n[6] MRMR feature selection (K={MRMR_K})...")
    selected = mrmr_select(F_train, y_train, k=MRMR_K)
    F_train_sel = apply_selection(F_train, selected)
    F_val_sel   = apply_selection(F_val,   selected)
    F_test_sel  = apply_selection(F_test,  selected)
    print(f"  Selected {len(selected)} features from {F_train.shape[1]}")
    np.save(os.path.join(RESULTS_DIR, "selected_feature_indices.npy"), selected)

    # ── 7. KNN ────────────────────────────────────────────────────────────
    print("\n[7] Training KNN (k-sweep)...")
    knn_results = {}
    for k in KNN_K_VALUES:
        knn = KNN(k=k)
        knn.fit(F_train_sel, y_train)
        val_acc = knn.score(F_val_sel, y_val)
        knn_results[k] = val_acc
        print(f"  k={k:3d}  val_acc={val_acc:.4f}")

    best_k   = max(knn_results, key=knn_results.get)
    best_knn = KNN(k=best_k)
    best_knn.fit(F_train_sel, y_train)
    print(f"  Best k={best_k}  val_acc={knn_results[best_k]:.4f}")

    # KNN k-sweep plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(knn_results.keys()), list(knn_results.values()),
            marker="o", color="#2E75B6")
    ax.axvline(best_k, color="#E74C3C", linestyle="--", label=f"Best k={best_k}")
    ax.set_xlabel("k"); ax.set_ylabel("Validation Accuracy")
    ax.set_title("KNN k-Sweep"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "knn_k_sweep.png"), dpi=100)
    plt.close()

    # ── 8. Softmax Regression ─────────────────────────────────────────────
    print("\n[8] Training Softmax Regression...")
    softmax = SoftmaxRegression(
        n_features=F_train_sel.shape[1],
        n_classes=NUM_CLASSES,
        lr=SOFTMAX_LR,
        epochs=SOFTMAX_EPOCHS,
        batch_size=SOFTMAX_BATCH,
        l2=SOFTMAX_L2,
        patience=SOFTMAX_PATIENCE,
        grad_clip=SOFTMAX_GRAD_CLIP,
        optimizer="adam"
    )
    softmax.fit(
        F_train_sel, y_train,
        X_val=F_val_sel, y_val=y_val,
        log_path=os.path.join(LOG_DIR, "softmax_logs.csv"),
        ckpt_dir=CKPT_DIR,
        run_name="softmax"
    )
    plot_training_curves(
        softmax.history,
        title="Softmax Regression Training",
        save_path=os.path.join(RESULTS_DIR, "softmax_training.png")
    )

    # ── 9. CNN from scratch ───────────────────────────────────────────────
    print("\n[9] Training CNN from scratch...")
    # CNN needs images in (N, C, H, W) format
    H, W = IMG_SIZE
    Xc_train = X_train.transpose(0, 3, 1, 2).astype(np.float32)
    Xc_val   = X_val.transpose(0, 3, 1, 2).astype(np.float32)
    Xc_test  = X_test.transpose(0, 3, 1, 2).astype(np.float32)

    cnn = CNNScratch(
        n_classes=NUM_CLASSES,
        lr=CNN_LR,
        epochs=CNN_EPOCHS,
        batch_size=CNN_BATCH,
        l2=CNN_L2,
        patience=CNN_PATIENCE,
        grad_clip=CNN_GRAD_CLIP,
        optimizer="adam"
    )
    cnn.fit(
        Xc_train, y_train,
        X_val=Xc_val, y_val=y_val,
        log_path=os.path.join(LOG_DIR, "cnn_scratch_logs.csv"),
        ckpt_dir=CKPT_DIR,
        run_name="cnn_scratch"
    )
    plot_training_curves(
        cnn.history,
        title="CNN (Scratch) Training",
        save_path=os.path.join(RESULTS_DIR, "cnn_scratch_training.png")
    )

    # ── 10. EfficientNetB0 ────────────────────────────────────────────────
    print("\n[10] Training EfficientNetB0...")
    effnet = EfficientNetModel(n_classes=NUM_CLASSES, optimizer="adam")
    effnet.fit(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        log_path=os.path.join(LOG_DIR, "efficientnet_logs.csv"),
        ckpt_dir=CKPT_DIR,
        run_name="efficientnet"
    )
    plot_training_curves(
        effnet.history,
        title="EfficientNetB0 Training",
        save_path=os.path.join(RESULTS_DIR, "efficientnet_training.png")
    )

    # ── 11. Evaluate all models ───────────────────────────────────────────
    print("\n[11] Evaluating all models on test set...")
    results = {}

    models_to_eval = [
        ("KNN",           best_knn,  F_test_sel,  y_test),
        ("Softmax",       softmax,   F_test_sel,  y_test),
        ("CNN (Scratch)", cnn,       Xc_test,     y_test),
        ("EfficientNet",  effnet,    X_test,      y_test),
    ]

    all_reports = []
    for name, model, X_eval, y_eval in models_to_eval:
        print(f"\n  -- {name} --")
        preds  = model.predict(X_eval)
        report, metrics = classification_report(
            y_eval, preds, CLASSES, NUM_CLASSES
        )
        print(report)
        results[name] = metrics

        CM = confusion_matrix(np.array(y_eval), preds, NUM_CLASSES)
        plot_confusion_matrix(
            CM, CLASSES,
            title=f"{name} — Confusion Matrix",
            save_path=os.path.join(RESULTS_DIR,
                                   f"cm_{name.lower().replace(' ', '_')}.png")
        )
        all_reports.append((name, report, metrics))

    # ── 12. Comparison table ──────────────────────────────────────────────
    print("\n[12] Model Comparison")
    print(f"\n{'Model':<20} {'Accuracy':>10} {'Macro F1':>10} {'Weighted F1':>12}")
    print("-" * 56)
    for name, _, metrics in all_reports:
        print(f"{name:<20} {metrics['accuracy']:>10.4f} "
              f"{metrics['macro_f1']:>10.4f} {metrics['weighted_f1']:>12.4f}")

    # Save comparison as JSON
    with open(os.path.join(RESULTS_DIR, "model_comparison.json"), "w") as f:
        json.dump({name: metrics for name, _, metrics in all_reports},
                  f, indent=2)

    # Comparison bar chart
    model_names = [n for n, _, _ in all_reports]
    accs  = [results[n]["accuracy"]    for n in model_names]
    mf1s  = [results[n]["macro_f1"]    for n in model_names]
    wf1s  = [results[n]["weighted_f1"] for n in model_names]

    x = np.arange(len(model_names))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.25, accs,  0.25, label="Accuracy",    color="#2E75B6")
    ax.bar(x,        mf1s,  0.25, label="Macro F1",    color="#E74C3C")
    ax.bar(x + 0.25, wf1s,  0.25, label="Weighted F1", color="#27AE60")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison on Test Set", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=100)
    plt.close()
    print(f"\n  All results saved to {RESULTS_DIR}")
    print("\nDone!")


if __name__ == "__main__":
    main()
