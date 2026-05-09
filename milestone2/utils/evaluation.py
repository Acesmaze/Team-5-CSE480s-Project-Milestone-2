"""
utils/evaluation.py
===================
Model evaluation metrics implemented from scratch using NumPy only.

Functions
---------
accuracy            : Overall accuracy
confusion_matrix    : C×C confusion matrix
precision_recall_f1 : Per-class precision, recall, F1
macro_f1            : Macro-averaged F1
weighted_f1         : Weighted-averaged F1
classification_report : Full text report
plot_confusion_matrix : Heatmap visualisation
plot_training_curves  : Loss and accuracy curves
"""

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Overall classification accuracy.

    Parameters
    ----------
    y_true : np.ndarray  (N,) ground-truth labels
    y_pred : np.ndarray  (N,) predicted labels

    Returns
    -------
    float  accuracy in [0, 1]
    """
    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int) -> np.ndarray:
    """Compute C×C confusion matrix from scratch.

    Parameters
    ----------
    y_true    : np.ndarray  (N,)
    y_pred    : np.ndarray  (N,)
    n_classes : int

    Returns
    -------
    np.ndarray  (C, C)  int64
    CM[i, j] = number of samples with true label i predicted as j
    """
    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)
    CM     = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        CM[t, p] += 1
    return CM


def precision_recall_f1(CM: np.ndarray):
    """Per-class precision, recall, and F1 from a confusion matrix.

    Parameters
    ----------
    CM : np.ndarray  (C, C)

    Returns
    -------
    precision : np.ndarray  (C,)
    recall    : np.ndarray  (C,)
    f1        : np.ndarray  (C,)
    support   : np.ndarray  (C,)  number of true instances per class
    """
    C         = CM.shape[0]
    precision = np.zeros(C)
    recall    = np.zeros(C)
    f1        = np.zeros(C)
    support   = CM.sum(axis=1)

    for c in range(C):
        tp = CM[c, c]
        fp = CM[:, c].sum() - tp
        fn = CM[c, :].sum() - tp

        precision[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall[c]    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom        = precision[c] + recall[c]
        f1[c]        = 2 * precision[c] * recall[c] / denom if denom > 0 else 0.0

    return precision, recall, f1, support


def macro_f1(f1_per_class: np.ndarray) -> float:
    """Macro-averaged F1 (unweighted mean over classes).

    Parameters
    ----------
    f1_per_class : np.ndarray  (C,)

    Returns
    -------
    float
    """
    return float(f1_per_class.mean())


def weighted_f1(f1_per_class: np.ndarray, support: np.ndarray) -> float:
    """Weighted-averaged F1 (weighted by class support).

    Parameters
    ----------
    f1_per_class : np.ndarray  (C,)
    support      : np.ndarray  (C,)  number of true instances per class

    Returns
    -------
    float
    """
    total = support.sum()
    if total == 0:
        return 0.0
    return float((f1_per_class * support).sum() / total)


def classification_report(y_true, y_pred, class_names, n_classes):
    """Full text classification report.

    Parameters
    ----------
    y_true       : array-like
    y_pred       : array-like
    class_names  : list of str
    n_classes    : int

    Returns
    -------
    str   formatted report
    dict  raw metrics
    """
    CM          = confusion_matrix(np.array(y_true), np.array(y_pred), n_classes)
    prec, rec, f1, sup = precision_recall_f1(CM)
    acc         = accuracy(np.array(y_true), np.array(y_pred))
    mf1         = macro_f1(f1)
    wf1         = weighted_f1(f1, sup)

    lines = []
    lines.append(f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    lines.append("-" * 60)
    for i, name in enumerate(class_names):
        lines.append(f"{name:<15} {prec[i]:>10.4f} {rec[i]:>10.4f} {f1[i]:>10.4f} {sup[i]:>10}")
    lines.append("-" * 60)
    lines.append(f"{'Accuracy':<15} {'':>10} {'':>10} {acc:>10.4f} {int(sup.sum()):>10}")
    lines.append(f"{'Macro F1':<15} {'':>10} {'':>10} {mf1:>10.4f}")
    lines.append(f"{'Weighted F1':<15} {'':>10} {'':>10} {wf1:>10.4f}")

    report = "\n".join(lines)

    metrics = {
        "accuracy": acc, "macro_f1": mf1, "weighted_f1": wf1,
        "per_class": {
            name: {"precision": float(prec[i]), "recall": float(rec[i]),
                   "f1": float(f1[i]), "support": int(sup[i])}
            for i, name in enumerate(class_names)
        }
    }

    return report, metrics


# ── Plots ──────────────────────────────────────────────────────────────────

def plot_confusion_matrix(CM, class_names, title="Confusion Matrix",
                          save_path=None):
    """Heatmap of the confusion matrix.

    Parameters
    ----------
    CM          : np.ndarray  (C, C)
    class_names : list of str
    title       : str
    save_path   : str or None
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(CM, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontweight="bold")

    thresh = CM.max() / 2.0
    for i in range(CM.shape[0]):
        for j in range(CM.shape[1]):
            ax.text(j, i, str(CM[i, j]),
                    ha="center", va="center",
                    color="white" if CM[i, j] > thresh else "black",
                    fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.close()


def plot_training_curves(history, title="Training Curves", save_path=None):
    """Plot loss and accuracy curves from training history.

    Parameters
    ----------
    history   : list of dict  with keys epoch, train_loss, val_loss,
                              train_acc, val_acc
    title     : str
    save_path : str or None
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs     = [h["epoch"]      for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h.get("val_loss") for h in history]
    train_acc  = [h["train_acc"]  for h in history]
    val_acc    = [h.get("val_acc")  for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_loss, label="Train Loss", color="#2E75B6")
    if any(v is not None for v in val_loss):
        ax1.plot(epochs, val_loss, label="Val Loss", color="#E74C3C")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_acc, label="Train Acc", color="#2E75B6")
    if any(v is not None for v in val_acc):
        ax2.plot(epochs, val_acc, label="Val Acc", color="#E74C3C")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
    plt.close()
