"""
models/softmax.py
=================
Multiclass Softmax Regression trained with mini-batch gradient descent.

Features
--------
* Numerically stable softmax  (subtract row-max before exp)
* Cross-entropy loss with epsilon clipping
* L2 regularisation (weight decay)
* SGD + Adam optimisers
* Step-decay learning-rate schedule
* Early stopping (patience on val loss)
* Gradient clipping
* Mini-batch shuffling each epoch
* Checkpoint save / load (weights + optimiser state + config)
"""

import os
import json
import numpy as np


# ── Numerically stable softmax ─────────────────────────────────────────────

def _softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable softmax.

    Parameters
    ----------
    logits : np.ndarray  (N, C)

    Returns
    -------
    np.ndarray  (N, C)  probabilities summing to 1 per row
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp     = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _cross_entropy(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Mean cross-entropy loss with epsilon clipping.

    Parameters
    ----------
    probs : np.ndarray  (N, C)
    y     : np.ndarray  (N,)   integer labels
    eps   : float       clipping to avoid log(0)

    Returns
    -------
    float  scalar loss
    """
    N      = len(y)
    clipped = np.clip(probs[np.arange(N), y], eps, 1.0)
    return -float(np.log(clipped).mean())


# ── Optimisers ─────────────────────────────────────────────────────────────

class _SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, W, b, dW, db):
        W -= self.lr * dW
        b -= self.lr * db
        return W, b

    def state_dict(self):
        return {"type": "sgd", "lr": self.lr}

    def load_state_dict(self, d):
        self.lr = d["lr"]


class _Adam:
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2; self.eps = eps
        self.mW = self.vW = self.mb = self.vb = None
        self.t  = 0

    def step(self, W, b, dW, db):
        if self.mW is None:
            self.mW = np.zeros_like(W); self.vW = np.zeros_like(W)
            self.mb = np.zeros_like(b); self.vb = np.zeros_like(b)
        self.t += 1
        self.mW = self.b1 * self.mW + (1 - self.b1) * dW
        self.vW = self.b2 * self.vW + (1 - self.b2) * dW ** 2
        self.mb = self.b1 * self.mb + (1 - self.b1) * db
        self.vb = self.b2 * self.vb + (1 - self.b2) * db ** 2
        mW_hat = self.mW / (1 - self.b1 ** self.t)
        vW_hat = self.vW / (1 - self.b2 ** self.t)
        mb_hat = self.mb / (1 - self.b1 ** self.t)
        vb_hat = self.vb / (1 - self.b2 ** self.t)
        W -= self.lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
        b -= self.lr * mb_hat / (np.sqrt(vb_hat) + self.eps)
        return W, b

    def state_dict(self):
        return {"type": "adam", "lr": self.lr, "t": self.t,
                "mW": self.mW.tolist() if self.mW is not None else None,
                "vW": self.vW.tolist() if self.vW is not None else None,
                "mb": self.mb.tolist() if self.mb is not None else None,
                "vb": self.vb.tolist() if self.vb is not None else None}

    def load_state_dict(self, d):
        self.lr = d["lr"]; self.t = d["t"]
        self.mW = np.array(d["mW"]) if d["mW"] else None
        self.vW = np.array(d["vW"]) if d["vW"] else None
        self.mb = np.array(d["mb"]) if d["mb"] else None
        self.vb = np.array(d["vb"]) if d["vb"] else None


# ── Softmax Regression ─────────────────────────────────────────────────────

class SoftmaxRegression:
    """Multiclass Softmax Regression from scratch.

    Parameters
    ----------
    n_features : int
    n_classes  : int
    lr         : float   initial learning rate
    epochs     : int
    batch_size : int
    l2         : float   L2 regularisation coefficient
    patience   : int     early stopping patience
    grad_clip  : float   gradient clipping max norm
    optimizer  : str     'sgd' or 'adam'
    lr_decay   : float   multiplicative LR decay every lr_step epochs
    lr_step    : int     epochs between LR decay steps
    """

    def __init__(self, n_features, n_classes,
                 lr=1e-2, epochs=50, batch_size=64,
                 l2=1e-4, patience=7, grad_clip=5.0,
                 optimizer="adam", lr_decay=0.5, lr_step=10):

        self.n_features = n_features
        self.n_classes  = n_classes
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.l2         = l2
        self.patience   = patience
        self.grad_clip  = grad_clip
        self.lr_decay   = lr_decay
        self.lr_step    = lr_step
        self.optimizer  = optimizer

        # weights
        rng    = np.random.default_rng(42)
        self.W = rng.normal(0, 0.01, (n_features, n_classes))
        self.b = np.zeros(n_classes)

        self._opt = _Adam(lr) if optimizer == "adam" else _SGD(lr)
        self.history = []

    # ── forward ──────────────────────────────────────────────────────────

    def _forward(self, X):
        logits = X @ self.W + self.b
        return _softmax(logits)

    def predict_proba(self, X):
        return self._forward(np.array(X, dtype=np.float64))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)

    def score(self, X, y):
        return float((self.predict(X) == np.array(y)).mean())

    # ── training ──────────────────────────────────────────────────────────

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            log_path=None, ckpt_dir=None, run_name="softmax"):
        """Train with mini-batch GD, early stopping, LR schedule.

        Parameters
        ----------
        X_train, y_train : training data
        X_val, y_val     : validation data (optional but recommended)
        log_path         : str  path to save logs.csv
        ckpt_dir         : str  directory to save best checkpoint
        run_name         : str  prefix for checkpoint filename

        Returns
        -------
        self
        """
        X_train = np.array(X_train, dtype=np.float64)
        y_train = np.array(y_train, dtype=np.int64)
        N       = len(X_train)

        best_val_loss  = np.inf
        patience_count = 0
        best_W = self.W.copy()
        best_b = self.b.copy()

        log_rows = []
        current_lr = self.lr

        for epoch in range(1, self.epochs + 1):

            # LR schedule: step decay
            if epoch > 1 and (epoch - 1) % self.lr_step == 0:
                current_lr *= self.lr_decay
                if hasattr(self._opt, "lr"):
                    self._opt.lr = current_lr

            # mini-batch shuffle
            idx = np.random.permutation(N)
            X_shuf = X_train[idx]
            y_shuf = y_train[idx]

            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, N, self.batch_size):
                Xb = X_shuf[start:start + self.batch_size]
                yb = y_shuf[start:start + self.batch_size]
                Nb = len(Xb)

                probs  = self._forward(Xb)
                loss_b = _cross_entropy(probs, yb)
                epoch_loss += loss_b
                n_batches  += 1

                # gradient of cross-entropy w.r.t. logits
                dL = probs.copy()
                dL[np.arange(Nb), yb] -= 1.0
                dL /= Nb

                dW = Xb.T @ dL + self.l2 * self.W   # L2 regularisation
                db = dL.sum(axis=0)

                # gradient clipping
                gnorm = np.sqrt((dW ** 2).sum() + (db ** 2).sum())
                if gnorm > self.grad_clip:
                    scale = self.grad_clip / (gnorm + 1e-8)
                    dW *= scale
                    db *= scale

                self.W, self.b = self._opt.step(self.W, self.b, dW, db)

            train_loss = epoch_loss / n_batches
            train_acc  = self.score(X_train, y_train)

            val_loss = val_acc = None
            if X_val is not None:
                probs_v  = self._forward(np.array(X_val, dtype=np.float64))
                val_loss = _cross_entropy(probs_v, np.array(y_val, dtype=np.int64))
                val_acc  = self.score(X_val, y_val)

            self.history.append({
                "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc, "lr": current_lr
            })

            print(f"  Epoch {epoch:3d}/{self.epochs}  "
                  f"loss={train_loss:.4f}  acc={train_acc:.4f}"
                  + (f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}" if val_loss else ""))

            # early stopping
            check = val_loss if val_loss is not None else train_loss
            if check < best_val_loss - 1e-6:
                best_val_loss  = check
                patience_count = 0
                best_W = self.W.copy()
                best_b = self.b.copy()
                if ckpt_dir:
                    self._save_checkpoint(ckpt_dir, run_name, epoch, current_lr)
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

        # restore best weights
        self.W = best_W
        self.b = best_b

        # save logs
        if log_path:
            self._save_log(log_path)

        return self

    def _save_log(self, path):
        import csv
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keys = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in self.history:
                w.writerow({k: row.get(k, "") for k in keys})

    def _save_checkpoint(self, ckpt_dir, run_name, epoch, lr):
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt = {
            "epoch": epoch, "lr": lr,
            "W": self.W.tolist(), "b": self.b.tolist(),
            "optimizer": self._opt.state_dict(),
            "config": {
                "n_features": self.n_features, "n_classes": self.n_classes,
                "l2": self.l2, "batch_size": self.batch_size
            },
            "history": self.history
        }
        path = os.path.join(ckpt_dir, f"{run_name}_best.json")
        with open(path, "w") as f:
            json.dump(ckpt, f)

    def load_checkpoint(self, path):
        """Resume training from a saved checkpoint."""
        with open(path) as f:
            ckpt = json.load(f)
        self.W       = np.array(ckpt["W"])
        self.b       = np.array(ckpt["b"])
        self.history = ckpt.get("history", [])
        self._opt.load_state_dict(ckpt["optimizer"])
        return self
