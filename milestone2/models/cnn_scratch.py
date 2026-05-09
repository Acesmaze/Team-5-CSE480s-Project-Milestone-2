"""
models/cnn_scratch.py
=====================
Convolutional Neural Network implemented entirely from scratch using NumPy.

Architecture
------------
Input (3, 64, 64)
  └── Conv2D(3→16, k=3, pad=1)  → ReLU → MaxPool(2)   → (16, 32, 32)
  └── Conv2D(16→32, k=3, pad=1) → ReLU → MaxPool(2)   → (32, 16, 16)
  └── Conv2D(32→64, k=3, pad=1) → ReLU → MaxPool(2)   → (64,  8,  8)
  └── Flatten                                           → (4096,)
  └── FC(4096 → 256)            → ReLU
  └── FC(256  → n_classes)      → Softmax

Implemented from scratch
------------------------
* Conv2D  forward + backward  (multi-channel, vectorised with stride-tricks)
* ReLU    forward + backward
* MaxPool forward + backward
* Flatten
* Fully Connected  forward + backward
* Softmax + cross-entropy loss
* SGD + Adam optimiser
* Mini-batch training loop
* Early stopping, gradient clipping, L2 regularisation
* Checkpoint save / load
"""

import os
import json
import numpy as np
from numpy.lib.stride_tricks import as_strided


# ══════════════════════════════════════════════════════════════════════════════
# Layer implementations
# ══════════════════════════════════════════════════════════════════════════════

class Conv2D:
    """2-D Convolution layer (multi-channel input and output).

    Parameters
    ----------
    in_channels  : int
    out_channels : int
    kernel_size  : int   (square kernel assumed)
    padding      : int   zero-padding on each spatial edge
    stride       : int

    Notes
    -----
    Forward pass uses as_strided to build (N, C_in, kH, kW, oH, oW) windows
    and a single tensordot for all output channels — no Python loops over
    spatial positions.
    Backward pass computes dW via a similar windowed view and dX via
    full convolution of dout with flipped kernels.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        self.C_in = in_channels
        self.C_out = out_channels
        self.K = kernel_size
        self.pad = padding
        self.stride = stride

        # He initialisation
        fan_in = in_channels * kernel_size * kernel_size
        scale  = np.sqrt(2.0 / fan_in)
        rng    = np.random.default_rng(42)
        self.W = rng.normal(0, scale, (out_channels, in_channels, kernel_size, kernel_size))
        self.b = np.zeros(out_channels)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    def forward(self, X):
        """X: (N, C_in, H, W) → out: (N, C_out, oH, oW)"""
        N, C, H, W = X.shape
        K, pad, s  = self.K, self.pad, self.stride
        oH = (H + 2 * pad - K) // s + 1
        oW = (W + 2 * pad - K) // s + 1

        # zero-pad
        Xp = np.pad(X, ((0,0),(0,0),(pad,pad),(pad,pad)), mode="constant")

        # build column matrix using as_strided
        shape   = (N, C, oH, oW, K, K)
        st      = Xp.strides
        strides = (st[0], st[1], st[2]*s, st[3]*s, st[2], st[3])
        cols    = as_strided(Xp, shape=shape, strides=strides)  # (N,C,oH,oW,K,K)

        # (N, oH, oW, C*K*K)  ×  (C_out, C*K*K).T  →  (N, oH, oW, C_out)
        cols_r  = cols.transpose(0,2,3,1,4,5).reshape(N, oH, oW, -1)
        W_r     = self.W.reshape(self.C_out, -1)
        out     = cols_r @ W_r.T + self.b       # (N, oH, oW, C_out)
        out     = out.transpose(0, 3, 1, 2)     # (N, C_out, oH, oW)

        self._cache = (X, Xp, cols)
        return out

    def backward(self, dout):
        """dout: (N, C_out, oH, oW) → dX: (N, C_in, H, W)"""
        X, Xp, cols = self._cache
        N, C, H, W  = X.shape
        K, pad, s   = self.K, self.pad, self.stride
        oH, oW      = dout.shape[2], dout.shape[3]

        dout_r = dout.transpose(0,2,3,1).reshape(N, oH, oW, self.C_out)
        cols_r = cols.transpose(0,2,3,1,4,5).reshape(N, oH, oW, -1)

        # dW
        dW_r = np.tensordot(dout_r, cols_r, axes=([0,1,2],[0,1,2]))  # (C_out, C*K*K)
        self.dW = dW_r.reshape(self.W.shape)
        self.db = dout_r.sum(axis=(0,1,2))

        # dX via full convolution
        W_r  = self.W.reshape(self.C_out, -1)
        dcols_r = dout_r @ W_r                           # (N, oH, oW, C*K*K)
        dcols   = dcols_r.reshape(N, oH, oW, C, K, K).transpose(0,3,1,2,4,5)

        dXp = np.zeros_like(Xp)
        st  = Xp.strides
        for i in range(K):
            for j in range(K):
                dXp[:, :, i:i+oH*s:s, j:j+oW*s:s] += dcols[:,:,:,:,i,j]

        dX = dXp[:, :, pad:pad+H, pad:pad+W] if pad > 0 else dXp
        return dX

    def params(self):
        return [(self.W, self.b, self.dW, self.db)]


class ReLU:
    """Rectified Linear Unit."""

    def __init__(self):
        self._mask = None

    def forward(self, X):
        self._mask = X > 0
        return X * self._mask

    def backward(self, dout):
        return dout * self._mask


class MaxPool2D:
    """2×2 Max Pooling with stride 2."""

    def __init__(self, pool=2, stride=2):
        self.pool   = pool
        self.stride = stride
        self._cache = None

    def forward(self, X):
        """X: (N, C, H, W) → (N, C, oH, oW)"""
        N, C, H, W = X.shape
        p, s       = self.pool, self.stride
        oH = (H - p) // s + 1
        oW = (W - p) // s + 1

        shape   = (N, C, oH, oW, p, p)
        st      = X.strides
        strides = (st[0], st[1], st[2]*s, st[3]*s, st[2], st[3])
        windows = as_strided(X, shape=shape, strides=strides)  # (N,C,oH,oW,p,p)

        out  = windows.reshape(N, C, oH, oW, -1).max(axis=-1)
        # save mask for backward
        max_mask = (windows.reshape(N, C, oH, oW, p*p) ==
                    out[..., np.newaxis])
        self._cache = (X.shape, max_mask, windows.reshape(N,C,oH,oW,p*p))
        return out

    def backward(self, dout):
        in_shape, max_mask, _ = self._cache
        N, C, H, W = in_shape
        p, s       = self.pool, self.stride
        oH, oW     = dout.shape[2], dout.shape[3]

        dout_exp = dout[..., np.newaxis]                    # (N,C,oH,oW,1)
        dwindows = (max_mask * dout_exp).reshape(N,C,oH,oW,p,p)

        dX = np.zeros(in_shape)
        for i in range(p):
            for j in range(p):
                dX[:, :, i:i+oH*s:s, j:j+oW*s:s] += dwindows[:,:,:,:,i,j]
        return dX


class Flatten:
    """Flatten spatial dims: (N, C, H, W) → (N, C*H*W)."""

    def __init__(self):
        self._in_shape = None

    def forward(self, X):
        self._in_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self._in_shape)


class FullyConnected:
    """Fully connected (dense) layer.

    Parameters
    ----------
    in_dim  : int
    out_dim : int
    """

    def __init__(self, in_dim, out_dim):
        scale    = np.sqrt(2.0 / in_dim)
        rng      = np.random.default_rng(42)
        self.W   = rng.normal(0, scale, (in_dim, out_dim))
        self.b   = np.zeros(out_dim)
        self.dW  = np.zeros_like(self.W)
        self.db  = np.zeros_like(self.b)
        self._X  = None

    def forward(self, X):
        self._X = X
        return X @ self.W + self.b

    def backward(self, dout):
        self.dW = self._X.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def params(self):
        return [(self.W, self.b, self.dW, self.db)]


# ── Softmax + loss ─────────────────────────────────────────────────────────

def _softmax(logits):
    s = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)

def _ce_loss(probs, y, eps=1e-12):
    N = len(y)
    return -float(np.log(np.clip(probs[np.arange(N), y], eps, 1.0)).mean())


# ══════════════════════════════════════════════════════════════════════════════
# CNN Model
# ══════════════════════════════════════════════════════════════════════════════

class CNNScratch:
    """3-layer CNN from scratch.

    Architecture: Conv→ReLU→Pool  ×3 → Flatten → FC→ReLU → FC → Softmax

    Parameters
    ----------
    n_classes : int
    lr        : float
    epochs    : int
    batch_size: int
    l2        : float
    patience  : int
    grad_clip : float
    optimizer : str   'sgd' or 'adam'
    """

    def __init__(self, n_classes=6, lr=1e-3, epochs=30, batch_size=64,
                 l2=1e-4, patience=7, grad_clip=5.0, optimizer="adam"):
        self.n_classes  = n_classes
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.l2         = l2
        self.patience   = patience
        self.grad_clip  = grad_clip
        self.opt_name   = optimizer
        self.history    = []

        # Build layers
        self.conv1  = Conv2D(3,  16, kernel_size=3, padding=1)
        self.relu1  = ReLU()
        self.pool1  = MaxPool2D()

        self.conv2  = Conv2D(16, 32, kernel_size=3, padding=1)
        self.relu2  = ReLU()
        self.pool2  = MaxPool2D()

        self.conv3  = Conv2D(32, 64, kernel_size=3, padding=1)
        self.relu3  = ReLU()
        self.pool3  = MaxPool2D()

        self.flat   = Flatten()
        self.fc1    = FullyConnected(64 * 8 * 8, 256)
        self.relu4  = ReLU()
        self.fc2    = FullyConnected(256, n_classes)

        self._layers = [
            self.conv1, self.relu1, self.pool1,
            self.conv2, self.relu2, self.pool2,
            self.conv3, self.relu3, self.pool3,
            self.flat,
            self.fc1,  self.relu4,
            self.fc2,
        ]

        # Adam moment buffers: one per trainable parameter tensor
        self._opt_state = {}

    def _get_param_layers(self):
        return [l for l in self._layers if hasattr(l, "params")]

    # ── forward ──────────────────────────────────────────────────────────

    def forward(self, X):
        """X: (N, 3, H, W) → logits (N, C)"""
        out = X
        for layer in self._layers:
            out = layer.forward(out)
        return out

    def predict_proba(self, X):
        return _softmax(self.forward(X))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X, y):
        preds = []
        bs    = self.batch_size
        for i in range(0, len(X), bs):
            preds.append(self.predict(X[i:i+bs]))
        preds = np.concatenate(preds)
        return float((preds == y).mean())

    # ── backward ──────────────────────────────────────────────────────────

    def backward(self, probs, y):
        N  = len(y)
        dL = probs.copy()
        dL[np.arange(N), y] -= 1.0
        dL /= N

        grad = dL
        for layer in reversed(self._layers):
            grad = layer.backward(grad)

    # ── Adam update ───────────────────────────────────────────────────────

    def _adam_update(self, param_id, W, b, dW, db,
                     beta1=0.9, beta2=0.999, eps=1e-8):
        if param_id not in self._opt_state:
            self._opt_state[param_id] = {
                "mW": np.zeros_like(W), "vW": np.zeros_like(W),
                "mb": np.zeros_like(b), "vb": np.zeros_like(b),
                "t": 0
            }
        st = self._opt_state[param_id]
        st["t"] += 1
        t = st["t"]

        st["mW"] = beta1 * st["mW"] + (1-beta1) * dW
        st["vW"] = beta2 * st["vW"] + (1-beta2) * dW**2
        st["mb"] = beta1 * st["mb"] + (1-beta1) * db
        st["vb"] = beta2 * st["vb"] + (1-beta2) * db**2

        mW_h = st["mW"] / (1 - beta1**t)
        vW_h = st["vW"] / (1 - beta2**t)
        mb_h = st["mb"] / (1 - beta1**t)
        vb_h = st["vb"] / (1 - beta2**t)

        W -= self.lr * mW_h / (np.sqrt(vW_h) + eps)
        b -= self.lr * mb_h / (np.sqrt(vb_h) + eps)

    # ── training loop ─────────────────────────────────────────────────────

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            log_path=None, ckpt_dir=None, run_name="cnn_scratch"):
        """Train the CNN.

        Parameters
        ----------
        X_train : np.ndarray  (N, 3, H, W)   float64 [0,1]
        y_train : np.ndarray  (N,)            int64
        X_val   : np.ndarray  optional
        y_val   : np.ndarray  optional
        log_path : str   path for logs.csv
        ckpt_dir : str   directory for checkpoints
        run_name : str
        """
        N           = len(X_train)
        best_loss   = np.inf
        patience_c  = 0
        current_lr  = self.lr

        for epoch in range(1, self.epochs + 1):

            # cosine LR schedule
            current_lr = self.lr * 0.5 * (1 + np.cos(np.pi * epoch / self.epochs))
            self.lr    = current_lr

            # shuffle
            idx  = np.random.permutation(N)
            Xs   = X_train[idx]
            ys   = y_train[idx]

            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, N, self.batch_size):
                Xb = Xs[start:start + self.batch_size]
                yb = ys[start:start + self.batch_size]

                logits = self.forward(Xb)
                probs  = _softmax(logits)
                loss_b = _ce_loss(probs, yb)
                epoch_loss += loss_b
                n_batches  += 1

                self.backward(probs, yb)

                # update parameters with gradient clipping + L2
                for pid, layer in enumerate(self._get_param_layers()):
                    for (W, b, dW, db) in layer.params():
                        dW += self.l2 * W   # L2
                        gnorm = np.sqrt((dW**2).sum() + (db**2).sum())
                        if gnorm > self.grad_clip:
                            scale = self.grad_clip / (gnorm + 1e-8)
                            dW *= scale; db *= scale

                        if self.opt_name == "adam":
                            self._adam_update(f"{pid}", W, b, dW, db)
                        else:
                            W -= self.lr * dW
                            b -= self.lr * db

            train_loss = epoch_loss / n_batches
            train_acc  = self.score(X_train, y_train)

            val_loss = val_acc = None
            if X_val is not None:
                vp       = []
                for i in range(0, len(X_val), self.batch_size):
                    vp.append(_softmax(self.forward(X_val[i:i+self.batch_size])))
                vp       = np.concatenate(vp)
                val_loss = _ce_loss(vp, y_val)
                val_acc  = float((vp.argmax(axis=1) == y_val).mean())

            self.history.append({
                "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc, "lr": current_lr
            })

            print(f"  Epoch {epoch:3d}/{self.epochs}  "
                  f"loss={train_loss:.4f}  acc={train_acc:.4f}"
                  + (f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}" if val_loss else ""))

            check = val_loss if val_loss is not None else train_loss
            if check < best_loss - 1e-6:
                best_loss   = check
                patience_c  = 0
                if ckpt_dir:
                    self._save_checkpoint(ckpt_dir, run_name, epoch, current_lr)
            else:
                patience_c += 1
                if patience_c >= self.patience:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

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
        state = {
            "epoch": epoch, "lr": lr,
            "conv1_W": self.conv1.W.tolist(), "conv1_b": self.conv1.b.tolist(),
            "conv2_W": self.conv2.W.tolist(), "conv2_b": self.conv2.b.tolist(),
            "conv3_W": self.conv3.W.tolist(), "conv3_b": self.conv3.b.tolist(),
            "fc1_W":   self.fc1.W.tolist(),   "fc1_b":   self.fc1.b.tolist(),
            "fc2_W":   self.fc2.W.tolist(),   "fc2_b":   self.fc2.b.tolist(),
            "history": self.history
        }
        with open(os.path.join(ckpt_dir, f"{run_name}_best.json"), "w") as f:
            json.dump(state, f)

    def load_checkpoint(self, path):
        with open(path) as f:
            s = json.load(f)
        self.conv1.W = np.array(s["conv1_W"]); self.conv1.b = np.array(s["conv1_b"])
        self.conv2.W = np.array(s["conv2_W"]); self.conv2.b = np.array(s["conv2_b"])
        self.conv3.W = np.array(s["conv3_W"]); self.conv3.b = np.array(s["conv3_b"])
        self.fc1.W   = np.array(s["fc1_W"]);   self.fc1.b   = np.array(s["fc1_b"])
        self.fc2.W   = np.array(s["fc2_W"]);   self.fc2.b   = np.array(s["fc2_b"])
        self.history = s.get("history", [])
        return self
