"""
models/efficientnet_model.py
============================
EfficientNetB0 paper architecture implemented using PyTorch/torchvision.

Reference
---------
Tan & Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural
Networks", ICML 2019.  https://arxiv.org/abs/1905.11946

Spec compliance
---------------
* Framework (PyTorch) is allowed for the paper model only.
* Dataset decoding and image augmentation are done in minicv (dataset.py).
* Images are passed as pre-processed NumPy arrays converted to tensors here.

Training features
-----------------
* Pre-trained ImageNet weights (fine-tune final classifier layer).
* SGD + Adam optimisers.
* StepLR schedule.
* Early stopping.
* Checkpoint save / load (state_dict).
* logs.csv compatible with other models.
"""

import os
import csv
import json
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from config import NUM_CLASSES, EFF_EPOCHS, EFF_LR, EFF_BATCH, EFF_PATIENCE


# ── PyTorch Dataset wrapper ────────────────────────────────────────────────

class NumpyDataset(Dataset):
    """Wraps NumPy (N, H, W, 3) arrays as a PyTorch Dataset.

    Parameters
    ----------
    images : np.ndarray  (N, H, W, 3) float64 [0, 1]
    labels : np.ndarray  (N,) int64
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]              # (H, W, 3)
        img = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W)
        return img, int(self.labels[idx])


# ── EfficientNetB0 wrapper ─────────────────────────────────────────────────

class EfficientNetModel:
    """Fine-tuned EfficientNetB0 classifier.

    Parameters
    ----------
    n_classes  : int
    lr         : float
    epochs     : int
    batch_size : int
    patience   : int
    optimizer  : str   'adam' or 'sgd'
    device     : str   'cuda' or 'cpu' (auto-detected if None)
    """

    def __init__(self, n_classes=NUM_CLASSES, lr=EFF_LR, epochs=EFF_EPOCHS,
                 batch_size=EFF_BATCH, patience=EFF_PATIENCE,
                 optimizer="adam", device=None):

        self.n_classes  = n_classes
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.patience   = patience
        self.opt_name   = optimizer
        self.history    = []

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"  [EfficientNet] using device: {self.device}")

        # Load pre-trained EfficientNetB0, replace classifier head
        self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, n_classes)
        )
        self.model = self.model.to(self.device)

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            log_path=None, ckpt_dir=None, run_name="efficientnet"):
        """Fine-tune EfficientNetB0.

        Parameters
        ----------
        X_train : np.ndarray  (N, H, W, 3)
        y_train : np.ndarray  (N,)
        X_val   : np.ndarray  optional
        y_val   : np.ndarray  optional
        log_path : str
        ckpt_dir : str
        run_name : str
        """
        train_ds = NumpyDataset(X_train, y_train)
        train_dl = DataLoader(train_ds, batch_size=self.batch_size,
                              shuffle=True, num_workers=0)

        val_dl = None
        if X_val is not None:
            val_ds = NumpyDataset(X_val, y_val)
            val_dl = DataLoader(val_ds, batch_size=self.batch_size,
                                shuffle=False, num_workers=0)

        criterion = nn.CrossEntropyLoss()

        if self.opt_name == "adam":
            optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        else:
            optimizer = optim.SGD(self.model.parameters(), lr=self.lr,
                                  momentum=0.9, weight_decay=1e-4)

        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        best_val_loss  = np.inf
        patience_count = 0

        for epoch in range(1, self.epochs + 1):
            # ── train ──
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total   = 0

            for imgs, lbls in train_dl:
                imgs = imgs.to(self.device)
                lbls = lbls.to(self.device)

                optimizer.zero_grad()
                out  = self.model(imgs)
                loss = criterion(out, lbls)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()

                train_loss    += loss.item() * len(lbls)
                train_correct += (out.argmax(1) == lbls).sum().item()
                train_total   += len(lbls)

            scheduler.step()
            train_loss /= train_total
            train_acc   = train_correct / train_total
            current_lr  = scheduler.get_last_lr()[0]

            # ── validate ──
            val_loss = val_acc = None
            if val_dl is not None:
                self.model.eval()
                v_loss = 0.0; v_correct = 0; v_total = 0
                with torch.no_grad():
                    for imgs, lbls in val_dl:
                        imgs = imgs.to(self.device)
                        lbls = lbls.to(self.device)
                        out  = self.model(imgs)
                        loss = criterion(out, lbls)
                        v_loss    += loss.item() * len(lbls)
                        v_correct += (out.argmax(1) == lbls).sum().item()
                        v_total   += len(lbls)
                val_loss = v_loss / v_total
                val_acc  = v_correct / v_total

            self.history.append({
                "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc, "lr": current_lr
            })

            print(f"  Epoch {epoch:3d}/{self.epochs}  "
                  f"loss={train_loss:.4f}  acc={train_acc:.4f}"
                  + (f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}" if val_loss else ""))

            check = val_loss if val_loss is not None else train_loss
            if check < best_val_loss - 1e-6:
                best_val_loss  = check
                patience_count = 0
                if ckpt_dir:
                    os.makedirs(ckpt_dir, exist_ok=True)
                    torch.save({
                        "epoch": epoch,
                        "model_state": self.model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "history": self.history
                    }, os.path.join(ckpt_dir, f"{run_name}_best.pt"))
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

        if log_path:
            self._save_log(log_path)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : np.ndarray  (N, H, W, 3)

        Returns
        -------
        np.ndarray  (N,) int64
        """
        self.model.eval()
        ds = NumpyDataset(X, np.zeros(len(X), dtype=np.int64))
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
        preds = []
        with torch.no_grad():
            for imgs, _ in dl:
                imgs = imgs.to(self.device)
                out  = self.model(imgs)
                preds.append(out.argmax(1).cpu().numpy())
        return np.concatenate(preds)

    def score(self, X, y):
        return float((self.predict(X) == np.array(y)).mean())

    def _save_log(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keys = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in self.history:
                w.writerow({k: row.get(k, "") for k in keys})

    def load_checkpoint(self, path):
        """Load saved weights and resume."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.history = ckpt.get("history", [])
        return self
