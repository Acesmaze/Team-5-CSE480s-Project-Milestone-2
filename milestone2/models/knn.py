"""
models/knn.py
=============
K-Nearest Neighbours classifier implemented from scratch.

Distance metric: Euclidean (L2), implemented from scratch using NumPy
broadcasting — no sklearn or scipy distance functions used.

Usage
-----
    knn = KNN(k=5)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_val)
"""

import numpy as np


class KNN:
    """K-Nearest Neighbours classifier.

    Parameters
    ----------
    k : int
        Number of neighbours (default 5).

    Attributes
    ----------
    X_train : np.ndarray  (N, D)
    y_train : np.ndarray  (N,)
    k       : int
    """

    def __init__(self, k: int = 5):
        if not isinstance(k, int) or k < 1:
            raise ValueError(f"'k' must be a positive integer; got {k}.")
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        """Store training data.

        Parameters
        ----------
        X : np.ndarray  (N, D)  feature matrix
        y : np.ndarray  (N,)    integer class labels

        Returns
        -------
        self
        """
        self.X_train = np.array(X, dtype=np.float64)
        self.y_train = np.array(y, dtype=np.int64)
        return self

    def _euclidean_distances(self, X: np.ndarray) -> np.ndarray:
        """Compute pairwise Euclidean distances from scratch.

        Uses the identity:
            ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * a @ b.T

        Parameters
        ----------
        X : np.ndarray  (M, D)  query points

        Returns
        -------
        np.ndarray  (M, N)  distances to all training points

        Notes
        -----
        Fully vectorised — no Python loop over samples.
        """
        # (M,)  sum of squares for each query
        X_sq    = (X ** 2).sum(axis=1, keepdims=True)          # (M, 1)
        # (N,)  sum of squares for each training point
        Xtr_sq  = (self.X_train ** 2).sum(axis=1, keepdims=True).T  # (1, N)
        # cross term
        cross   = X @ self.X_train.T                            # (M, N)

        dist_sq = X_sq + Xtr_sq - 2.0 * cross
        # numerical safety: clip negatives caused by floating-point errors
        dist_sq = np.maximum(dist_sq, 0.0)
        return np.sqrt(dist_sq)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for query points.

        Parameters
        ----------
        X : np.ndarray  (M, D)

        Returns
        -------
        np.ndarray  (M,)  predicted integer labels
        """
        if self.X_train is None:
            raise RuntimeError("Call fit() before predict().")

        X       = np.array(X, dtype=np.float64)
        dists   = self._euclidean_distances(X)          # (M, N)
        # indices of k nearest neighbours for each query
        nn_idx  = np.argsort(dists, axis=1)[:, :self.k] # (M, k)
        nn_lbls = self.y_train[nn_idx]                   # (M, k)

        # majority vote
        n_classes = int(self.y_train.max()) + 1
        votes     = np.zeros((len(X), n_classes), dtype=np.int64)
        for i in range(self.k):
            votes[np.arange(len(X)), nn_lbls[:, i]] += 1
        return votes.argmax(axis=1).astype(np.int64)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy on (X, y).

        Parameters
        ----------
        X : np.ndarray  (M, D)
        y : np.ndarray  (M,)

        Returns
        -------
        float  accuracy in [0, 1]
        """
        preds = self.predict(X)
        return float((preds == np.array(y, dtype=np.int64)).mean())
