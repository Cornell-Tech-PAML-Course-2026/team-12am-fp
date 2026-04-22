"""
Multinomial logistic regression (softmax) with L2 regularization.
Trained with mini-batch gradient descent. All NumPy.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def cross_entropy_loss(
    probs: np.ndarray, Y_onehot: np.ndarray, eps: float = 1e-12
) -> float:
    n = probs.shape[0]
    p = np.clip(probs, eps, 1.0)
    return float(-np.sum(Y_onehot * np.log(p)) / n)


class SoftmaxRegression:
    """Weights W: shape (d, K) for input X (n, d) — include bias as first column of X."""

    def __init__(self, num_features: int, num_classes: int, l2: float = 1e-2, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = 0.01 * rng.standard_normal((num_features, num_classes))
        self.l2 = l2
        self.num_classes = num_classes

    def forward(self, X: np.ndarray) -> np.ndarray:
        return softmax(X @ self.W)

    def loss(self, X: np.ndarray, Y_onehot: np.ndarray) -> float:
        probs = self.forward(X)
        ce = cross_entropy_loss(probs, Y_onehot)
        reg = 0.5 * self.l2 * np.sum(self.W[1:, :] ** 2)
        return ce + reg / X.shape[0]

    def grad(self, X: np.ndarray, Y_onehot: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        probs = self.forward(X)
        diff = (probs - Y_onehot) / n
        g = X.T @ diff
        g[1:, :] += self.l2 * self.W[1:, :] / n
        return g

    def fit(
        self,
        X: np.ndarray,
        Y_onehot: np.ndarray,
        X_val: np.ndarray | None = None,
        Y_val_onehot: np.ndarray | None = None,
        lr: float = 0.1,
        batch_size: int = 256,
        epochs: int = 200,
        early_stop_patience: int = 25,
        seed: int = 42,
    ) -> dict:
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_W = self.W.copy()
        patience = 0
        idx = np.arange(n)

        for epoch in range(epochs):
            rng.shuffle(idx)
            for start in range(0, n, batch_size):
                batch = idx[start : start + batch_size]
                g = self.grad(X[batch], Y_onehot[batch])
                self.W -= lr * g

            tl = self.loss(X, Y_onehot)
            history["train_loss"].append(tl)
            if X_val is not None and Y_val_onehot is not None:
                vl = self.loss(X_val, Y_val_onehot)
                history["val_loss"].append(vl)
                if vl < best_val - 1e-6:
                    best_val = vl
                    best_W = self.W.copy()
                    patience = 0
                else:
                    patience += 1
                if patience >= early_stop_patience:
                    self.W = best_W
                    break
        if X_val is not None:
            self.W = best_W
        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)
