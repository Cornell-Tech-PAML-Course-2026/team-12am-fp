"""
Two-layer feedforward classifier: ReLU hidden, softmax output.
Backpropagation with mini-batch SGD. NumPy only.
"""

from __future__ import annotations

import numpy as np

from .softmax_regression import cross_entropy_loss, softmax


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)


class MLPClassifier:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        l2: float = 1e-3,
        dropout: float = 0.0,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        # He init for ReLU
        self.W1 = rng.standard_normal((input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.standard_normal((hidden_dim, num_classes)) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((1, num_classes))
        self.l2 = l2
        self.dropout = dropout
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

    def forward(
        self, X: np.ndarray, train: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        z1 = X @ self.W1 + self.b1
        h = relu(z1)
        mask = None
        if train and self.dropout > 0:
            rng = np.random.default_rng()
            mask = (rng.random(h.shape) > self.dropout).astype(np.float64)
            mask /= 1.0 - self.dropout
            h = h * mask
        logits = h @ self.W2 + self.b2
        probs = softmax(logits)
        return probs, h, z1, mask

    def loss(self, X: np.ndarray, Y_onehot: np.ndarray, train: bool = False) -> float:
        probs, _, _, _ = self.forward(X, train=train)
        ce = cross_entropy_loss(probs, Y_onehot)
        reg = (
            0.5
            * self.l2
            * (np.sum(self.W1**2) + np.sum(self.W2**2))
            / X.shape[0]
        )
        return ce + reg

    def fit(
        self,
        X: np.ndarray,
        Y_onehot: np.ndarray,
        X_val: np.ndarray | None = None,
        Y_val_onehot: np.ndarray | None = None,
        lr: float = 0.05,
        batch_size: int = 256,
        epochs: int = 250,
        early_stop_patience: int = 30,
        seed: int = 42,
    ) -> dict:
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_state = (
            self.W1.copy(),
            self.b1.copy(),
            self.W2.copy(),
            self.b2.copy(),
        )
        patience = 0
        idx = np.arange(n)

        for epoch in range(epochs):
            rng.shuffle(idx)
            for start in range(0, n, batch_size):
                batch = idx[start : start + batch_size]
                Xb = X[batch]
                Yb = Y_onehot[batch]
                m = Xb.shape[0]

                probs, h, z1, mask = self.forward(Xb, train=True)
                diff = (probs - Yb) / m
                dW2 = h.T @ diff + self.l2 * self.W2 / m
                db2 = np.sum(diff, axis=0, keepdims=True)
                dh = diff @ self.W2.T
                if mask is not None:
                    dh = dh * mask
                dz1 = dh * relu_grad(z1)
                dW1 = Xb.T @ dz1 + self.l2 * self.W1 / m
                db1 = np.sum(dz1, axis=0, keepdims=True)

                self.W2 -= lr * dW2
                self.b2 -= lr * db2
                self.W1 -= lr * dW1
                self.b1 -= lr * db1

            tl = self.loss(X, Y_onehot, train=False)
            history["train_loss"].append(tl)
            if X_val is not None and Y_val_onehot is not None:
                vl = self.loss(X_val, Y_val_onehot, train=False)
                history["val_loss"].append(vl)
                if vl < best_val - 1e-6:
                    best_val = vl
                    best_state = (
                        self.W1.copy(),
                        self.b1.copy(),
                        self.W2.copy(),
                        self.b2.copy(),
                    )
                    patience = 0
                else:
                    patience += 1
                if patience >= early_stop_patience:
                    break

        if best_state is not None:
            self.W1, self.b1, self.W2, self.b2 = best_state

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _, _, _ = self.forward(X, train=False)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs, _, _, _ = self.forward(X, train=False)
        return probs
