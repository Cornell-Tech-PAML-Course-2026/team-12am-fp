"""
Decision tree + Random Forest (bagging), multiclass, Gini impurity.
NumPy only — not XGBoost (boosting + regularized objective), but the same *family*
of axis-aligned decision trees used inside tree ensembles.

See module docstring in scripts/train_models.py for the XGBoost vs RF distinction.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _gini(counts: np.ndarray) -> float:
    s = counts.sum()
    if s <= 0:
        return 0.0
    p = counts / s
    return float(1.0 - np.dot(p, p))


def _histogram(y: np.ndarray, num_classes: int) -> np.ndarray:
    return np.bincount(y.astype(np.int64), minlength=num_classes).astype(np.float64)


class DecisionTreeClassifierNumpy:
    """CART-style classification tree; leaves store empirical class probabilities."""

    def __init__(
        self,
        max_depth: int = 14,
        min_samples_leaf: int = 25,
        min_samples_split: int = 40,
        max_features: int | None = None,
        seed: int = 0,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.tree_: dict[str, Any] | None = None
        self.num_classes_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
        self.num_classes_ = int(y.max()) + 1
        n_features = X.shape[1]
        mf = self.max_features
        if mf is None:
            mf = max(1, int(np.sqrt(n_features)))
        self.tree_ = self._build(X, y, np.arange(len(y)), 0, rng, mf)
        return None

    def _build(
        self,
        X: np.ndarray,
        y: np.ndarray,
        idx: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        max_feat: int,
    ) -> dict[str, Any]:
        n = len(idx)
        counts = _histogram(y[idx], self.num_classes_)
        if (
            depth >= self.max_depth
            or n < self.min_samples_split
            or _gini(counts) < 1e-9
        ):
            return self._leaf(counts)

        feat_candidates = rng.choice(X.shape[1], size=min(max_feat, X.shape[1]), replace=False)

        best_gain = 0.0
        best_feat: int | None = None
        best_thr: float | None = None
        g_parent = _gini(counts)

        order_cache: dict[int, np.ndarray] = {}
        for j in feat_candidates:
            vals = X[idx, j]
            order = np.argsort(vals)
            order_cache[j] = order
            sorted_y = y[idx[order]]
            left_c = np.zeros(self.num_classes_, dtype=np.float64)
            for t in range(n - 1):
                left_c[sorted_y[t]] += 1.0
                nL, nR = t + 1, n - t - 1
                if nL < self.min_samples_leaf or nR < self.min_samples_leaf:
                    continue
                right_c = counts - left_c
                gain = g_parent - (nL / n) * _gini(left_c) - (nR / n) * _gini(right_c)
                if gain > best_gain + 1e-9:
                    v0, v1 = vals[order[t]], vals[order[t + 1]]
                    if v0 == v1:
                        continue
                    thr = (float(v0) + float(v1)) / 2.0
                    best_gain = gain
                    best_feat = int(j)
                    best_thr = thr

        if best_feat is None or best_gain <= 1e-12:
            return self._leaf(counts)

        assert best_thr is not None
        mask = X[idx, best_feat] <= best_thr
        left_idx = idx[mask]
        right_idx = idx[~mask]
        if len(left_idx) == 0 or len(right_idx) == 0:
            return self._leaf(counts)

        return {
            "type": "split",
            "feat": best_feat,
            "thr": float(best_thr),
            "left": self._build(X, y, left_idx, depth + 1, rng, max_feat),
            "right": self._build(X, y, right_idx, depth + 1, rng, max_feat),
        }

    def _leaf(self, counts: np.ndarray) -> dict[str, Any]:
        s = counts.sum()
        proba = (counts / s) if s > 0 else np.ones_like(counts) / len(counts)
        maj = int(np.argmax(counts))
        return {"type": "leaf", "proba": proba.astype(np.float64), "pred": maj}

    def _predict_row_proba(self, tree: dict[str, Any], x: np.ndarray) -> np.ndarray:
        if tree["type"] == "leaf":
            return tree["proba"]
        if x[tree["feat"]] <= tree["thr"]:
            return self._predict_row_proba(tree["left"], x)
        return self._predict_row_proba(tree["right"], x)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.tree_ is not None
        n = X.shape[0]
        out = np.zeros((n, self.num_classes_), dtype=np.float64)
        for i in range(n):
            out[i] = self._predict_row_proba(self.tree_, X[i])
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class RandomForestClassifierNumpy:
    """Bootstrap aggregation of decision trees + random feature subsampling at each split."""

    def __init__(
        self,
        n_estimators: int = 45,
        max_depth: int = 14,
        min_samples_leaf: int = 20,
        min_samples_split: int = 35,
        max_features: int | None = None,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.trees_: list[DecisionTreeClassifierNumpy] = []
        self.num_classes_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        self.num_classes_ = int(y.max()) + 1
        n, _ = X.shape
        self.trees_ = []
        for t in range(self.n_estimators):
            idx = rng.choice(n, size=n, replace=True)
            tree = DecisionTreeClassifierNumpy(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                seed=self.seed + t * 9973,
            )
            tree.fit(X[idx], y[idx], rng=np.random.default_rng(self.seed + t * 9973))
            self.trees_.append(tree)
        return None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        acc = np.zeros((X.shape[0], self.num_classes_), dtype=np.float64)
        for tree in self.trees_:
            acc += tree.predict_proba(X)
        return acc / len(self.trees_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def _serialize_node(node: dict[str, Any]) -> dict[str, Any]:
    if node["type"] == "leaf":
        proba = node["proba"]
        return {
            "type": "leaf",
            "proba": np.asarray(proba, dtype=np.float64).tolist(),
            "pred": int(node["pred"]),
        }
    return {
        "type": "split",
        "feat": int(node["feat"]),
        "thr": float(node["thr"]),
        "left": _serialize_node(node["left"]),
        "right": _serialize_node(node["right"]),
    }


def _deserialize_node(node: dict[str, Any]) -> dict[str, Any]:
    if node["type"] == "leaf":
        return {
            "type": "leaf",
            "proba": np.array(node["proba"], dtype=np.float64),
            "pred": int(node["pred"]),
        }
    return {
        "type": "split",
        "feat": int(node["feat"]),
        "thr": float(node["thr"]),
        "left": _deserialize_node(node["left"]),
        "right": _deserialize_node(node["right"]),
    }


def serialize_forest_to_jsonable(forest: RandomForestClassifierNumpy) -> list[dict[str, Any]]:
    return [_serialize_node(t.tree_) for t in forest.trees_ if t.tree_ is not None]


def forest_from_jsonable(data: list[dict[str, Any]], num_classes: int) -> RandomForestClassifierNumpy:
    rf = RandomForestClassifierNumpy(n_estimators=len(data), seed=0)
    rf.num_classes_ = num_classes
    rf.trees_ = []
    for tr in data:
        t = DecisionTreeClassifierNumpy()
        t.num_classes_ = num_classes
        t.tree_ = _deserialize_node(tr)
        rf.trees_.append(t)
    return rf
