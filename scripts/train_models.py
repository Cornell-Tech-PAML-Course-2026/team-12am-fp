#!/usr/bin/env python3
"""
Offline training in pure NumPy:
  - Multinomial softmax (logistic regression)
  - MLP (ReLU + softmax)
  - Random Forest (bagging + CART / Gini) — tree ensemble, not gradient boosting (XGBoost).

Run from project root:  python scripts/train_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (
    add_bias_column,
    engineer_features,
    load_raw_dataframe,
    one_hot,
    resolve_data_csv,
    standardize_fit,
    standardize_transform,
    stratified_train_val_test,
)
from src.metrics import (
    accuracy,
    confusion_matrix,
    macro_avg,
    precision_recall_f1_per_class,
)
from src.mlp_numpy import MLPClassifier
from src.random_forest_numpy import RandomForestClassifierNumpy, serialize_forest_to_jsonable
from src.softmax_regression import SoftmaxRegression


def main() -> None:
    csv_path = resolve_data_csv(ROOT)
    df = load_raw_dataframe(csv_path)
    X_df, y_series = engineer_features(df)
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)
    y = y_series.to_numpy(dtype=np.int64)
    num_classes = int(y.max() + 1)

    X_tr, y_tr, X_va, y_va, X_te, y_te = stratified_train_val_test(
        X, y, train_frac=0.64, val_frac=0.16, test_frac=0.20
    )
    mu, sig = standardize_fit(X_tr)
    X_trs = standardize_transform(X_tr, mu, sig)
    X_vas = standardize_transform(X_va, mu, sig)
    X_tes = standardize_transform(X_te, mu, sig)

    Y_tr = one_hot(y_tr, num_classes)
    Y_va = one_hot(y_va, num_classes)
    Y_te = one_hot(y_te, num_classes)

    d = X_trs.shape[1]
    X_tr_b = add_bias_column(X_trs)
    X_va_b = add_bias_column(X_vas)
    X_te_b = add_bias_column(X_tes)

    # --- Softmax regression ---
    soft = SoftmaxRegression(num_features=d + 1, num_classes=num_classes, l2=1e-2, seed=42)
    soft.fit(
        X_tr_b,
        Y_tr,
        X_val=X_va_b,
        Y_val_onehot=Y_va,
        lr=0.15,
        batch_size=256,
        epochs=400,
        early_stop_patience=40,
        seed=42,
    )
    pred_val_s = soft.predict(X_va_b)
    pre_vs, rec_vs, f1_vs = precision_recall_f1_per_class(y_va, pred_val_s, num_classes)
    pred_s = soft.predict(X_te_b)
    pre, rec, f1 = precision_recall_f1_per_class(y_te, pred_s, num_classes)
    metrics_soft = {
        "name": "softmax_regression",
        "val_macro_f1": macro_avg(f1_vs),
        "test_accuracy": accuracy(y_te, pred_s),
        "macro_precision": macro_avg(pre),
        "macro_recall": macro_avg(rec),
        "macro_f1": macro_avg(f1),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": confusion_matrix(y_te, pred_s, num_classes).tolist(),
    }

    # --- MLP ---
    mlp = MLPClassifier(
        input_dim=d,
        hidden_dim=64,
        num_classes=num_classes,
        l2=1e-3,
        dropout=0.1,
        seed=42,
    )
    mlp.fit(
        X_trs,
        Y_tr,
        X_val=X_vas,
        Y_val_onehot=Y_va,
        lr=0.08,
        batch_size=256,
        epochs=500,
        early_stop_patience=45,
        seed=42,
    )
    pred_val_m = mlp.predict(X_vas)
    pre_vm, rec_vm, f1_vm = precision_recall_f1_per_class(y_va, pred_val_m, num_classes)
    pred_m = mlp.predict(X_tes)
    pre_m, rec_m, f1_m = precision_recall_f1_per_class(y_te, pred_m, num_classes)
    metrics_mlp = {
        "name": "mlp_relu_softmax",
        "val_macro_f1": macro_avg(f1_vm),
        "test_accuracy": accuracy(y_te, pred_m),
        "macro_precision": macro_avg(pre_m),
        "macro_recall": macro_avg(rec_m),
        "macro_f1": macro_avg(f1_m),
        "per_class_f1": f1_m.tolist(),
        "confusion_matrix": confusion_matrix(y_te, pred_m, num_classes).tolist(),
    }

    # --- Random Forest (tree ensemble; NumPy-only, distinct from XGBoost boosting) ---
    rf = RandomForestClassifierNumpy(
        n_estimators=40,
        max_depth=16,
        min_samples_leaf=25,
        min_samples_split=40,
        max_features=None,
        seed=42,
    )
    rf.fit(X_trs, y_tr)
    pred_val_f = rf.predict(X_vas)
    pre_vf, rec_vf, f1_vf = precision_recall_f1_per_class(y_va, pred_val_f, num_classes)
    pred_f = rf.predict(X_tes)
    pre_f, rec_f, f1_f = precision_recall_f1_per_class(y_te, pred_f, num_classes)
    metrics_rf = {
        "name": "random_forest_numpy",
        "val_macro_f1": macro_avg(f1_vf),
        "test_accuracy": accuracy(y_te, pred_f),
        "macro_precision": macro_avg(pre_f),
        "macro_recall": macro_avg(rec_f),
        "macro_f1": macro_avg(f1_f),
        "per_class_f1": f1_f.tolist(),
        "confusion_matrix": confusion_matrix(y_te, pred_f, num_classes).tolist(),
    }
    forest_payload = serialize_forest_to_jsonable(rf)

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)

    np.savez(artifacts / "scaler.npz", mu=mu, sigma=sig)
    np.savez(artifacts / "softmax.npz", W=soft.W)
    np.savez(
        artifacts / "mlp.npz",
        W1=mlp.W1,
        b1=mlp.b1,
        W2=mlp.W2,
        b2=mlp.b2,
    )
    (artifacts / "random_forest.json").write_text(
        json.dumps(forest_payload),
        encoding="utf-8",
    )

    # Deploy: best validation macro-F1 among the three
    candidates = [
        ("softmax", metrics_soft["val_macro_f1"]),
        ("mlp", metrics_mlp["val_macro_f1"]),
        ("forest", metrics_rf["val_macro_f1"]),
    ]
    chosen = max(candidates, key=lambda x: x[1])[0]
    meta = {
        "deploy_model": chosen,
        "metrics": {"softmax": metrics_soft, "mlp": metrics_mlp, "forest": metrics_rf},
        "num_classes": num_classes,
        "feature_count": d,
        "feature_names": feature_names,
        "data_csv": str(csv_path),
    }
    (artifacts / "model_metrics.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
