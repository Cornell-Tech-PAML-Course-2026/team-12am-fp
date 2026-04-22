"""Load saved NumPy weights and run inference (no sklearn)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import add_bias_column, feature_row_from_patient, standardize_transform
from .mlp_numpy import MLPClassifier
from .random_forest_numpy import forest_from_jsonable
from .softmax_regression import softmax


def load_artifacts(artifacts_dir: str | Path) -> tuple[dict, Path]:
    d = Path(artifacts_dir)
    meta = json.loads((d / "model_metrics.json").read_text(encoding="utf-8"))
    return meta, d


def predict_proba_row(
    artifacts_dir: str | Path,
    age: float,
    heart_rate: float,
    systolic_blood_pressure: float,
    oxygen_saturation: float,
    body_temperature: float,
    pain_level: float,
    chronic_disease_count: int,
    previous_er_visits: int,
    arrival_mode: str,
    *,
    model: str | None = None,
) -> tuple[np.ndarray, int]:
    """
    Returns (probabilities shape (1, K), predicted_class).

    Parameters
    ----------
    model:
        ``\"softmax\"``, ``\"mlp\"``, or ``\"forest\"`` (NumPy random forest). If ``None``, uses ``deploy_model``.
    """
    meta, d = load_artifacts(artifacts_dir)
    names = meta["feature_names"]
    raw = feature_row_from_patient(
        age,
        heart_rate,
        systolic_blood_pressure,
        oxygen_saturation,
        body_temperature,
        pain_level,
        chronic_disease_count,
        previous_er_visits,
        arrival_mode,
        names,
    )
    sc = np.load(d / "scaler.npz")
    mu, sig = sc["mu"], sc["sigma"]
    x = standardize_transform(raw, mu, sig)
    k = meta["num_classes"]
    which = model if model is not None else meta["deploy_model"]
    if which not in ("softmax", "mlp", "forest"):
        raise ValueError('model must be "softmax", "mlp", "forest", or None')

    if which == "softmax":
        W = np.load(d / "softmax.npz")["W"]
        xb = add_bias_column(x)
        probs = softmax(xb @ W)
        pred = int(np.argmax(probs, axis=1)[0])
        return probs, pred

    if which == "mlp":
        z = np.load(d / "mlp.npz")
        mlp = MLPClassifier(
            input_dim=x.shape[1],
            hidden_dim=z["W1"].shape[1],
            num_classes=k,
            l2=0.0,
            dropout=0.0,
        )
        mlp.W1 = z["W1"]
        mlp.b1 = z["b1"]
        mlp.W2 = z["W2"]
        mlp.b2 = z["b2"]
        probs = mlp.predict_proba(x)
        pred = int(np.argmax(probs, axis=1)[0])
        return probs, pred

    # forest — JSON on disk (bagging + CART; not XGBoost)
    data = json.loads((d / "random_forest.json").read_text(encoding="utf-8"))
    rf = forest_from_jsonable(data, k)
    probs = rf.predict_proba(x)
    pred = int(np.argmax(probs, axis=1)[0])
    return probs, pred
