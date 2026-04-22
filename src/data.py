"""Load CSV and build feature matrix with Pandas; splits and scaling with NumPy only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ARRIVAL_MODES = ("walk_in", "ambulance", "wheelchair")


def resolve_data_csv(project_root: Path | None = None) -> Path:
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent
    p = project_root / "synthetic_medical_triage.csv"
    if p.is_file():
        return p
    for base in Path.cwd().parents:
        q = base / "synthetic_medical_triage.csv"
        if q.is_file():
            return q
    raise FileNotFoundError("synthetic_medical_triage.csv not found")


def load_raw_dataframe(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    d = df.copy()
    y = d["triage_level"].astype(np.int64)
    d = d.drop(columns=["triage_level"])
    for m in ARRIVAL_MODES:
        d[f"arrival_{m}"] = (d["arrival_mode"] == m).astype(np.float64)
    d = d.drop(columns=["arrival_mode"])

    d["abnormal_bp"] = (
        (d["systolic_blood_pressure"] < 90)
        | (d["systolic_blood_pressure"] > 160)
    ).astype(np.float64)
    d["tachycardia"] = (d["heart_rate"] > 100).astype(np.float64)
    d["hypoxia"] = (d["oxygen_saturation"] < 92).astype(np.float64)
    d["fever"] = (d["body_temperature"] > 38).astype(np.float64)
    d["high_pain"] = (d["pain_level"] >= 7).astype(np.float64)
    d["elderly"] = (d["age"] >= 75).astype(np.float64)
    flag_cols = [
        "abnormal_bp",
        "tachycardia",
        "hypoxia",
        "fever",
        "high_pain",
        "elderly",
    ]
    d["risk_flag_count"] = d[flag_cols].sum(axis=1).astype(np.float64)

    return d, y


def dataframe_to_numpy(
    X_df: pd.DataFrame, feature_names: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    names = list(X_df.columns) if feature_names is None else feature_names
    missing = [c for c in names if c not in X_df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return X_df[names].to_numpy(dtype=np.float64), names


def stratified_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float = 0.64,
    val_frac: float = 0.16,
    test_frac: float = 0.20,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, ...]:
    """64/16/20 default so train+val=80% for reporting test as held-out 20%."""
    if rng is None:
        rng = np.random.default_rng(42)
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    classes = np.unique(y)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(train_frac * n))
        n_val = int(round(val_frac * n))
        a, b, rest = idx[:n_train], idx[n_train : n_train + n_val], idx[n_train + n_val :]
        train_idx.extend(a.tolist())
        val_idx.extend(b.tolist())
        test_idx.extend(rest.tolist())
    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)
    test_idx = np.array(test_idx, dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return (
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
        X[test_idx],
        y[test_idx],
    )


def standardize_fit(
    X_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    return mu, sigma


def standardize_transform(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (X - mu) / sigma


def add_bias_column(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    return np.hstack([np.ones((n, 1), dtype=np.float64), X])


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((len(y), num_classes), dtype=np.float64)
    out[np.arange(len(y)), y.astype(np.int64)] = 1.0
    return out


def feature_row_from_patient(
    age: float,
    heart_rate: float,
    systolic_blood_pressure: float,
    oxygen_saturation: float,
    body_temperature: float,
    pain_level: float,
    chronic_disease_count: int,
    previous_er_visits: int,
    arrival_mode: str,
    feature_names: list[str],
) -> np.ndarray:
    """Single patient -> 1 x d row matching `feature_names` order (after engineering, before bias)."""
    row: dict[str, float] = {
        "age": float(age),
        "heart_rate": float(heart_rate),
        "systolic_blood_pressure": float(systolic_blood_pressure),
        "oxygen_saturation": float(oxygen_saturation),
        "body_temperature": float(body_temperature),
        "pain_level": float(pain_level),
        "chronic_disease_count": float(chronic_disease_count),
        "previous_er_visits": float(previous_er_visits),
    }
    for m in ARRIVAL_MODES:
        row[f"arrival_{m}"] = 1.0 if arrival_mode == m else 0.0
    row["abnormal_bp"] = float(
        (systolic_blood_pressure < 90) or (systolic_blood_pressure > 160)
    )
    row["tachycardia"] = float(heart_rate > 100)
    row["hypoxia"] = float(oxygen_saturation < 92)
    row["fever"] = float(body_temperature > 38)
    row["high_pain"] = float(pain_level >= 7)
    row["elderly"] = float(age >= 75)
    row["risk_flag_count"] = float(
        row["abnormal_bp"]
        + row["tachycardia"]
        + row["hypoxia"]
        + row["fever"]
        + row["high_pain"]
        + row["elderly"]
    )
    vals = np.array([row[c] for c in feature_names], dtype=np.float64).reshape(1, -1)
    return vals
