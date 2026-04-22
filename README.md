# Synthetic medical triage — course-compliant ML pipeline

This project predicts **ER triage level** (4 classes) from vitals and arrival mode using **NumPy-only** models (no scikit-learn / XGBoost / PyTorch **training** APIs), per course rules.

## Layout

| Path | Purpose |
|------|---------|
| `synthetic_medical_triage.csv` | Dataset |
| `src/data.py` | Load CSV, engineer features, stratified splits, z-score scaling |
| `src/softmax_regression.py` | Multinomial logistic regression (softmax + cross-entropy + L2) |
| `src/mlp_numpy.py` | Two-layer MLP (ReLU → softmax), optional dropout |
| `src/random_forest_numpy.py` | CART decision tree (Gini) + Random Forest (bagging). *Not* gradient boosting (XGBoost); see file docstring. |
| `src/metrics.py` | Accuracy, precision/recall/F1, confusion matrix |
| `src/inference.py` | Load `artifacts/` and predict one patient row |
| `scripts/train_models.py` | Offline training; writes `artifacts/` |
| `streamlit_app.py` | Web UI |
| `docs/ML_PIPELINE_PROPOSAL.md` | Proposal text aligned to rubric 4.1–4.2 |
| `notebooks/offline_eda.ipynb` | Exploration plots (Matplotlib only) |
| `synthetic-medical-triage-priority-insights.ipynb` | **Legacy** exploratory notebook (uses sklearn — **not** course-compliant for training) |

## Setup

```bash
cd "/path/to/Final Proj"
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_models.py
```

## Streamlit

```bash
streamlit run streamlit_app.py
```

## Reproducibility

Training uses `numpy.random.Generator(42)` for shuffling and weight init. Splits are **stratified** by class (64% train / 16% validation / 20% test). **Three** models are trained (softmax, MLP, random forest). The default deploy target is whichever has **highest validation macro-F1**; Streamlit can run any of the three. The tree model is **Random Forest** (bagging + CART); it is **not** an XGBoost reimplementation (XGBoost is gradient-boosted trees with a different objective and optimization).
