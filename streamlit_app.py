"""
Streamlit front-end for ER triage level prediction (NumPy models only).
Run:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import predict_proba_row

ART = ROOT / "artifacts"


@st.cache_data
def load_meta():
    p = ART / "model_metrics.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


st.set_page_config(
    page_title="Synthetic ER Triage Assistant",
    layout="wide",
)
st.title("Synthetic ER triage predictor")
st.caption(
    "NumPy-only models: softmax (multiclass logistic), MLP, and Random Forest (CART+Gini+bagging). "
    "Not for real clinical use."
)

meta = load_meta()
if meta is None:
    st.error(
        "No trained model found. From the project folder run:\n\n"
        "`python scripts/train_models.py`\n\n"
        "Then refresh this app."
    )
    st.stop()

if "infer_model" not in st.session_state:
    st.session_state.infer_model = meta["deploy_model"]

st.sidebar.subheader("Model switch")
st.sidebar.caption(
    "Validation-time default (deploy): **{0}**".format(meta["deploy_model"])
)
b1, b2, b3 = st.sidebar.columns(3)
if b1.button("Softmax", use_container_width=True, type="primary" if st.session_state.infer_model == "softmax" else "secondary"):
    st.session_state.infer_model = "softmax"
if b2.button("MLP", use_container_width=True, type="primary" if st.session_state.infer_model == "mlp" else "secondary"):
    st.session_state.infer_model = "mlp"
if b3.button("Forest", use_container_width=True, type="primary" if st.session_state.infer_model == "forest" else "secondary"):
    st.session_state.infer_model = "forest"
st.sidebar.caption("“Forest” = bagged decision trees (NumPy). XGBoost-style *boosting* is not implemented.")
st.sidebar.info(f"Using for predictions: **{st.session_state.infer_model}**")

st.sidebar.subheader("Offline metrics (test set)")
for key, label in [("softmax", "Softmax"), ("mlp", "MLP"), ("forest", "Random Forest")]:
    if key not in meta.get("metrics", {}):
        st.sidebar.caption(f"{label}: retrain with `python scripts/train_models.py`")
        continue
    m = meta["metrics"][key]
    row = {
        "accuracy": round(m["test_accuracy"], 4),
        "macro-F1": round(m["macro_f1"], 4),
    }
    if "val_macro_f1" in m:
        row["val_macro-F1"] = round(m["val_macro_f1"], 4)
    st.sidebar.caption(label)
    st.sidebar.json(row)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Patient inputs")
    age = st.slider("Age (years)", 0.0, 100.0, 45.0)
    hr = st.slider("Heart rate (bpm)", 35.0, 160.0, 82.0)
    sbp = st.slider("Systolic BP (mmHg)", 70.0, 220.0, 125.0)
    spo2 = st.slider("Oxygen saturation (%)", 80.0, 100.0, 97.0)
    temp = st.slider("Temperature (°C)", 34.5, 41.5, 37.0)
    pain = st.slider("Pain (1–10)", 1.0, 10.0, 3.0)
    chronic = st.number_input("Chronic disease count", 0, 10, 1)
    prev_er = st.number_input("Previous ER visits", 0, 15, 1)
    mode = st.selectbox("Arrival mode", ["walk_in", "ambulance", "wheelchair"])

run = st.button("Predict triage level", type="primary")

with c2:
    st.subheader("Output")
    if run:
        probs, pred = predict_proba_row(
            ART,
            age,
            hr,
            sbp,
            spo2,
            temp,
            pain,
            int(chronic),
            int(prev_er),
            mode,
            model=st.session_state.infer_model,
        )
        labels = ["Level 0 (least urgent)", "Level 1", "Level 2", "Level 3 (most urgent)"]
        st.metric("Predicted class", f"{pred} — {labels[pred]}")
        st.bar_chart(
            {labels[i]: float(probs[0, i]) for i in range(probs.shape[1])},
        )
        st.caption(
            f"Inference head: **{st.session_state.infer_model}** — bar heights are class probabilities."
        )

st.divider()
st.markdown(
    "**How this connects:** **Predict triage level** runs `predict_proba_row` in `src/inference.py` "
    "using the selected head. Weights: `artifacts/softmax.npz`, `artifacts/mlp.npz`, "
    "and `artifacts/random_forest.json`."
)
