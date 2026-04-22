# Project proposal sections — End-to-end ML (aligned to rubric 4.1 / 4.2)

Use subsections below in your write-up; equations are in LaTeX form for copying into Word/Overleaf.

---

## 4.1 Offline model training and evaluation

### 4.1.1 Data collection, exploration, and processing

**1) Dataset and data types**

We use the **Synthetic Medical Triage** CSV: one row per simulated ED encounter. **Numerical** features include age, vital signs (heart rate, systolic BP, SpO₂, temperature), pain score, chronic disease count, and prior ED visit count. **Categorical** data is **arrival mode** (`walk_in`, `ambulance`, `wheelchair`). The **target** is **triage level** (integer labels 0–3). There are **no images, audio, or free-text chief complaints** in this dataset.

**2) Quantity**

18,000 rows × 10 raw columns (plus derived columns after feature construction).

**3) Year**

Not prominently versioned on the public artifact we use; cite **“Kaggle-style / course synthetic triage benchmark, 2025–2026”** or the exact Kaggle listing year if you attach the official page.

**4) Source**

Original notebook referenced **Kaggle** (`/kaggle/input/synthetic-medical-triage-priority-dataset/`). In this repo the file is `synthetic_medical_triage.csv` beside the code.

**5) Use in the project**

Train supervised **multi-class classifiers** to map patient descriptors → triage level; evaluate generalization on a held-out test split; deploy the chosen model in **Streamlit** for interactive prediction.

**6) Ground truth**

Labels `triage_level` are **provided** as the supervision signal (synthetic triage “correct” outcome). We **do not** hand-label data. All supervised models minimize loss against these labels. If labels were absent, alternatives would be nurse consensus, expert review, or proxy labels (with limitations stated).

**7) Exploration displays (web / report)**

Planned figures (implemented in `notebooks/offline_eda.ipynb` and/or report):

- **Histograms / KDE** of vitals by class awareness.
- **Boxplots** / **violin plots** of vitals vs triage level (spread and overlap).
- **Scatterplots** of e.g. SpO₂ vs heart rate, colored by triage.
- **Lineplots** of mean vitals vs triage (monotone stress signals).
- **Correlation heatmap** among engineered numerics and label (optional).

**8) Preprocessing (with justification)**

| Technique | What we do | Why |
|-----------|------------|-----|
| **Cleaning** | Verify missing/duplicate counts (expect none); no row drops unless corruption found | Avoid training on NaNs. |
| **Encoding** | One-hot **arrival mode** (3 binary columns) | Categorical → numeric for linear / neural models. |
| **Feature creation** | Clinical **flags**: abnormal BP, tachycardia, hypoxia, fever, high pain, elderly; **risk_flag_count** | Captures threshold effects common in triage; improves linear separability. |
| **Normalization** | **Z-score** per feature using **train** mean/std; apply to val/test | Stabilizes gradient descent; fair comparison across scales. |
| **Correlations** | Heatmap for analysis | Informs redundancy; we **do not** whiten/do PCA for the baseline pipeline. |
| **Outliers** | Retained (synthetic data); could use IQR capping later | Avoid removing legitimate critical vitals. |
| **Dimensionality reduction** | Optional future PCA | Not required with ~18 features. |

Expected findings (e.g., lower SpO₂ and higher pain associated with higher triage) **justify** using both **linear softmax** and **nonlinear MLP**.

---

### 4.1.2 Methods and model training

**Problem formulation**

Multi-class classification: \( y \in \{0,1,2,3\} \) from \(\mathbf{x} \in \mathbb{R}^d\). We estimate conditional probabilities \(P(y=k\mid \mathbf{x})\).

**Method A — Multinomial logistic regression (softmax)**

Linear scores: \(\mathbf{z} = \mathbf{W}^\top \tilde{\mathbf{x}}\) with \(\tilde{\mathbf{x}} = [1, \mathbf{x}^\top]^\top\) (bias column included in \(\mathbf{W} \in \mathbb{R}^{(d+1)\times K}\)).

Softmax:

\[
\sigma_k(\mathbf{z}) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
\]

Training minimizes **average cross-entropy** with **L2** on non-bias weights:

\[
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} y_{ik}\log \sigma_k(\mathbf{z}_i) + \frac{\lambda}{2N}\sum_{k}\|\mathbf{w}_k\|_2^2
\]

Optimization: **mini-batch gradient descent** (implementation in `src/softmax_regression.py`; **NumPy only**).

**Method B — Two-layer feedforward network (ANN)**

Hidden layer (ReLU):

\[
\mathbf{h} = \mathrm{ReLU}(\mathbf{x}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})
\]

Output logits and softmax probabilities \(\hat{\mathbf{p}} = \mathrm{softmax}(\mathbf{h}\mathbf{W}^{(2)}+\mathbf{b}^{(2)})\).

Loss: same cross-entropy (+ L2). **Backpropagation** updates \(\mathbf{W}^{(1)},\mathbf{b}^{(1)},\mathbf{W}^{(2)},\mathbf{b}^{(2)}\) (`src/mlp_numpy.py`). Optional **dropout** during training reduces overfitting.

**Course compliance**

All training uses **NumPy** (and **Pandas** for I/O and column operations). **No** `sklearn`, `xgboost`, or DL framework training APIs.

**Why these suit triage**

- Softmax regression: strong baseline, calibrated linear boundaries on engineered features.
- MLP: captures **interactions** (e.g., hypoxia × tachycardia) without hand-written cross-terms.

**Inputs / outputs**

- **Input:** engineered 18-dimensional vector (after pandas feature construction + scaling at inference time).
- **Output:** probability vector \((p_0,\ldots,p_{K-1})\) and argmax class; Streamlit shows **bar chart** of \(p_k\).

---

### 4.1.3 Model evaluation

**Metrics (with equations)**

Let \(y_i,\hat{y}_i\) be true/predicted labels over \(N\) test points.

1. **Accuracy**  
   \(\mathrm{Acc} = \frac{1}{N}\sum_i \mathbf{1}[y_i=\hat{y}_i]\).

2. **Macro-averaged F1**  
   Per class \(k\): \(P_k = \frac{TP_k}{TP_k+FP_k}\), \(R_k = \frac{TP_k}{TP_k+FN_k}\), \(F1_k = \frac{2P_kR_k}{P_k+R_k}\).  
   \(\mathrm{F1}_{macro} = \frac{1}{K}\sum_k F1_k\).

3. **Per-class recall** for critical levels (e.g., 2 & 3) — **under-triage risk** monitoring.

**Why these metrics**

Accuracy summarizes overall correctness; **macro-F1** treats rare severe classes as important; **recall on high triage** aligns with patient safety.

**Train / validation / test**

**Stratified** split by class: **64% train / 16% validation / 20% test** (reproducible RNG seed). **Hyperparameters** (learning rate, L2, hidden size, dropout, epochs) are tuned using **validation loss / macro-F1**; **test** used once for final numbers in the report.

**Planned experiments**

- Learning rate ablations (e.g., \(\{0.05, 0.1, 0.15\}\) for softmax; analogous for MLP).
- Hidden width / dropout grid (e.g., 32 vs 64 units; dropout 0 vs 0.1).

**Overfitting / underfitting controls**

- **L2 regularization** (softmax and weight decay in MLP).
- **Early stopping** on validation loss.
- **Dropout** in MLP (training only).

---

### 4.1.4 Model deployment

**Selection rule**

After training both models, compute **macro-F1 on the validation split**. Deploy the model with **higher validation macro-F1**. Tie-break: prefer simpler model (softmax) if scores are within a small tolerance.

**Trade-offs**

- Softmax: faster, more interpretable weights, fewer parameters.
- MLP: may improve interaction modeling at the cost of complexity and tuning.

The Streamlit app loads **`artifacts/model_metrics.json`** (which records the choice) and the corresponding weight file (`softmax.npz` or `mlp.npz`) plus **`scaler.npz`** for preprocessing parity with training.

---

## 4.2 Front-end application (Streamlit)

### Target population

**Instructional / demonstration:** clinical educators, course staff, or triage researchers evaluating **synthetic** triage UX — **not** for real patient decisions.

### UI layout (sketch in report)

Two columns: **left** — sliders/inputs for vitals and arrival mode; **right** — predicted label, numeric probability **bar chart**, short disclaimer.

### Inputs

Sliders/inputs: age, heart rate, systolic BP, SpO₂, temperature, pain (1–10), chronic disease count, prior ED visits, **arrival mode** select box, **Predict** button.

### Outputs

Predicted triage label (0–3), natural-language severity hint, **per-class probabilities** (softmax output).

### Front–back connection

`streamlit_app.py` collects inputs → builds the same engineered feature row as offline training → applies saved \(\mu,\sigma\) → forward pass through **deployed** NumPy weights → displays probabilities. No re-training at runtime.

---

## Reproducing results

```bash
python scripts/train_models.py
```

Read `artifacts/model_metrics.json` for validation choice and test metrics.
