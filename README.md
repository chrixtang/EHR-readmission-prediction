# Predicting 30-Day Hospital Readmission from Basic EHR

A machine-learning study that predicts whether a patient will be **readmitted within 30 days
of discharge** using basic Electronic Health Record (EHR) data. Built for **STAT3612
(Statistical Machine Learning)** at the University of Hong Kong. The project spans the full
modelling spectrum — from an interpretable linear baseline to a deep sequence model — and
treats the problem the way a real clinical decision-support tool would: imbalanced classes,
interpretability, and a sensible precision/recall trade-off.

**Team:** Yip Tsz Lun · Tang Wai Shing · Liu Jiajun · Ho Nok Ching · Leung Ho Chin
**Stack:** Python · scikit-learn · TensorFlow / Keras · pandas · NumPy · Matplotlib · seaborn

---

## Problem

Each hospital stay is a **daily time-series** of clinical signals — demographics, ICD-10
diagnosis groups, lab tests, and medications. The target is binary
(`readmitted_within_30days`). The dataset is imbalanced: only **~17.6%** of stays end in a
30-day readmission (train: 1,449 / 8,234; validation: 481 / 2,788), so naive accuracy is
misleading and class imbalance is handled throughout.

## Approach

Two parallel tracks, then a comparison.

### Track A — classical ML on engineered aggregate features
Each patient's variable-length daily sequence is collapsed into a fixed feature vector by
computing, per signal, the **mean, standard deviation, median, range (max−min), linear-trend
slope**, and (for medications) the **proportion of non-zero days** — yielding **1,026
features**. Features are standardized, then three models are trained with class weighting:

| Model | Role | Validation AUROC |
|---|---|---|
| **Lasso logistic regression** | Interpretable baseline + L1 feature selection (1,026 → 99 features) | **0.7646** (best) |
| **Random Forest** | Non-linear interactions; `GridSearchCV`-tuned; feature importance | 0.7628 |
| **SVM (RBF kernel)** | Kernel-based high-margin classifier | 0.7586 |

A **VotingClassifier ensemble** and a **pairwise prediction-correlation analysis** (Pearson
between model probabilities, all ≈ 0.82–0.89) round out the comparison. Decision thresholds
are tuned with **Youden's J statistic** rather than left at 0.5.

### Track B — deep sequence model (the "best model")
A **4-layer stacked LSTM** (256 → 192 → 128 → 64 units) over a padded 50-day window, with
dropout, batch normalization, and L2 regularization on each block, followed by dense layers
and a sigmoid head. Trained with **Adam + gradient clipping**, a **custom learning-rate
schedule**, **early stopping on validation AUC**, and **class weights**. Reaches a validation
**AUC of 0.7405** and uncovers temporal structure (longer, more complex stays → higher
predicted risk). Interpreted with **permutation feature importance** (age, gender, ethnicity,
and ICD groups such as D60–D64 and J90–J94 emerge as top predictors).

## Headline findings

- All models land in a tight **AUROC band of ~0.74–0.76**; Lasso is marginally best *and* the
  most interpretable, making it the natural choice for a transparent clinical tool.
- The **LSTM** is recommended as the deployment model not for raw AUROC but for its ability to
  model *temporal* patient trajectories and sustain recall on the minority (readmitted) class.
- **Lab values and medication patterns** are the most predictive signal across models;
  diagnosis codes are secondary.

---

## Repository layout

```
ehr-readmission-prediction/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── full_model.ipynb        # Lasso, Random Forest, SVM, ensemble + correlation, and LSTM
│   └── best_model_lstm.ipynb   # the final deep LSTM, end to end
└── report/
    ├── STAT3612_Report.pdf     # full written report (methods, results, evaluation)
    └── STAT3612_Slides.pdf     # presentation deck
```

### A note on the data
The EHR data (a preprocessed pickle of per-patient daily sequences plus label CSVs) is **not
included** — it is sensitive patient data and is not ours to redistribute. The notebooks expect
the pickle/CSV paths at the top of the data-loading cell; point them at your own copy to run.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/full_model.ipynb
```
A GPU is recommended for the LSTM but not required for the scikit-learn models.

## Limitations
Modest AUROC ceiling (~0.76) typical of basic-EHR readmission tasks; the minority class is hard
(recall ≈ 0.45–0.53). Aggregate features in Track A discard temporal ordering; the LSTM recovers
some of it but at higher variance. Future work: richer multimodal signals, calibrated
probabilities, and a properly held-out test evaluation.
