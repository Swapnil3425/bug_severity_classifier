# Eclipse JDT Bug Severity Classifier

An end-to-end NLP and machine learning project that predicts the severity level of Eclipse JDT bug reports (`blocker`, `critical`, `major`, `normal`, `minor`, `trivial`, `enhancement`) from report text (`Summary` + `Description`), and tests whether adding simple structural completeness signals (Steps to Reproduce, Observed Behavior, Expected Behavior) improves accuracy.

> See [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for a step-by-step walkthrough of the code and pipeline.

---

## Overview

- **Text-only vs. quality-aware models**: Compares TF-IDF + Logistic Regression / Linear SVM baselines against models augmented with regex-extracted completeness indicators (`has_s2r`, `has_ob`, `has_eb`, `completeness_score`).
- **Leakage-free preprocessing**: Excludes post-triage metadata (`Status`, `Priority`, `Resolution`, `Comments`) and keeps TF-IDF vectorizers inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects so vocabulary and IDF weights are fitted strictly on training folds.
- **Imbalance handling & ensembles**: Evaluates balanced class weights, 3-fold stratified `GridSearchCV` (optimizing Macro-F1), soft voting (with calibrated SVM probabilities), stacking, and a 5-way feature ablation.
- **Memory-safe data scripts & tests**: Streams a 6.3 GB raw CSV in chunks, builds a reproducible 10,000-report subset, and includes 52 unit/regression tests running on GitHub Actions CI.

---

## Results Summary

Evaluated on a fixed stratified split of 10,000 Eclipse JDT bug reports (8,000 train / 2,000 test across 7 severity classes):

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Text-only Logistic Regression | 0.5050 | 0.2903 | 0.5423 |
| Text-only Linear SVM | 0.6480 | 0.3065 | 0.6398 |
| Quality-aware Logistic Regression | 0.5030 | 0.2805 | 0.5405 |
| **Quality-aware Linear SVM** | **0.6485** | **0.3090** | **0.6405** |
| Quality-aware Voting Ensemble | 0.6765 | 0.3028 | 0.6499 |
| Quality-aware Stacking Ensemble | 0.2675 | 0.1980 | 0.2895 |

- **Takeaway**: Class imbalance is strong (`normal` makes up ~67% of reports while `blocker` is <1%), so Macro-F1 is a much better indicator than raw accuracy. Adding regex-based completeness flags gave only tiny differences over TF-IDF text alone (`0.3090` vs `0.3065` Macro-F1 for Linear SVM; `0.3108` for `Text + OB`).

![Model Performance Comparison](reports/figures/figure_01_model_performance.png)

Full chart breakdowns and confusion matrices are in [reports/results_analysis.md](reports/results_analysis.md) and `reports/figures/`.

---

## Tech Stack

- Python 3.11+
- `pandas`, `numpy`, `scikit-learn`, `joblib`
- `matplotlib`, `seaborn`
- `requests`, `pytest`

---

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

---

## Running the Project Locally

Large datasets (`data/raw/JDT_dataset_issues.csv`, `data/processed/jdt_subset.csv`, `data/processed/jdt_features.csv`), generated experiment CSVs, and trained `.joblib` models are excluded from Git via `.gitignore`.

To run the full workflow from raw data, place `JDT_dataset_issues.csv` in `data/raw/` and run:

```bash
# 1. Validate the raw CSV and create a 10,000-report stratified subset
python validate_dataset.py
python create_subset.py

# 2. Extract S2R / OB / EB completeness features
python -m src.feature_engineering

# 3. Run baseline, hyperparameter tuning, ensembles, and ablation
python -m src.severity_experiment
python -m src.systematic_tuning
python -m src.quality_ensemble_experiment
python -m src.feature_ablation_experiment

# 4. Verify saved metrics and regenerate charts
python scripts/generate_result_visualizations.py
```

---

## Running Tests

The test suite uses synthetic DataFrames and does not require the raw dataset:

```bash
pytest tests -q
```

---

## Project Structure

```text
├── create_subset.py                 # Sample a stratified 10k subset from the raw CSV
├── validate_dataset.py              # Chunked validation check on the raw CSV
├── run_pipeline.py                  # Bugzilla REST API collection & baseline pipeline
├── requirements.txt                 # Python dependencies
├── HOW_IT_WORKS.md                  # Detailed codebase walkthrough
├── scripts/
│   └── generate_result_visualizations.py  # Metric verification & chart generator
├── src/                             # Core data, feature, modeling, and experiment modules
├── tests/                           # 52 unit and regression tests
└── reports/
    ├── results_analysis.md          # Chart summaries and metric tables
    └── figures/                     # Generated PNG charts
```
