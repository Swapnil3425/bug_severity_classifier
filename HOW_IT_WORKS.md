# How This Project Works

This is a personal learning and exploration project built around a practical question: **can we predict the severity of an Eclipse JDT bug report from its text (`Summary` + `Description`), and do simple "report completeness" signals help?**

Along the way, the project explores text classification, imbalanced multi-class evaluation, regex-based feature engineering, data leakage prevention, hyperparameter tuning, ensembling, and error analysis.

---

## 1. The Core Idea

When someone files a bug report, it gets a severity label (`blocker`, `critical`, `major`, `normal`, `minor`, `trivial`, or `enhancement`).

A common intuition is that *how well a bug report is written*—for example, whether the reporter included **Steps to Reproduce (S2R)**, **Observed Behavior (OB)**, or **Expected Behavior (EB)**—might give a classifier extra signal beyond raw keywords.

To test this idea honestly, every experiment compares:
1. **Text-only models**: using just `Summary + Description` via TF-IDF.
2. **Quality-aware models**: using the same TF-IDF text features plus four structural completeness features (`has_s2r`, `has_ob`, `has_eb`, and `completeness_score`).

### Preventing Data Leakage
A major lesson learned early in this project was how easy it is to accidentally leak future information into a model. Fields like `Status`, `Priority`, `Resolution`, and follow-up `Comments` are added *after* triage and strongly correlate with severity—using them gives artificially high scores that wouldn't work on a newly filed bug report.

Because of that:
- Only `Summary` and `Description` (available at report creation time) are used to build `text` and the structural features.
- `src/utils.py` checks for severe label leakage before training.
- All TF-IDF vectorizers sit inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects so vocabulary and IDF weights are learned strictly on training folds, never on test data.

---

## 2. Step-by-Step Workflow

### Step 1: Validate & Sample the Raw Dataset
- **Files**: `validate_dataset.py`, `create_subset.py`
- The raw Eclipse JDT issue export (`data/raw/JDT_dataset_issues.csv`) is ~6.3 GB, which is too large for fast iteration on a laptop.
- `validate_dataset.py` streams it in 10,000-row chunks to inspect missing descriptions, missing IDs, duplicates, and severity class counts.
- `create_subset.py` filters out reports with missing IDs, empty descriptions, or missing severities, deduplicates by bug `ID`, and creates a reproducible, stratified 10,000-report subset (`data/processed/jdt_subset.csv`, seed `42`).

*(There is also an alternative live Bugzilla REST API collector and cleaner in `src/data_collection.py`, `src/data_cleaning.py`, `src/pipeline.py`, and `run_pipeline.py` used during early exploration.)*

### Step 2: Engineer Structural Completeness Features
- **File**: `src/feature_engineering.py`
- Reads `jdt_subset.csv` in small chunks (`chunksize=250`) to keep memory usage low and writes `data/processed/jdt_features.csv` atomically via a `.tmp` file.
- For each report (`Summary` + `Description`), it normalizes serialized linebreaks/case and runs rule-based regex detectors:
  - `has_s2r` (0 or 1): looks for reproduction headings, numbered step lists (`1.` and `2.`), or action-verb sequences (e.g., *open ... then click*), while filtering out negations like *"unable to reproduce"* or *"Steps to reproduce: N/A"*.
  - `has_ob` (0 or 1): looks for observed/actual result headings or clear outcome phrases (e.g., *"the editor shows a blank view"*, *"fails to save"*).
  - `has_eb` (0 or 1): looks for expected-behavior headings or explicit expectation/request phrasing (e.g., *"should display"*, *"would be nice to have"*).
  - `completeness_score` (0 to 3): `has_s2r + has_ob + has_eb`.

### Step 3: Sanity-Check the Heuristics Manually
- **File**: `src/feature_validation.py`
- Regex rules are imperfect, so 50 sampled reports were manually labeled (`manual_s2r`, `manual_ob`, `manual_eb`) to see where the heuristics succeeded and where they missed narrative descriptions.
- `feature_validation.py` matches manual labels to generated features by `ID` and reports precision, recall, F1, confusion counts, and exact mismatch examples.

### Step 4: Baseline & Systematic Tuning
- **Files**: `src/modeling.py`, `src/severity_experiment.py`, `src/systematic_tuning.py`
- Splits the 10,000 reports into **8,000 training** and **2,000 held-out test** reports using a stratified split (`seed=42`) so all 7 severity classes keep their proportions.
- Because the classes are heavily imbalanced (`normal` is ~67% of reports while `blocker` is <1%), **Macro-F1** is used as the primary metric instead of raw accuracy.
- `src/severity_experiment.py` establishes an initial Logistic Regression baseline (`class_weight="balanced"`).
- `src/systematic_tuning.py` runs 3-fold stratified `GridSearchCV` *only on the 8,000 training reports*, comparing:
  - Estimators: `LogisticRegression` and `LinearSVC`
  - Modalities: `text_only` vs `quality_aware` (text + all 4 structural features)
  - TF-IDF settings: `max_features` (`5000`, `10000`), `ngram_range` (`(1,1)`, `(1,2)`), `min_df` (`2`, `3`)
  - Regularization `C` (`0.5`, `1.0`, `2.0`) and `class_weight` (`None`, `"balanced"`)

### Step 5: Ensembles & Feature Ablation
- **Files**: `src/quality_ensemble_experiment.py`, `src/feature_ablation_experiment.py`
- **Ensembles**: Tests whether combining the tuned balanced `LogisticRegression` (`C=2.0`) and `LinearSVC` (`C=0.5`) improves performance using:
  - Soft `VotingClassifier` (with `CalibratedClassifierCV` to turn SVM margins into probabilities)
  - `StackingClassifier` (3-fold stratified out-of-fold `decision_function` scores fed to a Logistic Regression meta-learner)
- **Feature Ablation**: Holds the Linear SVM configuration constant (`C=0.5`, `balanced`, TF-IDF 10,000 features, 1–2 grams, `min_df=3`) and compares five feature combinations on identical 3-fold CV splits:
  1. `text_only`
  2. `text_plus_s2r`
  3. `text_plus_ob`
  4. `text_plus_eb`
  5. `text_plus_all_structural`

### Step 6: Verify Metrics & Plot Results
- **File**: `scripts/generate_result_visualizations.py`
- Before plotting anything, the script checks that all saved metric CSVs, per-class F1 scores, CV fold means/SDs, and confusion matrices match the saved held-out predictions.
- Generates 7 charts in `reports/figures/` and summarizes them in `reports/results_analysis.md`.

---

## 3. What Was Discovered

- **Class imbalance dominates**: `normal` accounts for 6,718 of 10,000 reports, whereas `blocker` has only 78. Relying on accuracy alone is misleading—the voting ensemble had the highest accuracy (`0.6765`) but lower Macro-F1 (`0.3028`) than the tuned quality-aware Linear SVM (`0.3090`).
- **Simple structural flags had minimal impact here**: On the held-out split, quality-aware Linear SVM scored `0.3090` Macro-F1 versus `0.3065` for text-only Linear SVM (`+0.0025`). Individual ablations ranged from `0.3047` (`Text + EB`) to `0.3108` (`Text + OB`), and on training CV the full structural set (`0.2651`) was slightly below text-only (`0.2661`).
- **Stacking with uncalibrated margins hurt minority classes**: The stacking meta-learner (`0.1980` Macro-F1) over-predicted rare classes when combining uncalibrated `decision_function` scores with `class_weight="balanced"`.
- **Heuristics miss natural prose**: Validating against the 50 manually reviewed reports showed that while explicit headings are easy to match, many bug reporters describe reproduction steps, actual outcomes, and expected behavior in plain prose without headings.

---

## 4. Repository Map

```text
bug_severity_project/
├── create_subset.py                 # Build 10k stratified subset from raw JDT CSV
├── validate_dataset.py              # Chunked integrity check on raw JDT CSV
├── run_pipeline.py                  # Legacy Bugzilla REST API pipeline entry point
├── requirements.txt                 # Python dependencies
├── HOW_IT_WORKS.md                  # This guide
├── README.md                        # Quickstart and results overview
├── scripts/
│   └── generate_result_visualizations.py  # Verify saved metrics and generate charts
├── src/
│   ├── config.py                    # Central paths, constants, and valid labels
│   ├── data_collection.py           # Eclipse Bugzilla REST API fetcher
│   ├── data_cleaning.py             # Schema normalization and deduplication
│   ├── feature_engineering.py       # S2R / OB / EB regex heuristics
│   ├── feature_validation.py        # Evaluate heuristics against manual labels
│   ├── modeling.py                  # Core TF-IDF pipelines, metrics, stratified split
│   ├── pipeline.py                  # End-to-end REST pipeline runner
│   ├── plotting.py                  # Basic distribution & confusion matrix plots
│   ├── severity_experiment.py       # Initial text-only vs quality-aware LR comparison
│   ├── systematic_tuning.py         # Training-only GridSearchCV for LR & Linear SVM
│   ├── quality_ensemble_experiment.py # Voting & stacking ensemble experiments
│   ├── feature_ablation_experiment.py # 5-way structural feature ablation
│   └── utils.py                     # Leakage checks, class-size guards, path helpers
├── tests/                           # 52 unit & regression tests (synthetic data, no large CSVs needed)
└── reports/
    ├── results_analysis.md          # Generated breakdown of the 7 result charts
    └── figures/                     # PNG charts comparing models, CV, and ablations
```
