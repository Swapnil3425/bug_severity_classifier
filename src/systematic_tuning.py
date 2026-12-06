import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import JDT_FEATURES_PATH, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED
from src.modeling import build_quality_pipeline, build_text_baseline_pipeline, split_data
from src.severity_experiment import (
    INPUT_COLUMNS,
    STRUCTURAL_FEATURES,
    _model_metrics,
    prepare_experiment_dataframe,
)
from src.utils import relative_project_path

CV_FOLDS = 3
TFIDF_CONFIGS = [
    {"max_features": 5000, "ngram_range": (1, 1), "min_df": 2},
    {"max_features": 5000, "ngram_range": (1, 2), "min_df": 2},
    {"max_features": 10000, "ngram_range": (1, 2), "min_df": 3},
]
CLASS_WEIGHT_OPTIONS = [None, "balanced"]
C_OPTIONS = [0.5, 1.0, 2.0]
METRICS_PATH = PROCESSED_DIR / "severity_tuning_test_metrics.csv"
PER_CLASS_PATH = PROCESSED_DIR / "severity_tuning_per_class_metrics.csv"
CONFUSION_PATH = PROCESSED_DIR / "severity_tuning_confusion_matrices.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "severity_tuning_predictions.csv"
CV_RESULTS_PATH = PROCESSED_DIR / "severity_tuning_cv_results.csv"
CLASS_WEIGHT_PATH = PROCESSED_DIR / "severity_tuning_class_weight_comparison.csv"
CONFIG_PATH = PROCESSED_DIR / "severity_tuning_config.json"
REPORT_PATH = PROCESSED_DIR / "severity_tuning_report.md"
TEXT_LR_PATH = MODELS_DIR / "phase4_tuned_lr_text.joblib"
TEXT_SVM_PATH = MODELS_DIR / "phase4_tuned_svm_text.joblib"
QUALITY_LR_PATH = MODELS_DIR / "phase4_tuned_lr_quality.joblib"
QUALITY_SVM_PATH = MODELS_DIR / "phase4_tuned_svm_quality.joblib"


def _build_pipeline(model_type, quality_aware, random_seed):
    if model_type == "logistic_regression":
        if quality_aware:
            return build_quality_pipeline(
                random_seed=random_seed,
                quality_cols=STRUCTURAL_FEATURES,
            )
        return build_text_baseline_pipeline(random_seed=random_seed)
    if model_type != "linear_svm":
        raise ValueError(f"Unknown model type: {model_type}")

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        lowercase=True,
        strip_accents="unicode",
    )
    if quality_aware:
        preprocessor = ColumnTransformer(
            transformers=[
                ("text", vectorizer, "text"),
                ("quality", "passthrough", STRUCTURAL_FEATURES),
            ],
            remainder="drop",
        )
        features = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("clf", LinearSVC(random_state=random_seed, max_iter=5000)),
            ]
        )
    else:
        features = Pipeline(
            [
                ("tfidf", vectorizer),
                ("clf", LinearSVC(random_state=random_seed, max_iter=5000)),
            ]
        )
    return features


def _parameter_grid(model_type, quality_aware):
    if quality_aware:
        tfidf_prefix = "preprocessor__text__"
    else:
        tfidf_prefix = "tfidf__"
    return [
        {
            tfidf_prefix + "max_features": [config["max_features"]],
            tfidf_prefix + "ngram_range": [config["ngram_range"]],
            tfidf_prefix + "min_df": [config["min_df"]],
            "clf__class_weight": CLASS_WEIGHT_OPTIONS,
            "clf__C": C_OPTIONS,
        }
        for config in TFIDF_CONFIGS
    ]


def _pipeline_input(prepared, quality_aware):
    if quality_aware:
        return prepared[["text"] + STRUCTURAL_FEATURES]
    return prepared["text"]


def _fold_assignment(train_df, folds, seed):
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    y = train_df["Severity"]
    too_small = y.value_counts()[y.value_counts() < folds]
    if not too_small.empty:
        raise ValueError(
            f"Stratified {folds}-fold CV requires at least {folds} training rows per class: "
            f"{too_small.to_dict()}"
        )
    return list(splitter.split(train_df, y))


def _search_configurations(train_df, cv_splits, random_seed, n_jobs=-1):
    searches = {}
    cv_frames = []
    model_types = ["logistic_regression", "linear_svm"]
    for quality_aware in (False, True):
        modality = "quality_aware" if quality_aware else "text_only"
        X_train = _pipeline_input(train_df, quality_aware)
        y_train = train_df["Severity"]
        for model_type in model_types:
            estimator = _build_pipeline(model_type, quality_aware, random_seed)
            search = GridSearchCV(
                estimator=estimator,
                param_grid=_parameter_grid(model_type, quality_aware),
                scoring="f1_macro",
                cv=cv_splits,
                refit=True,
                n_jobs=n_jobs,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            key = (modality, model_type)
            searches[key] = search

            results = pd.DataFrame(search.cv_results_)
            params = pd.json_normalize(results["params"])
            results = pd.concat(
                [
                    results[["mean_test_score", "std_test_score", "rank_test_score"]].reset_index(drop=True),
                    params.reset_index(drop=True),
                ],
                axis=1,
            )
            results.insert(0, "model_type", model_type)
            results.insert(0, "modality", modality)
            for fold_index in range(len(cv_splits)):
                results[f"fold_{fold_index + 1}_macro_f1"] = search.cv_results_[
                    f"split{fold_index}_test_score"
                ]
            cv_frames.append(results)
            print(
                f"CV best {modality} / {model_type}: "
                f"Macro-F1={search.best_score_:.4f} +/- "
                f"{search.cv_results_['std_test_score'][search.best_index_]:.4f}; "
                f"params={search.best_params_}"
            )
    return searches, pd.concat(cv_frames, ignore_index=True)


def _cross_validation_summary(searches, cv_splits):
    rows = []
    fold_scores = {}
    for (modality, model_type), search in searches.items():
        results = search.cv_results_
        best_index = search.best_index_
        scores = [float(results[f"split{fold}_test_score"][best_index]) for fold in range(len(cv_splits))]
        fold_scores[(modality, model_type)] = scores
        rows.append(
            {
                "modality": modality,
                "model_type": model_type,
                "mean_macro_f1": float(results["mean_test_score"][best_index]),
                "std_macro_f1": float(results["std_test_score"][best_index]),
                "fold_macro_f1": scores,
                "best_params": search.best_params_,
            }
        )
    return rows, fold_scores


def _paired_quality_deltas(fold_scores):
    rows = []
    for model_type in ("logistic_regression", "linear_svm"):
        text = fold_scores[("text_only", model_type)]
        quality = fold_scores[("quality_aware", model_type)]
        deltas = [quality_score - text_score for text_score, quality_score in zip(text, quality)]
        rows.append(
            {
                "model_type": model_type,
                "fold_deltas_quality_minus_text": deltas,
                "folds_quality_better": sum(delta > 0 for delta in deltas),
                "folds_equal": sum(delta == 0 for delta in deltas),
                "folds_text_better": sum(delta < 0 for delta in deltas),
                "mean_fold_delta": sum(deltas) / len(deltas),
            }
        )
    return rows


def _class_weight_comparison(cv_results):
    weight_column = "clf__class_weight"
    if weight_column not in cv_results.columns:
        raise ValueError("CV results do not include the class-weight parameter.")
    summary = (
        cv_results.assign(
            class_weight=cv_results[weight_column].map(
                lambda value: "balanced" if value == "balanced" else "none"
            )
        )
        .groupby(["modality", "model_type", "class_weight"], as_index=False)
        .agg(best_mean_macro_f1=("mean_test_score", "max"))
    )
    return summary


def _write_report(
    overall,
    per_class,
    config,
    cv_summary,
    paired_deltas,
    class_weight_summary,
    output_path=REPORT_PATH,
):
    lines = [
        "# Systematic Severity-Model Tuning",
        "",
        "Original Phase 4 results and model files were preserved. The fixed test partition was reconstructed from the original seed and stratified split, and was not used for model selection. All GridSearchCV fits—including TF-IDF vectorization—used only the original training partition and stratified CV folds.",
        "",
        "Macro-F1 was the tuning objective. The evaluated model families are TF-IDF + Logistic Regression and TF-IDF + Linear SVM, for text-only and text-plus-structural-feature inputs. Class weights were compared as `None` and `balanced`; no severity classes were removed or merged.",
        "",
        "## Protocol",
        "",
        f"- Rows: {config['rows']}; train: {config['train_rows']}; held-out test: {config['test_rows']}",
        f"- Seed: {config['random_seed']}; holdout fraction: {config['test_size']}; CV: {config['cv_folds']}-fold stratified",
        f"- TF-IDF settings tested: {config['tfidf_configs']}",
        f"- C values tested: {config['c_options']}; class weights: {config['class_weight_options']}",
        f"- Full grid fits: {config['cv_fit_count']}; `n_jobs={config['n_jobs']}`",
        "- TF-IDF was fitted within each training fold during CV and refit on the full training partition for final evaluation. The held-out test set did not inform tuning.",
        "",
        "## Best training-only CV configurations",
        "",
        "| Modality | Model | Mean CV Macro-F1 | Fold SD | Best parameters |",
        "|---|---|---:|---:|---|",
    ]
    for row in cv_summary:
        lines.append(
            f"| {row['modality']} | {row['model_type']} | {row['mean_macro_f1']:.4f} "
            f"| {row['std_macro_f1']:.4f} | `{row['best_params']}` |"
        )
    lines.extend(
        [
            "",
            "## Class-weight strategy comparison (training CV)",
            "",
            "For each estimator and input modality, this reports the best CV Macro-F1 among configurations using the stated weight strategy, allowing C and TF-IDF settings to vary within the searched grid.",
            "",
            "| Modality | Model | Class weight | Best mean CV Macro-F1 |",
            "|---|---|---|---:|",
        ]
    )
    for row in class_weight_summary.to_dict(orient="records"):
        lines.append(
            f"| {row['modality']} | {row['model_type']} | {row['class_weight']} "
            f"| {row['best_mean_macro_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Held-out test metrics",
            "",
            "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in overall.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | {row['weighted_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The held-out test set was evaluated after choosing each configuration using training-only CV. Its results are comparisons, not tuning targets.",
            "",
            "The original Phase 4 metrics and models remain preserved. The original quality-aware score is historical and used the earlier structural-feature values; do not treat its direct comparison with the tuned quality-aware models as a controlled comparison of model settings alone.",
            "",
            "## Structural-feature paired CV comparison",
            "",
            "| Estimator | Quality better folds | Equal folds | Text better folds | Mean fold delta (quality - text) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in paired_deltas:
        lines.append(
            f"| {row['model_type']} | {row['folds_quality_better']} | {row['folds_equal']} "
            f"| {row['folds_text_better']} | {row['mean_fold_delta']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The paired CV deltas compare the best CV-selected configuration for each input modality within each estimator family; they are not independently held-out folds.",
            "",
            "Structural-feature gains are not consistent: on held-out test Macro-F1, quality-aware Logistic Regression is below its text-only counterpart, while quality-aware Linear SVM is only slightly above it. Across paired CV folds the quality-aware configuration wins two of three folds for each estimator, but the mean Linear SVM delta is slightly negative. This is not evidence of a reliable general improvement from the structural features.",
            "",
            "## Per-class held-out metrics",
            "",
            "| Model | Severity | Precision | Recall | F1 | Support |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in per_class.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | {row['severity']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1_score']:.4f} | {row['support']} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrices are saved in `severity_tuning_confusion_matrices.csv` (true-label rows and predicted-label columns).",
            "",
            "## Limitations",
            "",
            "The manually reviewed structural-feature labels are preliminary, and the dataset's structural indicators remain heuristic. A three-fold CV and one fixed holdout do not establish external generalization. Grid search selected configurations using training folds; no test-set results informed that selection.",
            "",
        ]
    )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def run_systematic_tuning(
    input_path=JDT_FEATURES_PATH,
    seed=RANDOM_SEED,
    test_size=0.2,
    folds=CV_FOLDS,
    n_jobs=1,
):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {input_path}")
    df = pd.read_csv(input_path, usecols=INPUT_COLUMNS)
    prepared = prepare_experiment_dataframe(df)
    train_df, test_df = split_data(
        prepared,
        target_col="Severity",
        test_size=test_size,
        random_seed=seed,
    )
    train_counts = train_df["Severity"].value_counts()
    if (train_counts < folds).any():
        raise ValueError(
            f"Stratified {folds}-fold CV is unsupported for training classes: "
            f"{train_counts[train_counts < folds].to_dict()}"
        )
    if test_df["ID"].duplicated().any() or set(train_df["ID"]) & set(test_df["ID"]):
        raise AssertionError("The original train/test split is not disjoint and unique.")

    cv_splits = _fold_assignment(train_df, folds, seed)
    searches, cv_results = _search_configurations(train_df, cv_splits, seed, n_jobs=n_jobs)
    cv_summary, fold_scores = _cross_validation_summary(searches, cv_splits)
    paired_deltas = _paired_quality_deltas(fold_scores)
    class_weight_summary = _class_weight_comparison(cv_results)

    labels = sorted(prepared["Severity"].unique().tolist())
    prediction_frame = pd.DataFrame(
        {
            "ID": test_df["ID"].tolist(),
            "severity_true": test_df["Severity"].tolist(),
        }
    )
    metric_rows = []
    per_class_rows = []
    confusion_rows = []
    final_models = {}
    for (modality, model_type), search in searches.items():
        quality_aware = modality == "quality_aware"
        X_test = _pipeline_input(test_df, quality_aware)
        predictions = search.best_estimator_.predict(X_test)
        model_name = f"{modality}_{model_type}"
        metrics = _model_metrics(test_df["Severity"], predictions, labels)
        final_models[model_name] = search.best_estimator_
        prediction_frame[model_name + "_pred"] = predictions
        metric_rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "cv_macro_f1_mean": search.best_score_,
                "cv_macro_f1_std": search.cv_results_["std_test_score"][search.best_index_],
            }
        )
        for label, values in metrics["per_class"].items():
            per_class_rows.append({"model": model_name, "severity": label, **values})
        for true_index, true_label in enumerate(labels):
            for pred_index, pred_label in enumerate(labels):
                confusion_rows.append(
                    {
                        "model": model_name,
                        "severity_true": true_label,
                        "severity_predicted": pred_label,
                        "count": metrics["confusion_matrix"][true_index][pred_index],
                    }
                )

    original_predictions = pd.read_csv(
        PROCESSED_DIR / "severity_model_predictions.csv"
    )
    if original_predictions["ID"].tolist() != prediction_frame["ID"].tolist():
        raise AssertionError(
            "Reconstructed held-out IDs do not match the preserved original Phase 4 predictions."
        )
    original_metrics = pd.read_csv(PROCESSED_DIR / "severity_model_metrics.csv")
    legacy_map = {
        "text_baseline": "original_phase4_text_baseline",
        "quality_aware": "original_phase4_quality_aware",
        "majority_class_baseline": "original_phase4_majority_baseline",
    }
    for row in original_metrics.to_dict(orient="records"):
        metric_rows.append(
            {
                "model": legacy_map[row["model"]],
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
                "weighted_f1": row["weighted_f1"],
                "cv_macro_f1_mean": None,
                "cv_macro_f1_std": None,
            }
        )
    overall = pd.DataFrame(metric_rows)
    per_class = pd.DataFrame(per_class_rows)
    confusion = pd.DataFrame(confusion_rows)
    cv_results.insert(0, "cv_folds", folds)
    cv_results.insert(0, "cv_seed", seed)

    cv_fit_count = sum(len(search.cv_results_["params"]) * folds for search in searches.values())
    config = {
        "dataset": relative_project_path(input_path),
        "rows": int(len(prepared)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "random_seed": int(seed),
        "test_size": float(test_size),
        "split_method": "same Stratified train_test_split protocol as original Phase 4",
        "test_ids_match_preserved_phase4_predictions": True,
        "cv_folds": int(folds),
        "cv_method": "StratifiedKFold(shuffle=True)",
        "cv_seed": int(seed),
        "cv_fit_count": int(cv_fit_count),
        "n_jobs": int(n_jobs),
        "grid_search_cv_only_on_training_partition": True,
        "tfidf_configs": [
            {
                "max_features": item["max_features"],
                "ngram_range": list(item["ngram_range"]),
                "min_df": item["min_df"],
            }
            for item in TFIDF_CONFIGS
        ],
        "c_options": C_OPTIONS,
        "class_weight_options": CLASS_WEIGHT_OPTIONS,
        "classes": labels,
        "train_class_counts": train_df["Severity"].value_counts().to_dict(),
        "test_class_counts": test_df["Severity"].value_counts().to_dict(),
        "tuning_data": "original training partition only",
        "tfidf_fit_scope": "each training CV fold; refit on all original training rows",
        "primary_metric": "macro_f1",
        "original_phase4_artifacts_preserved": True,
        "structural_features_preliminary_manual_validation": True,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    per_class.to_csv(PER_CLASS_PATH, index=False, encoding="utf-8-sig")
    confusion.to_csv(CONFUSION_PATH, index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    cv_results.to_csv(CV_RESULTS_PATH, index=False, encoding="utf-8-sig")
    class_weight_summary.to_csv(CLASS_WEIGHT_PATH, index=False, encoding="utf-8-sig")
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(
        overall,
        per_class,
        config,
        cv_summary,
        paired_deltas,
        class_weight_summary,
    )
    model_paths = {
        ("text_only", "logistic_regression"): TEXT_LR_PATH,
        ("text_only", "linear_svm"): TEXT_SVM_PATH,
        ("quality_aware", "logistic_regression"): QUALITY_LR_PATH,
        ("quality_aware", "linear_svm"): QUALITY_SVM_PATH,
    }
    for key, search in searches.items():
        joblib.dump(search.best_estimator_, model_paths[key])

    print("Best CV configurations and variability:")
    for item in cv_summary:
        print(item)
    print("Paired structural-feature CV deltas:", paired_deltas)
    print("Held-out metrics:")
    print(overall.to_string(index=False))
    print("Saved tuning results under:", PROCESSED_DIR)
    return {
        "overall": overall,
        "per_class": per_class,
        "confusion": confusion,
        "predictions": prediction_frame,
        "cv_results": cv_results,
        "cv_summary": cv_summary,
        "paired_deltas": paired_deltas,
        "config": config,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tune severity models using training-only stratified CV.")
    parser.add_argument("--input", type=Path, default=JDT_FEATURES_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=CV_FOLDS)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    run_systematic_tuning(
        input_path=args.input,
        seed=args.seed,
        test_size=args.test_size,
        folds=args.folds,
        n_jobs=args.n_jobs,
    )
