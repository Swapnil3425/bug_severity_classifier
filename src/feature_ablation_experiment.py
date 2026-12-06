"""Training-only CV feature ablation for the tuned Linear SVM severity model."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import JDT_FEATURES_PATH, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED
from src.modeling import split_data
from src.severity_experiment import (
    INPUT_COLUMNS,
    STRUCTURAL_FEATURES,
    _model_metrics,
    prepare_experiment_dataframe,
)
from src.systematic_tuning import _build_pipeline
from src.utils import relative_project_path

CV_FOLDS = 3
TFIDF_CONFIG = {
    "max_features": 10000,
    "ngram_range": (1, 2),
    "min_df": 3,
}
ABLATION_CONFIGS = {
    "text_only": [],
    "text_plus_s2r": ["has_s2r"],
    "text_plus_ob": ["has_ob"],
    "text_plus_eb": ["has_eb"],
    "text_plus_all_structural": STRUCTURAL_FEATURES,
}
CV_RESULTS_PATH = PROCESSED_DIR / "severity_ablation_cv_results.csv"
METRICS_PATH = PROCESSED_DIR / "severity_ablation_test_metrics.csv"
PER_CLASS_PATH = PROCESSED_DIR / "severity_ablation_per_class_metrics.csv"
CONFUSION_PATH = PROCESSED_DIR / "severity_ablation_confusion_matrices.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "severity_ablation_predictions.csv"
CONFIG_PATH = PROCESSED_DIR / "severity_ablation_config.json"
REPORT_PATH = PROCESSED_DIR / "severity_ablation_report.md"
TUNED_PREDICTIONS_PATH = PROCESSED_DIR / "severity_tuning_predictions.csv"
TUNED_METRICS_PATH = PROCESSED_DIR / "severity_tuning_test_metrics.csv"


def _build_ablation_pipeline(structural_features, random_seed=RANDOM_SEED):
    if not structural_features:
        pipeline = _build_pipeline("linear_svm", False, random_seed)
        pipeline.set_params(
            tfidf__max_features=TFIDF_CONFIG["max_features"],
            tfidf__ngram_range=TFIDF_CONFIG["ngram_range"],
            tfidf__min_df=TFIDF_CONFIG["min_df"],
            clf__C=0.5,
            clf__class_weight="balanced",
        )
        return pipeline

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=TFIDF_CONFIG["max_features"],
                    ngram_range=TFIDF_CONFIG["ngram_range"],
                    min_df=TFIDF_CONFIG["min_df"],
                    lowercase=True,
                    strip_accents="unicode",
                ),
                "text",
            ),
            ("quality", "passthrough", list(structural_features)),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "clf",
                LinearSVC(
                    C=0.5,
                    class_weight="balanced",
                    random_state=random_seed,
                    max_iter=5000,
                ),
            ),
        ]
    )


def _ablation_input(frame, structural_features):
    if structural_features:
        return frame[["text"] + list(structural_features)]
    return frame["text"]


def _validate_test_partition(test_df):
    saved = pd.read_csv(TUNED_PREDICTIONS_PATH)
    if saved["ID"].tolist() != test_df["ID"].tolist():
        raise AssertionError(
            "Ablation test IDs do not match the preserved tuned-model test IDs."
        )
    if saved["severity_true"].astype(str).tolist() != test_df["Severity"].tolist():
        raise AssertionError("Ablation test labels differ from preserved test labels.")
    return saved


def _compare_metrics(y_true, prediction_map, labels, cv_summary):
    metric_rows = []
    per_class_rows = []
    confusion_rows = []
    for name, predictions in prediction_map.items():
        measured = _model_metrics(y_true, predictions, labels)
        cv_result = cv_summary.get(name)
        if isinstance(cv_result, dict):
            cv_mean = cv_result["mean"]
            cv_std = cv_result["std"]
        else:
            fold_scores = cv_result or []
            cv_mean = sum(fold_scores) / len(fold_scores) if fold_scores else None
            cv_std = (
                pd.Series(fold_scores).std(ddof=0) if fold_scores else None
            )
        metric_rows.append(
            {
                "model": name,
                "accuracy": measured["accuracy"],
                "macro_f1": measured["macro_f1"],
                "weighted_f1": measured["weighted_f1"],
                "cv_macro_f1_mean": cv_mean,
                "cv_macro_f1_std": cv_std,
            }
        )
        for severity, values in measured["per_class"].items():
            per_class_rows.append({"model": name, "severity": severity, **values})
        for true_index, true_label in enumerate(labels):
            for predicted_index, predicted_label in enumerate(labels):
                confusion_rows.append(
                    {
                        "model": name,
                        "severity_true": true_label,
                        "severity_predicted": predicted_label,
                        "count": measured["confusion_matrix"][true_index][predicted_index],
                    }
                )
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(per_class_rows),
        pd.DataFrame(confusion_rows),
    )


def _write_report(metrics, cv_results, config):
    lines = [
        "# Severity Feature Ablation",
        "",
        "This separate ablation compares the five predeclared text/structural feature configurations. The original Phase 4 and tuned experiment files are not modified.",
        "",
        "## Method",
        "",
        f"- Dataset rows: {config['rows']}; training rows: {config['train_rows']}; held-out rows: {config['test_rows']}.",
        f"- Split: stratified {config['test_size']} holdout, seed {config['random_seed']}; held-out IDs and labels were checked against saved tuned predictions.",
        f"- CV: {config['cv_folds']}-fold stratified CV on training data only, seed {config['cv_seed']}. The exact same fold index assignments are used for all feature configurations.",
        f"- Model: Linear SVM with C={config['model']['C']}, class_weight={config['model']['class_weight']}; TF-IDF settings: `{config['tfidf']}`.",
        "- Vectorization and feature preprocessing are part of each estimator pipeline and are fit separately within each CV training fold.",
        "- The five feature configurations were specified before test evaluation. The highest mean training-CV Macro-F1 identifies the CV-selected configuration; all five are reported on the untouched held-out partition.",
        "",
        "## Training-only cross-validation",
        "",
        "| Configuration | Features | Mean Macro-F1 | Fold SD | Fold Macro-F1 scores |",
        "|---|---|---:|---:|---|",
    ]
    for row in cv_results.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | `{row['features']}` | {row['cv_macro_f1_mean']:.4f} "
            f"| {row['cv_macro_f1_std']:.4f} | `{row['fold_scores']}` |"
        )
    lines.extend(
        [
            "",
            "## Held-out results",
            "",
            "| Configuration | Accuracy | Macro-F1 | Weighted-F1 | CV Macro-F1 ± SD |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics.to_dict(orient="records"):
        cv_value = (
            f"{row['cv_macro_f1_mean']:.4f} ± {row['cv_macro_f1_std']:.4f}"
            if pd.notna(row["cv_macro_f1_mean"])
            else "not recomputed"
        )
        lines.append(
            f"| {row['model']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} "
            f"| {row['weighted_f1']:.4f} | {cv_value} |"
        )
    text_only = metrics.loc[metrics["model"] == "text_only", "macro_f1"].iloc[0]
    quality_aware = metrics.loc[
        metrics["model"] == "text_plus_all_structural", "macro_f1"
    ].iloc[0]
    delta = quality_aware - text_only
    lines.extend(
        [
            "",
            f"Full structural features versus text-only held-out Macro-F1 delta: {delta:+.4f}. "
            "This single test split is descriptive and was not used to select features.",
            "",
            "Per-class precision, recall, F1, and support are in `severity_ablation_per_class_metrics.csv`; confusion matrices are in `severity_ablation_confusion_matrices.csv` with true-label rows and predicted-label columns.",
            "",
            "## Limitations",
            "",
            "The completeness indicators are heuristic and manually validated only on a preliminary sample. One fixed split and three CV folds do not demonstrate external generalization. The feature configurations and SVM settings are limited to this planned ablation, not a broader hyperparameter re-search.",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_feature_ablation_experiment(
    input_path=JDT_FEATURES_PATH,
    seed=RANDOM_SEED,
    test_size=0.2,
    folds=CV_FOLDS,
    n_jobs=1,
):
    if n_jobs != 1:
        raise ValueError("This bounded-memory ablation currently requires n_jobs=1.")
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
    saved_tuned = _validate_test_partition(test_df)
    labels = sorted(prepared["Severity"].unique().tolist())
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv_splits = list(splitter.split(train_df, train_df["Severity"]))
    for fold_index, (fit_indices, validation_indices) in enumerate(cv_splits):
        train_labels = set(train_df.iloc[fit_indices]["Severity"])
        validation_labels = set(train_df.iloc[validation_indices]["Severity"])
        if train_labels != set(labels) or validation_labels != set(labels):
            raise ValueError(
                f"Stratified CV fold {fold_index + 1} does not contain all severity classes."
            )

    cv_rows = []
    cv_scores = {}
    for model_name, selected_features in ABLATION_CONFIGS.items():
        estimator = _build_ablation_pipeline(selected_features, random_seed=seed)
        scores = cross_val_score(
            estimator,
            _ablation_input(train_df, selected_features),
            train_df["Severity"],
            cv=cv_splits,
            scoring="f1_macro",
            n_jobs=n_jobs,
            error_score="raise",
        )
        cv_scores[model_name] = [float(score) for score in scores]
        cv_rows.append(
            {
                "model": model_name,
                "features": json.dumps(["text"] + selected_features),
                "cv_macro_f1_mean": float(scores.mean()),
                "cv_macro_f1_std": float(scores.std(ddof=0)),
                "fold_scores": json.dumps([float(score) for score in scores]),
            }
        )

    prediction_map = {
        "tuned_text_only_linear_svm": saved_tuned[
            "text_only_linear_svm_pred"
        ].astype(str).tolist(),
        "tuned_quality_aware_linear_svm": saved_tuned[
            "quality_aware_linear_svm_pred"
        ].astype(str).tolist(),
    }
    fitted_models = {}
    for model_name, selected_features in ABLATION_CONFIGS.items():
        model = _build_ablation_pipeline(selected_features, random_seed=seed)
        model.fit(
            _ablation_input(train_df, selected_features),
            train_df["Severity"],
        )
        fitted_models[model_name] = model
        prediction_map[model_name] = model.predict(
            _ablation_input(test_df, selected_features)
        ).tolist()

    cv_score_map = {model_name: values for model_name, values in cv_scores.items()}
    tuned_cv = pd.read_csv(TUNED_METRICS_PATH).set_index("model")
    for name in ("text_only_linear_svm", "quality_aware_linear_svm"):
        cv_score_map[f"tuned_{name}"] = {
            "mean": float(tuned_cv.loc[name, "cv_macro_f1_mean"]),
            "std": float(tuned_cv.loc[name, "cv_macro_f1_std"]),
        }
    metrics, per_class, confusion = _compare_metrics(
        test_df["Severity"].tolist(),
        prediction_map,
        labels,
        cv_score_map,
    )
    cv_frame = pd.DataFrame(cv_rows)
    config = {
        "dataset": relative_project_path(input_path),
        "rows": int(len(prepared)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "random_seed": int(seed),
        "test_size": float(test_size),
        "held_out_ids_match_tuned_predictions": True,
        "cv_folds": int(folds),
        "cv_seed": int(seed),
        "cv_method": "StratifiedKFold(shuffle=True), same materialized folds across all five configurations",
        "n_jobs": int(n_jobs),
        "tfidf": {
            **TFIDF_CONFIG,
            "ngram_range": list(TFIDF_CONFIG["ngram_range"]),
        },
        "model": {
            "name": "LinearSVC",
            "C": 0.5,
            "class_weight": "balanced",
            "max_iter": 5000,
        },
        "configurations": {
            name: ["text"] + features
            for name, features in ABLATION_CONFIGS.items()
        },
        "selected_by_training_cv_macro_f1": max(
            cv_rows, key=lambda row: row["cv_macro_f1_mean"]
        )["model"],
        "held_out_test_used_for_selection": False,
        "classes": labels,
        "train_class_counts": train_df["Severity"].value_counts().to_dict(),
        "test_class_counts": test_df["Severity"].value_counts().to_dict(),
    }

    predictions = pd.DataFrame(
        {
            "ID": test_df["ID"].tolist(),
            "severity_true": test_df["Severity"].tolist(),
            **{f"{name}_pred": values for name, values in prediction_map.items()},
        }
    )
    if predictions["ID"].tolist() != saved_tuned["ID"].tolist():
        raise AssertionError("Ablation prediction rows are not in the preserved ID order.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    per_class.to_csv(PER_CLASS_PATH, index=False, encoding="utf-8-sig")
    confusion.to_csv(CONFUSION_PATH, index=False, encoding="utf-8-sig")
    predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    cv_frame.to_csv(CV_RESULTS_PATH, index=False, encoding="utf-8-sig")
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(metrics, cv_frame, config)
    for name, model in fitted_models.items():
        joblib.dump(model, MODELS_DIR / f"phase4_ablation_{name}.joblib")

    print("Training-only CV results:")
    print(cv_frame.to_string(index=False))
    print("Held-out results:")
    print(metrics.to_string(index=False))
    print("Training-CV selected feature configuration:", config["selected_by_training_cv_macro_f1"])
    print("Saved ablation artifacts under:", PROCESSED_DIR)
    return {
        "metrics": metrics,
        "per_class": per_class,
        "confusion": confusion,
        "predictions": predictions,
        "cv_results": cv_frame,
        "config": config,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the fixed five-configuration feature ablation."
    )
    parser.add_argument("--input", type=Path, default=JDT_FEATURES_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=CV_FOLDS)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    run_feature_ablation_experiment(
        input_path=args.input,
        seed=args.seed,
        test_size=args.test_size,
        folds=args.folds,
        n_jobs=args.n_jobs,
    )
