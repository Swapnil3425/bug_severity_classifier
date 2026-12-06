"""Training-only CV experiments for quality-aware severity ensembles."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import JDT_FEATURES_PATH, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED
from src.severity_experiment import (
    INPUT_COLUMNS,
    STRUCTURAL_FEATURES,
    _model_metrics,
    prepare_experiment_dataframe,
)
from src.modeling import split_data
from src.systematic_tuning import _build_pipeline
from src.utils import relative_project_path

CV_FOLDS = 3
BASE_TFIDF_CONFIG = {
    "max_features": 10000,
    "ngram_range": (1, 2),
    "min_df": 3,
}
VOTING_WEIGHT_OPTIONS = [[1, 1], [2, 1], [1, 2]]
STACKING_META_C_OPTIONS = [0.1, 1.0, 10.0]
ENSEMBLE_CV_RESULTS_PATH = PROCESSED_DIR / "severity_ensemble_cv_results.csv"
ENSEMBLE_METRICS_PATH = PROCESSED_DIR / "severity_ensemble_test_metrics.csv"
ENSEMBLE_PER_CLASS_PATH = PROCESSED_DIR / "severity_ensemble_per_class_metrics.csv"
ENSEMBLE_CONFUSION_PATH = PROCESSED_DIR / "severity_ensemble_confusion_matrices.csv"
ENSEMBLE_PREDICTIONS_PATH = PROCESSED_DIR / "severity_ensemble_predictions.csv"
ENSEMBLE_CONFIG_PATH = PROCESSED_DIR / "severity_ensemble_config.json"
ENSEMBLE_REPORT_PATH = PROCESSED_DIR / "severity_ensemble_report.md"
VOTING_MODEL_PATH = MODELS_DIR / "phase4_quality_voting_ensemble.joblib"
STACKING_MODEL_PATH = MODELS_DIR / "phase4_quality_stacking_ensemble.joblib"
TUNED_PREDICTIONS_PATH = PROCESSED_DIR / "severity_tuning_predictions.csv"
TUNED_METRICS_PATH = PROCESSED_DIR / "severity_tuning_test_metrics.csv"


def _build_quality_ensemble(
    ensemble_type,
    random_seed=RANDOM_SEED,
    voting_weights=None,
    meta_c=1.0,
    stacking_folds=CV_FOLDS,
    tfidf_config=None,
):
    """Build raw-DataFrame ensembles with preprocessing inside each base model."""
    tfidf_config = tfidf_config or BASE_TFIDF_CONFIG
    lr = _build_pipeline("logistic_regression", True, random_seed)
    svm = _build_pipeline("linear_svm", True, random_seed)

    shared_tfidf_params = {
        "preprocessor__text__max_features": tfidf_config["max_features"],
        "preprocessor__text__ngram_range": tfidf_config["ngram_range"],
        "preprocessor__text__min_df": tfidf_config["min_df"],
    }
    lr.set_params(
        **shared_tfidf_params,
        clf__C=2.0,
        clf__class_weight="balanced",
    )
    svm.set_params(
        **shared_tfidf_params,
        clf__C=0.5,
        clf__class_weight="balanced",
    )

    if ensemble_type == "voting":
        calibrated_svm = CalibratedClassifierCV(
            estimator=svm,
            method="sigmoid",
            cv=StratifiedKFold(
                n_splits=stacking_folds,
                shuffle=True,
                random_state=random_seed,
            ),
            n_jobs=1,
        )
        return VotingClassifier(
            estimators=[("lr", lr), ("svm", calibrated_svm)],
            voting="soft",
            weights=voting_weights or [1, 1],
            n_jobs=1,
        )
    if ensemble_type == "stacking":
        return StackingClassifier(
            estimators=[("lr", lr), ("svm", svm)],
            final_estimator=LogisticRegression(
                C=meta_c,
                class_weight="balanced",
                max_iter=5000,
                random_state=random_seed,
                solver="lbfgs",
            ),
            cv=StratifiedKFold(
                n_splits=stacking_folds,
                shuffle=True,
                random_state=random_seed,
            ),
            stack_method="decision_function",
            passthrough=False,
            n_jobs=1,
        )
    raise ValueError(f"Unknown ensemble type: {ensemble_type}")


def _ensemble_search_spaces():
    return {
        "voting": {"weights": VOTING_WEIGHT_OPTIONS},
        "stacking": {"final_estimator__C": STACKING_META_C_OPTIONS},
    }


def _metrics_rows(y_true, predictions, labels, cv_mean, cv_std):
    rows = []
    per_class_rows = []
    confusion_rows = []
    for model_name, y_pred in predictions.items():
        metrics = _model_metrics(y_true, y_pred, labels)
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "cv_macro_f1_mean": cv_mean.get(model_name),
                "cv_macro_f1_std": cv_std.get(model_name),
            }
        )
        for severity, values in metrics["per_class"].items():
            per_class_rows.append(
                {"model": model_name, "severity": severity, **values}
            )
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
    return (
        pd.DataFrame(rows),
        pd.DataFrame(per_class_rows),
        pd.DataFrame(confusion_rows),
    )


def _load_tuned_svm_comparators(test_df):
    saved = pd.read_csv(TUNED_PREDICTIONS_PATH)
    tuned_metrics = pd.read_csv(TUNED_METRICS_PATH).set_index("model")
    expected_ids = test_df["ID"].tolist()
    if saved["ID"].tolist() != expected_ids:
        raise AssertionError(
            "Tuned-model held-out IDs do not match the ensemble experiment split."
        )
    if saved["severity_true"].astype(str).tolist() != test_df["Severity"].tolist():
        raise AssertionError("Saved tuned-model test labels do not match the dataset.")
    predictions = {
        "tuned_text_only_linear_svm": saved[
            "text_only_linear_svm_pred"
        ].astype(str).tolist(),
        "tuned_quality_aware_linear_svm": saved[
            "quality_aware_linear_svm_pred"
        ].astype(str).tolist(),
    }
    cv_mean = {
        "tuned_text_only_linear_svm": float(
            tuned_metrics.loc["text_only_linear_svm", "cv_macro_f1_mean"]
        ),
        "tuned_quality_aware_linear_svm": float(
            tuned_metrics.loc["quality_aware_linear_svm", "cv_macro_f1_mean"]
        ),
    }
    cv_std = {
        "tuned_text_only_linear_svm": float(
            tuned_metrics.loc["text_only_linear_svm", "cv_macro_f1_std"]
        ),
        "tuned_quality_aware_linear_svm": float(
            tuned_metrics.loc["quality_aware_linear_svm", "cv_macro_f1_std"]
        ),
    }
    return predictions, cv_mean, cv_std


def _write_report(overall, cv_results, config, output_path=ENSEMBLE_REPORT_PATH):
    lines = [
        "# Quality-Aware Severity Ensemble Experiment",
        "",
        "This is a separate experiment. Existing Phase 4 and tuning outputs/models were not overwritten. The voting and stacking ensembles use the same stratified held-out reports as the previously tuned models.",
        "",
        "## Protocol",
        "",
        f"- Rows: {config['rows']}; training: {config['train_rows']}; held-out test: {config['test_rows']}",
        f"- Split seed: {config['random_seed']}; test fraction: {config['test_size']}; outer CV: {config['cv_folds']}-fold stratified",
        f"- Base classifiers: balanced Logistic Regression (`C=2`) and balanced Linear SVM (`C=0.5`), each using TF-IDF plus S2R, OB, EB, and completeness score.",
        f"- TF-IDF settings: {config['tfidf_config']}; all preprocessing is fit within the corresponding CV training fold.",
        "- Voting uses soft class probabilities; the Linear SVM probabilities are sigmoid-calibrated with stratified CV inside each outer training fold. Voting weights were selected by training-only Macro-F1 CV.",
        "- Stacking uses three-fold stratified out-of-fold decision scores to train its Logistic Regression meta-learner. Base pipelines, including TF-IDF, are refit independently within each OOF training fold.",
        "- The held-out test set was used only for final evaluation and comparison, not configuration selection.",
        "",
        "## Training-only cross-validation",
        "",
        "| Ensemble | Selected configuration | Mean Macro-F1 | Fold SD | Fold Macro-F1 scores |",
        "|---|---|---:|---:|---|",
    ]
    for row in cv_results.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | `{row['best_params']}` | "
            f"{row['cv_macro_f1_mean']:.4f} | {row['cv_macro_f1_std']:.4f} | "
            f"{row['fold_scores']} |"
        )
    lines.extend(
        [
            "",
            "## Held-out comparison",
            "",
            "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in overall.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['weighted_f1']:.4f} |"
        )
    top = overall.sort_values("macro_f1", ascending=False).iloc[0]
    tuned_svm_best = overall[
        overall["model"].isin(
            ["tuned_text_only_linear_svm", "tuned_quality_aware_linear_svm"]
        )
    ]["macro_f1"].max()
    best_ensemble = overall[
        overall["model"].isin(
            [
                "quality_aware_voting_ensemble",
                "quality_aware_stacking_ensemble",
            ]
        )
    ]["macro_f1"].max()
    ensemble_comparison = (
        "At least one ensemble exceeded the best tuned Linear SVM comparator on this held-out split."
        if best_ensemble > tuned_svm_best
        else "Neither ensemble exceeded the best tuned Linear SVM comparator on this held-out split."
    )
    lines.extend(
        [
            "",
            f"Highest held-out Macro-F1 in this comparison: `{top['model']}` "
            f"({top['macro_f1']:.4f}). This is a single held-out split and does not establish generalization.",
            ensemble_comparison,
            "",
            "Per-class metrics and confusion matrices are saved in separate CSV files.",
            "",
            "## Limitations",
            "",
            "The structural completeness indicators are heuristic and their manual validation labels are preliminary. The ensemble CV compares only the listed voting weights and stacking meta-learner C values; base-classifier configurations reuse the previously CV-selected settings rather than being retuned in this experiment. The fixed holdout is not evidence of external generalization.",
            "",
        ]
    )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def run_quality_ensemble_experiment(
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
    labels = sorted(prepared["Severity"].unique().tolist())
    if set(train_df["Severity"]) != set(labels) or set(test_df["Severity"]) != set(labels):
        raise ValueError("Every severity class must appear in both stratified partitions.")
    if train_df["ID"].duplicated().any() or test_df["ID"].duplicated().any():
        raise AssertionError("Train/test data contains duplicate bug IDs.")
    if set(train_df["ID"]) & set(test_df["ID"]):
        raise AssertionError("Train/test bug IDs overlap.")

    tuned_saved = pd.read_csv(TUNED_PREDICTIONS_PATH)
    if tuned_saved["ID"].tolist() != test_df["ID"].tolist():
        raise AssertionError(
            "Reconstructed held-out IDs do not match preserved tuned-model predictions."
        )
    if tuned_saved["severity_true"].astype(str).tolist() != test_df["Severity"].tolist():
        raise AssertionError("Tuned-model true labels differ from the feature dataset.")

    cv_splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv_splits = list(cv_splitter.split(train_df, train_df["Severity"]))
    fold_minimum = min(
        train_df.iloc[train_index]["Severity"].value_counts().min()
        for train_index, _ in cv_splits
    )
    if fold_minimum < 2:
        raise ValueError("Every outer CV training fold must contain every severity class.")
    stacking_minimum = min(train_df["Severity"].value_counts())
    if stacking_minimum < folds:
        raise ValueError(
            f"Stacking's {folds}-fold out-of-fold generation needs at least "
            f"{folds} training rows per class; counts: "
            f"{train_df['Severity'].value_counts().to_dict()}"
        )

    x_train = train_df[["text"] + STRUCTURAL_FEATURES]
    y_train = train_df["Severity"]
    x_test = test_df[["text"] + STRUCTURAL_FEATURES]
    y_test = test_df["Severity"]
    search_results = []
    fitted_searches = {}
    for ensemble_type, parameter_grid in _ensemble_search_spaces().items():
        estimator = _build_quality_ensemble(
            ensemble_type,
            random_seed=seed,
            stacking_folds=folds,
        )
        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=cv_splits,
            refit=True,
            n_jobs=n_jobs,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        fitted_searches[ensemble_type] = search
        scores = [
            float(search.cv_results_[f"split{index}_test_score"][search.best_index_])
            for index in range(folds)
        ]
        model_name = f"quality_aware_{ensemble_type}_ensemble"
        search_results.append(
            {
                "model": model_name,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "cv_macro_f1_mean": float(search.best_score_),
                "cv_macro_f1_std": float(
                    search.cv_results_["std_test_score"][search.best_index_]
                ),
                "fold_scores": json.dumps(scores),
            }
        )

    predictions, cv_mean, cv_std = _load_tuned_svm_comparators(test_df)
    for ensemble_type, search in fitted_searches.items():
        name = f"quality_aware_{ensemble_type}_ensemble"
        predictions[name] = search.best_estimator_.predict(x_test).tolist()
    cv_mean.update(
        {row["model"]: row["cv_macro_f1_mean"] for row in search_results}
    )
    cv_std.update(
        {row["model"]: row["cv_macro_f1_std"] for row in search_results}
    )
    overall, per_class, confusion = _metrics_rows(
        y_test.tolist(), predictions, labels, cv_mean, cv_std
    )

    prediction_frame = pd.DataFrame(
        {
            "ID": test_df["ID"].tolist(),
            "severity_true": y_test.tolist(),
            **{f"{name}_pred": value for name, value in predictions.items()},
        }
    )
    config = {
        "dataset": relative_project_path(input_path),
        "rows": int(len(prepared)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "random_seed": int(seed),
        "test_size": float(test_size),
        "test_ids_match_preserved_tuned_predictions": True,
        "cv_folds": int(folds),
        "cv_seed": int(seed),
        "cv_method": "StratifiedKFold(shuffle=True), training partition only",
        "n_jobs": int(n_jobs),
        "tfidf_config": {
            **BASE_TFIDF_CONFIG,
            "ngram_range": list(BASE_TFIDF_CONFIG["ngram_range"]),
        },
        "base_classifier_settings": {
            "logistic_regression": {
                "C": 2.0,
                "class_weight": "balanced",
            },
            "linear_svm": {"C": 0.5, "class_weight": "balanced"},
        },
        "voting_weight_candidates": VOTING_WEIGHT_OPTIONS,
        "voting_method": "soft probabilities; sigmoid-calibrated Linear SVM",
        "voting_calibration_folds": int(folds),
        "stacking_meta_c_candidates": STACKING_META_C_OPTIONS,
        "stacking_method": "decision_function with StratifiedKFold out-of-fold predictions",
        "classes": labels,
        "train_class_counts": train_df["Severity"].value_counts().to_dict(),
        "test_class_counts": test_df["Severity"].value_counts().to_dict(),
        "held_out_test_used_for_selection": False,
        "tuned_comparison_models": [
            "tuned_text_only_linear_svm",
            "tuned_quality_aware_linear_svm",
        ],
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cv_result_frame = pd.DataFrame(search_results)
    overall.to_csv(ENSEMBLE_METRICS_PATH, index=False, encoding="utf-8-sig")
    per_class.to_csv(ENSEMBLE_PER_CLASS_PATH, index=False, encoding="utf-8-sig")
    confusion.to_csv(ENSEMBLE_CONFUSION_PATH, index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(
        ENSEMBLE_PREDICTIONS_PATH, index=False, encoding="utf-8-sig"
    )
    cv_result_frame.to_csv(
        ENSEMBLE_CV_RESULTS_PATH, index=False, encoding="utf-8-sig"
    )
    ENSEMBLE_CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_report(overall, cv_result_frame, config)
    joblib.dump(
        fitted_searches["voting"].best_estimator_,
        VOTING_MODEL_PATH,
    )
    joblib.dump(
        fitted_searches["stacking"].best_estimator_,
        STACKING_MODEL_PATH,
    )
    print("Selected ensemble CV results:")
    print(cv_result_frame.to_string(index=False))
    print("Held-out comparison:")
    print(overall.to_string(index=False))
    print("Saved separate ensemble artifacts under:", PROCESSED_DIR)
    return {
        "overall": overall,
        "per_class": per_class,
        "confusion": confusion,
        "predictions": prediction_frame,
        "cv_results": cv_result_frame,
        "config": config,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run quality-aware voting and stacking severity ensembles."
    )
    parser.add_argument("--input", type=Path, default=JDT_FEATURES_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=CV_FOLDS)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    run_quality_ensemble_experiment(
        input_path=args.input,
        seed=args.seed,
        test_size=args.test_size,
        folds=args.folds,
        n_jobs=args.n_jobs,
    )
