import argparse
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.config import JDT_FEATURES_PATH, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED
from src.modeling import build_quality_pipeline, build_text_baseline_pipeline, split_data
from src.utils import assert_no_label_leakage, relative_project_path

TEXT_FEATURES = ["text"]
STRUCTURAL_FEATURES = ["has_s2r", "has_ob", "has_eb", "completeness_score"]
INPUT_COLUMNS = [
    "ID",
    "Severity",
    "Summary",
    "Description",
    *STRUCTURAL_FEATURES,
]
METRICS_PATH = PROCESSED_DIR / "severity_model_metrics.csv"
PER_CLASS_PATH = PROCESSED_DIR / "severity_model_per_class_metrics.csv"
CONFUSION_PATH = PROCESSED_DIR / "severity_model_confusion_matrices.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "severity_model_predictions.csv"
CONFIG_PATH = PROCESSED_DIR / "severity_model_experiment_config.json"
REPORT_PATH = PROCESSED_DIR / "severity_model_comparison_report.md"
BASELINE_MODEL_PATH = MODELS_DIR / "phase4_text_baseline.joblib"
QUALITY_MODEL_PATH = MODELS_DIR / "phase4_quality_aware.joblib"


def prepare_experiment_dataframe(df):
    """Construct model inputs only from original report text and approved features."""
    required = set(INPUT_COLUMNS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Feature dataset is missing required columns: {missing}")

    prepared = df[INPUT_COLUMNS].copy()
    if prepared["ID"].isna().any():
        raise ValueError("Feature dataset contains missing bug IDs.")
    if prepared["ID"].duplicated().any():
        raise ValueError("Feature dataset contains duplicate bug IDs.")
    if prepared["Severity"].isna().any():
        raise ValueError("Feature dataset contains missing severity labels.")

    prepared["Severity"] = prepared["Severity"].astype(str).str.strip().str.lower()
    if prepared["Severity"].eq("").any():
        raise ValueError("Feature dataset contains empty severity labels.")
    for column in ["has_s2r", "has_ob", "has_eb"]:
        if not prepared[column].isin([0, 1]).all():
            raise ValueError(f"Feature column '{column}' must contain only 0 or 1.")
    if not prepared["completeness_score"].between(0, 3).all():
        raise ValueError("completeness_score must be between 0 and 3.")
    expected_score = prepared["has_s2r"] + prepared["has_ob"] + prepared["has_eb"]
    if not prepared["completeness_score"].eq(expected_score).all():
        raise ValueError("completeness_score must equal the sum of the three binary features.")

    summary = prepared["Summary"].fillna("").astype(str).str.strip()
    description = prepared["Description"].fillna("").astype(str).str.strip()
    prepared["text"] = (summary + " " + description).str.replace(r"\s+", " ", regex=True).str.strip()
    if prepared["text"].eq("").any():
        raise ValueError("Feature dataset contains reports with empty Summary and Description.")

    leakage_frame = prepared[["Severity", "text"]].rename(
        columns={"Severity": "severity"}
    )
    assert_no_label_leakage(leakage_frame)
    return prepared


def _validate_split_support(df, test_size):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")
    counts = df["Severity"].value_counts()
    too_small = counts[counts < 2]
    if not too_small.empty:
        raise ValueError(
            "Stratified split requires at least 2 rows per severity class; "
            f"undersized classes: {too_small.to_dict()}"
        )
    class_count = len(counts)
    test_rows = math.ceil(len(df) * test_size)
    if test_rows < class_count or len(df) - test_rows < class_count:
        raise ValueError(
            f"Stratified split at test_size={test_size} cannot place all {class_count} "
            f"classes in both partitions (rows={len(df)}, test_rows={test_rows})."
        )


def _model_metrics(y_true, y_pred, labels):
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1_score": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def train_compare_models(df, random_seed=RANDOM_SEED, test_size=0.2, max_features=5000):
    """Train both pipelines on one stratified split and evaluate on identical rows."""
    prepared = prepare_experiment_dataframe(df)
    _validate_split_support(prepared, test_size)
    train_df, test_df = split_data(
        prepared,
        target_col="Severity",
        test_size=test_size,
        random_seed=random_seed,
    )
    labels = sorted(prepared["Severity"].unique().tolist())
    train_ids = set(train_df["ID"].tolist())
    test_ids = set(test_df["ID"].tolist())
    if train_ids & test_ids:
        raise AssertionError("Train and test bug IDs overlap.")
    if len(test_df) != len(test_ids):
        raise AssertionError("Test partition contains duplicate bug IDs.")
    if set(train_df["Severity"].unique()) != set(labels):
        raise AssertionError("Training partition is missing one or more severity classes.")
    if set(test_df["Severity"].unique()) != set(labels):
        raise AssertionError("Test partition is missing one or more severity classes.")

    baseline_model = build_text_baseline_pipeline(
        max_features=max_features,
        random_seed=random_seed,
    )
    quality_model = build_quality_pipeline(
        max_features=max_features,
        random_seed=random_seed,
        quality_cols=STRUCTURAL_FEATURES,
    )
    baseline_model.fit(train_df["text"], train_df["Severity"])
    quality_model.fit(
        train_df[TEXT_FEATURES + STRUCTURAL_FEATURES],
        train_df["Severity"],
    )

    baseline_pred = baseline_model.predict(test_df["text"])
    quality_pred = quality_model.predict(
        test_df[TEXT_FEATURES + STRUCTURAL_FEATURES]
    )
    majority_class = train_df["Severity"].value_counts().idxmax()
    majority_pred = [majority_class] * len(test_df)

    results = {
        "labels": labels,
        "train_ids": train_df["ID"].tolist(),
        "test_ids": test_df["ID"].tolist(),
        "train_class_counts": train_df["Severity"].value_counts().reindex(labels, fill_value=0).to_dict(),
        "test_class_counts": test_df["Severity"].value_counts().reindex(labels, fill_value=0).to_dict(),
        "metrics": {
            "text_baseline": _model_metrics(test_df["Severity"], baseline_pred, labels),
            "quality_aware": _model_metrics(test_df["Severity"], quality_pred, labels),
            "majority_class_baseline": _model_metrics(test_df["Severity"], majority_pred, labels),
        },
        "predictions": pd.DataFrame(
            {
                "ID": test_df["ID"].tolist(),
                "severity_true": test_df["Severity"].tolist(),
                "text_baseline_pred": baseline_pred,
                "quality_aware_pred": quality_pred,
                "majority_baseline_pred": majority_pred,
            }
        ),
        "baseline_model": baseline_model,
        "quality_model": quality_model,
    }
    return results


def _make_output_tables(results):
    overall_rows = []
    per_class_rows = []
    confusion_rows = []
    for model_name, metrics in results["metrics"].items():
        overall_rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            }
        )
        for label, values in metrics["per_class"].items():
            per_class_rows.append({"model": model_name, "severity": label, **values})
        for true_index, true_label in enumerate(results["labels"]):
            for pred_index, pred_label in enumerate(results["labels"]):
                confusion_rows.append(
                    {
                        "model": model_name,
                        "severity_true": true_label,
                        "severity_predicted": pred_label,
                        "count": metrics["confusion_matrix"][true_index][pred_index],
                    }
                )
    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(per_class_rows),
        pd.DataFrame(confusion_rows),
    )


def write_comparison_report(results, config, output_path=REPORT_PATH):
    baseline = results["metrics"]["text_baseline"]
    quality = results["metrics"]["quality_aware"]
    majority = results["metrics"]["majority_class_baseline"]
    if quality["macro_f1"] > baseline["macro_f1"]:
        conclusion = "The quality-aware model has a higher held-out Macro-F1 on this split."
    elif quality["macro_f1"] < baseline["macro_f1"]:
        conclusion = "The text-only baseline has a higher held-out Macro-F1 on this split."
    else:
        conclusion = "Both models have the same held-out Macro-F1 on this split."

    lines = [
        "# Bug Severity Model Comparison",
        "",
        "Primary metric: Macro-F1. Both models use the same stratified train/test rows; text vectorization and model fitting are performed only on training rows. Class imbalance is handled with the existing Logistic Regression `class_weight='balanced'` setting. Severity classes are not merged or removed.",
        "",
        "## Experiment configuration",
        "",
        f"- Dataset: `{config['dataset']}`",
        f"- Random seed: {config['random_seed']}",
        f"- Split: stratified train/test, test fraction {config['test_size']}",
        f"- Rows: {config['rows']} (train {config['train_rows']}, test {config['test_rows']})",
        f"- TF-IDF: max_features={config['max_features']}, ngram_range=(1, 2), min_df=2",
        f"- Logistic Regression: class_weight=balanced, max_iter=5000, solver=lbfgs, random_state={config['random_seed']}",
        f"- Severity classes: {', '.join(config['classes'])}",
        "",
        "## Overall held-out metrics",
        "",
        "| Model | Accuracy | Macro-F1 (primary) | Weighted-F1 |",
        "|---|---:|---:|---:|",
    ]
    for name, metrics in results["metrics"].items():
        lines.append(
            f"| {name} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"**Comparison:** {conclusion}",
            "",
            f"The majority-class baseline predicts `{config['majority_class']}` for every test report.",
            "",
            "## Per-class performance",
            "",
            "| Model | Severity | Precision | Recall | F1 | Support |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for name, metrics in results["metrics"].items():
        for label in results["labels"]:
            values = metrics["per_class"][label]
            lines.append(
                f"| {name} | {label} | {values['precision']:.4f} | {values['recall']:.4f} "
                f"| {values['f1_score']:.4f} | {values['support']} |"
            )
    lines.extend(
        [
            "",
            "## Class counts by split",
            "",
            "| Severity | Train | Test |",
            "|---|---:|---:|",
        ]
    )
    for label in results["labels"]:
        lines.append(
            f"| {label} | {results['train_class_counts'][label]} | {results['test_class_counts'][label]} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrices are available in `severity_model_confusion_matrices.csv`; rows are true labels and columns are predicted labels.",
            "",
            "## Limitations",
            "",
            "This is one fixed stratified holdout split, not cross-validation. The structural completeness features are heuristics whose manual validation sample is preliminary; their quality is not established by this severity experiment. Results should not be generalized without repeated or external evaluation.",
            "",
        ]
    )
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    input_path=JDT_FEATURES_PATH,
    random_seed=RANDOM_SEED,
    test_size=0.2,
    max_features=5000,
):
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Feature dataset not found: {input_path}")
    df = pd.read_csv(input_path, usecols=INPUT_COLUMNS)
    results = train_compare_models(
        df,
        random_seed=random_seed,
        test_size=test_size,
        max_features=max_features,
    )
    overall, per_class, confusion = _make_output_tables(results)

    config = {
        "dataset": relative_project_path(input_path),
        "rows": int(len(df)),
        "train_rows": len(results["train_ids"]),
        "test_rows": len(results["test_ids"]),
        "random_seed": int(random_seed),
        "test_size": float(test_size),
        "split_method": "train_test_split with stratify=Severity",
        "max_features": int(max_features),
        "ngram_range": [1, 2],
        "min_df": 2,
        "class_weight": "balanced",
        "classes": results["labels"],
        "class_counts": df["Severity"].value_counts().to_dict(),
        "train_class_counts": results["train_class_counts"],
        "test_class_counts": results["test_class_counts"],
        "majority_class": max(results["train_class_counts"], key=results["train_class_counts"].get),
        "tfidf_fitted_on": "training partition only",
        "same_test_ids_for_both_models": True,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    per_class.to_csv(PER_CLASS_PATH, index=False, encoding="utf-8-sig")
    confusion.to_csv(CONFUSION_PATH, index=False, encoding="utf-8-sig")
    results["predictions"].to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    write_comparison_report(results, config)
    joblib.dump(results["baseline_model"], BASELINE_MODEL_PATH)
    joblib.dump(results["quality_model"], QUALITY_MODEL_PATH)
    print("Overall metrics:")
    print(overall.to_string(index=False))
    print("Train class counts:", results["train_class_counts"])
    print("Test class counts:", results["test_class_counts"])
    print("Majority class:", config["majority_class"])
    print("Saved artifacts:", METRICS_PATH, PER_CLASS_PATH, CONFUSION_PATH, PREDICTIONS_PATH, CONFIG_PATH, REPORT_PATH)
    return results, config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare severity prediction models.")
    parser.add_argument("--input", type=Path, default=JDT_FEATURES_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=5000)
    args = parser.parse_args()
    run_experiment(
        input_path=args.input,
        random_seed=args.seed,
        test_size=args.test_size,
        max_features=args.max_features,
    )
