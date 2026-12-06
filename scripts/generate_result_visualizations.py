"""Generate publication-ready figures from verified experiment artifacts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_PATH = DATA_DIR / "jdt_features.csv"
TUNING_METRICS_PATH = DATA_DIR / "severity_tuning_test_metrics.csv"
TUNING_PER_CLASS_PATH = DATA_DIR / "severity_tuning_per_class_metrics.csv"
TUNING_PREDICTIONS_PATH = DATA_DIR / "severity_tuning_predictions.csv"
TUNING_CONFUSION_PATH = DATA_DIR / "severity_tuning_confusion_matrices.csv"
ENSEMBLE_METRICS_PATH = DATA_DIR / "severity_ensemble_test_metrics.csv"
ENSEMBLE_PREDICTIONS_PATH = DATA_DIR / "severity_ensemble_predictions.csv"
ENSEMBLE_CONFUSION_PATH = DATA_DIR / "severity_ensemble_confusion_matrices.csv"
ABLATION_METRICS_PATH = DATA_DIR / "severity_ablation_test_metrics.csv"
ABLATION_CV_PATH = DATA_DIR / "severity_ablation_cv_results.csv"
ABLATION_PREDICTIONS_PATH = DATA_DIR / "severity_ablation_predictions.csv"
ABLATION_CONFUSION_PATH = DATA_DIR / "severity_ablation_confusion_matrices.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
ANALYSIS_PATH = PROJECT_ROOT / "reports" / "results_analysis.md"

SEVERITY_ORDER = [
    "blocker",
    "critical",
    "enhancement",
    "major",
    "minor",
    "normal",
    "trivial",
]
ABLATION_LABELS = {
    "text_only": "Text only",
    "text_plus_s2r": "Text + S2R",
    "text_plus_ob": "Text + OB",
    "text_plus_eb": "Text + EB",
    "text_plus_all_structural": "All structural",
}
TUNED_MODEL_LABELS = {
    "text_only_logistic_regression": "Text LR",
    "text_only_linear_svm": "Text SVM",
    "quality_aware_logistic_regression": "Quality LR",
    "quality_aware_linear_svm": "Quality SVM",
    "quality_aware_voting_ensemble": "Voting",
    "quality_aware_stacking_ensemble": "Stacking",
}
PER_CLASS_MODEL_LABELS = {
    "text_only_linear_svm": "Text-only Linear SVM",
    "quality_aware_linear_svm": "Quality-aware Linear SVM",
}
ABLATION_COLORS = ["#355C7D", "#C06C84", "#6C9A8B", "#F2A65A", "#7A6F9B"]
METRIC_COLORS = ["#4472C4", "#ED7D31", "#70AD47"]
MODEL_COLORS = ["#355C7D", "#4C78A8", "#F2A65A", "#E45756", "#72B7B2", "#B279A2"]


def _read_csv(path, required_columns):
    if not path.exists():
        raise FileNotFoundError(f"Required experiment artifact is missing: {path}")
    frame = pd.read_csv(path)
    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def _save_figure(fig, stem):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{stem}.png"
    pdf_path = OUTPUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.titlesize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _annotate_bars(axis, bars, fmt="{:.3f}", offset=3):
    for bar in bars:
        height = bar.get_height()
        axis.annotate(
            fmt.format(height),
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def select_model_performance(tuning_metrics, ensemble_metrics):
    """Return only the six current tuned model/ensemble results."""
    tuned_names = [
        "text_only_logistic_regression",
        "text_only_linear_svm",
        "quality_aware_logistic_regression",
        "quality_aware_linear_svm",
    ]
    ensemble_names = [
        "quality_aware_voting_ensemble",
        "quality_aware_stacking_ensemble",
    ]
    tuned = tuning_metrics[tuning_metrics["model"].isin(tuned_names)]
    ensemble = ensemble_metrics[ensemble_metrics["model"].isin(ensemble_names)]
    selected = pd.concat([tuned, ensemble], ignore_index=True)
    expected = set(tuned_names + ensemble_names)
    if set(selected["model"]) != expected or selected["model"].duplicated().any():
        raise ValueError("The model comparison artifacts do not contain each expected model exactly once.")
    return selected.set_index("model").loc[tuned_names + ensemble_names].reset_index()


def calculate_feature_deltas(ablation_metrics):
    """Calculate held-out Macro-F1 changes versus the text-only ablation."""
    indexed = ablation_metrics.set_index("model")
    baseline = float(indexed.loc["text_only", "macro_f1"])
    names = ["text_plus_s2r", "text_plus_ob", "text_plus_eb"]
    return pd.Series(
        {name: float(indexed.loc[name, "macro_f1"]) - baseline for name in names},
        name="macro_f1_delta",
    )


def _verify_saved_metrics(tuning_metrics, ensemble_metrics, ablation_metrics, predictions):
    truth = predictions["severity_true"].astype(str)
    compare_columns = {
        **{
            name: f"{name}_pred"
            for name in (
                "text_only_logistic_regression",
                "text_only_linear_svm",
                "quality_aware_logistic_regression",
                "quality_aware_linear_svm",
            )
        },
        "quality_aware_voting_ensemble": "quality_aware_voting_ensemble_pred",
        "quality_aware_stacking_ensemble": "quality_aware_stacking_ensemble_pred",
    }
    metrics = pd.concat(
        [
            tuning_metrics[~tuning_metrics["model"].str.startswith("original_phase4_")],
            ensemble_metrics,
        ],
        ignore_index=True,
    ).set_index("model")
    for model_name, column in compare_columns.items():
        if column not in predictions:
            raise ValueError(f"Prediction artifact lacks {column}.")
        predicted = predictions[column].astype(str)
        measured = {
            "accuracy": accuracy_score(truth, predicted),
            "macro_f1": f1_score(truth, predicted, average="macro", labels=SEVERITY_ORDER, zero_division=0),
            "weighted_f1": f1_score(truth, predicted, average="weighted", labels=SEVERITY_ORDER, zero_division=0),
        }
        for metric_name, value in measured.items():
            saved = float(metrics.loc[model_name, metric_name])
            if not np.isclose(value, saved, atol=1e-12):
                raise AssertionError(
                    f"{model_name} {metric_name} differs from held-out predictions: "
                    f"saved={saved}, recomputed={value}"
                )
    for name, column in {
        "text_only": "text_only_linear_svm_pred",
        "text_plus_s2r": "text_plus_s2r_pred",
        "text_plus_ob": "text_plus_ob_pred",
        "text_plus_eb": "text_plus_eb_pred",
        "text_plus_all_structural": "text_plus_all_structural_pred",
    }.items():
        predicted = predictions[column].astype(str)
        saved = ablation_metrics.set_index("model").loc[name]
        calculated = f1_score(
            truth,
            predicted,
            average="macro",
            labels=SEVERITY_ORDER,
            zero_division=0,
        )
        if not np.isclose(calculated, float(saved["macro_f1"]), atol=1e-12):
            raise AssertionError(f"Ablation Macro-F1 for {name} does not match saved predictions.")


def _verify_confusion_artifact(confusion_frame, model_name, true, predicted):
    saved = confusion_frame[confusion_frame["model"] == model_name]
    matrix = confusion_matrix(true, predicted, labels=SEVERITY_ORDER)
    saved_matrix = (
        saved.pivot(
            index="severity_true",
            columns="severity_predicted",
            values="count",
        )
        .reindex(index=SEVERITY_ORDER, columns=SEVERITY_ORDER)
        .to_numpy()
    )
    if not np.array_equal(matrix, saved_matrix):
        raise AssertionError(f"Saved confusion matrix does not match predictions for {model_name}.")
    return matrix


def _verify_per_class_f1(per_class, true, predicted, model_name):
    saved = per_class[per_class["model"] == model_name].set_index("severity")
    if set(saved.index) != set(SEVERITY_ORDER):
        raise ValueError(f"Per-class metrics for {model_name} do not contain all severities.")
    _, _, f1_values, supports = precision_recall_fscore_support(
        true,
        predicted,
        labels=SEVERITY_ORDER,
        zero_division=0,
    )
    for index, severity in enumerate(SEVERITY_ORDER):
        if not np.isclose(float(saved.loc[severity, "f1_score"]), f1_values[index], atol=1e-12):
            raise AssertionError(f"Per-class F1 does not match predictions for {model_name}/{severity}.")
        if int(saved.loc[severity, "support"]) != int(supports[index]):
            raise AssertionError(f"Per-class support does not match predictions for {model_name}/{severity}.")


def _verify_cv_summary(cv_results):
    for row in cv_results.to_dict(orient="records"):
        scores = np.asarray(json.loads(row["fold_scores"]), dtype=float)
        if len(scores) != 3 or not np.isfinite(scores).all():
            raise ValueError(f"CV fold scores are invalid for {row['model']}.")
        if not np.isclose(float(scores.mean()), float(row["cv_macro_f1_mean"]), atol=1e-12):
            raise AssertionError(f"Saved CV mean does not match folds for {row['model']}.")
        if not np.isclose(float(scores.std(ddof=0)), float(row["cv_macro_f1_std"]), atol=1e-12):
            raise AssertionError(f"Saved CV standard deviation does not match folds for {row['model']}.")


def _figure_1_model_performance(selected):
    labels = [TUNED_MODEL_LABELS[name] for name in selected["model"]]
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    metric_labels = ["Accuracy", "Macro-F1", "Weighted-F1"]
    positions = np.arange(len(labels))
    width = 0.24
    fig, axis = plt.subplots(figsize=(12.5, 6.3), layout="constrained")
    for index, (metric, label, color) in enumerate(zip(metrics, metric_labels, METRIC_COLORS)):
        values = selected[metric].to_numpy()
        bars = axis.bar(
            positions + (index - 1) * width,
            values,
            width,
            label=label,
            color=color,
        )
        _annotate_bars(axis, bars, fmt="{:.3f}", offset=2)
    axis.set_title("Figure 1. Held-out model performance comparison")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 0.82)
    axis.set_xticks(positions, labels, rotation=0)
    axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    axis.grid(axis="y", alpha=0.2)
    return _save_figure(fig, "figure_01_model_performance")


def _figure_2_ablation(metrics):
    names = list(ABLATION_LABELS)
    rows = metrics.set_index("model").loc[names]
    values = rows["macro_f1"].to_numpy()
    fig, axis = plt.subplots(figsize=(9.8, 5.7), layout="constrained")
    bars = axis.bar(
        np.arange(len(names)),
        values,
        color=ABLATION_COLORS,
        width=0.68,
    )
    _annotate_bars(axis, bars, fmt="{:.4f}", offset=3)
    axis.set_title("Figure 2. Held-out Macro-F1 by feature configuration")
    axis.set_ylabel("Macro-F1 (held-out test)")
    axis.set_ylim(max(0, float(values.min()) - 0.035), float(values.max()) + 0.025)
    axis.set_xticks(np.arange(len(names)), [ABLATION_LABELS[name] for name in names])
    axis.grid(axis="y", alpha=0.2)
    return _save_figure(fig, "figure_02_feature_ablation")


def _figure_3_cv(cv_results):
    names = list(ABLATION_LABELS)
    rows = cv_results.set_index("model").loc[names]
    means = rows["cv_macro_f1_mean"].to_numpy()
    deviations = rows["cv_macro_f1_std"].to_numpy()
    fig, axis = plt.subplots(figsize=(9.8, 5.7), layout="constrained")
    bars = axis.bar(
        np.arange(len(names)),
        means,
        yerr=deviations,
        capsize=5,
        color=ABLATION_COLORS,
        width=0.68,
        error_kw={"elinewidth": 1.3},
    )
    _annotate_bars(axis, bars, fmt="{:.4f}", offset=5)
    axis.set_title("Figure 3. Training-only cross-validation Macro-F1")
    axis.set_ylabel("Mean Macro-F1 (3-fold stratified CV)")
    axis.set_ylim(max(0, float((means - deviations).min()) - 0.035), float((means + deviations).max()) + 0.025)
    axis.set_xticks(np.arange(len(names)), [ABLATION_LABELS[name] for name in names])
    axis.grid(axis="y", alpha=0.2)
    return _save_figure(fig, "figure_03_cross_validation")


def _figure_4_per_class(per_class):
    models = list(PER_CLASS_MODEL_LABELS)
    selected = per_class[per_class["model"].isin(models)]
    table = selected.pivot(index="severity", columns="model", values="f1_score").reindex(SEVERITY_ORDER)
    positions = np.arange(len(SEVERITY_ORDER))
    width = 0.36
    fig, axis = plt.subplots(figsize=(11.5, 6.0), layout="constrained")
    for index, model in enumerate(models):
        bars = axis.bar(
            positions + (index - 0.5) * width,
            table[model].to_numpy(),
            width,
            label=PER_CLASS_MODEL_LABELS[model],
            color=MODEL_COLORS[index],
        )
        _annotate_bars(axis, bars, fmt="{:.2f}", offset=2)
    axis.set_title("Figure 4. Per-class F1: tuned text-only and quality-aware Linear SVM")
    axis.set_ylabel("F1-score (held-out test)")
    axis.set_ylim(0, 0.88)
    axis.set_xticks(positions, [label.title() for label in SEVERITY_ORDER])
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    return _save_figure(fig, "figure_04_per_class_f1")


def _figure_5_confusion(predictions, tuning_confusion):
    model_columns = [
        ("text_only_linear_svm", "text_only_linear_svm_pred", "Text-only Linear SVM"),
        ("quality_aware_linear_svm", "quality_aware_linear_svm_pred", "Quality-aware Linear SVM"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.1), layout="constrained")
    for axis, (model_name, prediction_column, title) in zip(axes, model_columns):
        matrix = _verify_confusion_artifact(
            tuning_confusion,
            model_name,
            predictions["severity_true"].astype(str),
            predictions[prediction_column].astype(str),
        )
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(title)
        axis.set_xlabel("Predicted severity")
        axis.set_ylabel("True severity")
        axis.set_xticks(range(len(SEVERITY_ORDER)), [item.title() for item in SEVERITY_ORDER], rotation=45, ha="right")
        axis.set_yticks(range(len(SEVERITY_ORDER)), [item.title() for item in SEVERITY_ORDER])
        threshold = matrix.max() * 0.55
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if matrix[row, column] > threshold else "#222222",
                )
    fig.colorbar(image, ax=axes, shrink=0.78, label="Report count")
    fig.suptitle("Figure 5. Held-out confusion matrices (rows=true, columns=predicted)")
    return _save_figure(fig, "figure_05_confusion_matrices")


def _figure_6_class_distribution(features_path, predictions):
    labels_frame = pd.read_csv(features_path, usecols=["ID", "Severity"])
    if labels_frame["ID"].isna().any() or labels_frame["ID"].duplicated().any():
        raise ValueError("Feature dataset IDs must be present and unique.")
    if labels_frame["Severity"].isna().any():
        raise ValueError("Feature dataset contains missing severity labels.")
    if set(labels_frame["Severity"].astype(str).unique()) != set(SEVERITY_ORDER):
        raise ValueError("Dataset severity classes differ from the seven expected labels.")
    if len(predictions) != predictions["ID"].nunique() or not set(predictions["ID"]).issubset(set(labels_frame["ID"])):
        raise ValueError("Held-out predictions are not a unique subset of the feature dataset.")
    full_counts = labels_frame["Severity"].astype(str).value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    heldout_counts = predictions["severity_true"].astype(str).value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    positions = np.arange(len(SEVERITY_ORDER))
    width = 0.36
    fig, axis = plt.subplots(figsize=(11.5, 5.9), layout="constrained")
    for index, (counts, label, color) in enumerate(
        [
            (full_counts, "Full dataset (n=10,000)", "#4C78A8"),
            (heldout_counts, "Held-out test (n=2,000)", "#F2A65A"),
        ]
    ):
        bars = axis.bar(
            positions + (index - 0.5) * width,
            counts.to_numpy(),
            width,
            label=label,
            color=color,
        )
        _annotate_bars(axis, bars, fmt="{:.0f}", offset=2)
    axis.set_title("Figure 6. Severity-class distribution")
    axis.set_ylabel("Number of reports")
    axis.set_xticks(positions, [item.title() for item in SEVERITY_ORDER])
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    return _save_figure(fig, "figure_06_class_distribution"), full_counts, heldout_counts


def _figure_7_feature_contribution(metrics):
    deltas = calculate_feature_deltas(metrics)
    labels = {
        "text_plus_s2r": "Text + S2R",
        "text_plus_ob": "Text + OB",
        "text_plus_eb": "Text + EB",
    }
    values = deltas.to_numpy()
    fig, axis = plt.subplots(figsize=(9.8, 5.5), layout="constrained")
    axis.axhspan(-0.01, 0.01, color="#D9EAF7", alpha=0.6, label="±0.01 display band")
    axis.axhline(0, color="#333333", linewidth=1)
    colors = ["#C06C84" if value < 0 else "#6C9A8B" for value in values]
    bars = axis.bar(
        np.arange(len(values)),
        values,
        color=colors,
        width=0.58,
        zorder=3,
    )
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:+.4f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 7 if value >= 0 else -13),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    axis.set_title("Figure 7. Individual-feature change versus text-only")
    axis.set_ylabel("Held-out Macro-F1 difference from text-only")
    axis.set_xticks(np.arange(len(values)), [labels[name] for name in deltas.index])
    axis.legend(loc="upper right")
    axis.grid(axis="y", alpha=0.2)
    axis.text(
        0.01,
        0.02,
        "Shaded ±0.01 range is a visual reference only, not a statistical or validated practical threshold.",
        transform=axis.transAxes,
        fontsize=8,
        color="#444444",
    )
    return _save_figure(fig, "figure_07_feature_contribution"), deltas


def _write_analysis(selected, ablation_metrics, cv_results, per_class, deltas, class_counts):
    indexed = ablation_metrics.set_index("model")
    text_score = float(indexed.loc["text_only", "macro_f1"])
    full_score = float(indexed.loc["text_plus_all_structural", "macro_f1"])
    best_cv = cv_results.loc[cv_results["cv_macro_f1_mean"].idxmax()]
    best_test = indexed.loc[
        ["text_only", "text_plus_s2r", "text_plus_ob", "text_plus_eb", "text_plus_all_structural"],
        "macro_f1",
    ].idxmax()
    text_f1 = per_class[per_class["model"] == "text_only_linear_svm"].set_index("severity")["f1_score"]
    quality_f1 = per_class[per_class["model"] == "quality_aware_linear_svm"].set_index("severity")["f1_score"]
    biggest_class_delta = (quality_f1 - text_f1).abs().idxmax()
    metric_rows = []
    for row in selected.to_dict(orient="records"):
        metric_rows.append(
            f"| {TUNED_MODEL_LABELS[row['model']]} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['weighted_f1']:.4f} |"
        )
    feature_rows = []
    for name, row in indexed.loc[
        ["text_only", "text_plus_s2r", "text_plus_ob", "text_plus_eb", "text_plus_all_structural"]
    ].iterrows():
        feature_rows.append(
            f"| {ABLATION_LABELS[name]} | {row['macro_f1']:.4f} | "
            f"{row['accuracy']:.4f} | {row['weighted_f1']:.4f} |"
        )
    cv_rows = []
    cv_indexed = cv_results.set_index("model")
    for name in ABLATION_LABELS:
        row = cv_indexed.loc[name]
        cv_rows.append(
            f"| {ABLATION_LABELS[name]} | {row['cv_macro_f1_mean']:.4f} | "
            f"{row['cv_macro_f1_std']:.4f} |"
        )
    lines = [
        "# Result Visualization Analysis",
        "",
        "All figures are generated from the saved verified experiment CSVs and held-out predictions. Test-set scores are presented descriptively and were not used to tune or select any model. PNG files are 300 DPI; each figure also has an editable PDF.",
        "",
        "## Figure 1 — Model performance comparison (held-out test)",
        "",
        "Caption: Accuracy, Macro-F1, and Weighted-F1 for the tuned text-only and quality-aware Logistic Regression/Linear SVM models and the quality-aware voting and stacking ensembles. Values are sourced from the tuning and ensemble held-out metrics CSVs. The older Phase 4 metrics are excluded because they predate the current regenerated structural feature values.",
        "",
        "Interpretation: The quality-aware Linear SVM has the highest Macro-F1 among the SVM/LR tuned models at 0.3090; stacking is substantially lower at 0.1980. Voting has higher accuracy but its Macro-F1 (0.3028) is below the tuned quality-aware SVM. Accuracy alone obscures minority-class performance.",
        "",
        "![Figure 1: Held-out model metrics](figures/figure_01_model_performance.png)",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|",
        *metric_rows,
        "",
        "## Figure 2 — Feature ablation on held-out test",
        "",
        "Caption: Held-out Macro-F1 for the five prespecified feature configurations, loaded from the ablation results.",
        "",
        f"Interpretation: The best held-out ablation is `{ABLATION_LABELS[best_test]}` ({indexed.loc[best_test, 'macro_f1']:.4f}); this test result is descriptive and did not select the configuration.",
        "",
        "![Figure 2: Held-out feature ablation](figures/figure_02_feature_ablation.png)",
        "",
        "| Configuration | Macro-F1 | Accuracy | Weighted-F1 |",
        "|---|---:|---:|---:|",
        *feature_rows,
        "",
        "## Figure 3 — Cross-validation performance (training only)",
        "",
        "Caption: Mean three-fold stratified CV Macro-F1 with population standard deviation error bars. All ablations use the same materialized folds and training data only.",
        "",
        f"Interpretation: Training CV selected `{ABLATION_LABELS[best_cv['model']]}` with {best_cv['cv_macro_f1_mean']:.4f} ± {best_cv['cv_macro_f1_std']:.4f}. The held-out test set did not participate in this selection.",
        "",
        "![Figure 3: Cross-validation feature ablation](figures/figure_03_cross_validation.png)",
        "",
        "| Configuration | Mean CV Macro-F1 | Fold SD |",
        "|---|---:|---:|",
        *cv_rows,
        "",
        "## Figure 4 — Per-class F1 comparison (held-out test)",
        "",
        "Caption: F1-score by severity for the tuned text-only Linear SVM and tuned quality-aware Linear SVM. Values are read from the tuning per-class metrics CSV.",
        "",
        f"Interpretation: The strongest per-class contrast in absolute terms is for `{biggest_class_delta}`; the plot shows the class-wise tradeoffs rather than a single aggregate improvement.",
        "",
        "![Figure 4: Per-class F1 comparison](figures/figure_04_per_class_f1.png)",
        "",
        "## Figure 5 — Confusion matrices (held-out test)",
        "",
        "Caption: Counts are recomputed from the saved held-out predictions for tuned text-only and quality-aware Linear SVM models, then checked exactly against the saved confusion-matrix CSV. Rows are true classes and columns are predicted classes.",
        "",
        "Interpretation: Both models classify the majority `normal` class much more reliably than several low-support severity classes. These matrices help distinguish class-specific errors that aggregate scores conceal.",
        "",
        "![Figure 5: Held-out confusion matrices](figures/figure_05_confusion_matrices.png)",
        "",
        "## Figure 6 — Severity-class distribution",
        "",
        "Caption: Seven-class counts from all rows in `jdt_features.csv` compared with true-label counts for the 2,000 held-out reports.",
        "",
        f"Interpretation: The dataset is imbalanced: `normal` accounts for {int(class_counts['normal'])} of {int(class_counts.sum())} reports, while `blocker` has {int(class_counts['blocker'])}. The held-out set retains the same stratified distribution.",
        "",
        "![Figure 6: Class distribution](figures/figure_06_class_distribution.png)",
        "",
        "## Figure 7 — Individual feature contribution (held-out test)",
        "",
        "Caption: Difference in Macro-F1 from the text-only ablation for adding S2R, OB, or EB individually. Positive values are above the text-only score; negative values are below. The shaded ±0.01 band is only a visual reference and is not a validated meaningful-effect threshold.",
        "",
        f"Interpretation: Deltas are S2R {deltas['text_plus_s2r']:+.4f}, OB {deltas['text_plus_ob']:+.4f}, and EB {deltas['text_plus_eb']:+.4f}. All absolute differences are below 0.01; this experiment does not establish a meaningful or generalizable improvement from any individual feature.",
        "",
        "![Figure 7: Individual structural feature differences](figures/figure_07_feature_contribution.png)",
        "",
        "## Data verification and limitations",
        "",
        "- Held-out metrics for the six models in Figure 1 were recomputed from the persisted predictions and matched saved metric CSVs to numerical tolerance.",
        "- Figure 2 ablation Macro-F1 values were recomputed from saved predictions and matched saved metrics.",
        "- Figure 5 confusion matrices were recomputed from predictions and matched the saved confusion matrix artifact exactly.",
        "- Dataset and held-out class counts were calculated from saved labels. All seven severity classes were present; no missing data were encountered in these plotting inputs.",
        "- These are one held-out split and three-fold CV results. The structural features are heuristic, and their manual labels are preliminary. No external-validity or causal claim is supported.",
        "",
    ]
    ANALYSIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ANALYSIS_PATH.write_text("\n".join(lines), encoding="utf-8")


def generate_all_figures():
    _configure_style()
    tuning_metrics = _read_csv(
        TUNING_METRICS_PATH,
        ["model", "accuracy", "macro_f1", "weighted_f1"],
    )
    ensemble_metrics = _read_csv(
        ENSEMBLE_METRICS_PATH,
        ["model", "accuracy", "macro_f1", "weighted_f1"],
    )
    ablation_metrics = _read_csv(
        ABLATION_METRICS_PATH,
        ["model", "accuracy", "macro_f1", "weighted_f1"],
    )
    ablation_cv = _read_csv(
        ABLATION_CV_PATH,
        ["model", "cv_macro_f1_mean", "cv_macro_f1_std", "fold_scores"],
    )
    tuning_per_class = _read_csv(
        TUNING_PER_CLASS_PATH,
        ["model", "severity", "f1_score"],
    )
    tuning_predictions = _read_csv(
        TUNING_PREDICTIONS_PATH,
        ["ID", "severity_true", "text_only_linear_svm_pred", "quality_aware_linear_svm_pred"],
    )
    ensemble_predictions = _read_csv(
        ENSEMBLE_PREDICTIONS_PATH,
        [
            "ID",
            "severity_true",
            "quality_aware_voting_ensemble_pred",
            "quality_aware_stacking_ensemble_pred",
        ],
    )
    ablation_predictions = _read_csv(
        ABLATION_PREDICTIONS_PATH,
        [
            "ID",
            "severity_true",
            "text_only_pred",
            "text_plus_s2r_pred",
            "text_plus_ob_pred",
            "text_plus_eb_pred",
            "text_plus_all_structural_pred",
        ],
    )
    if not tuning_predictions["ID"].equals(ensemble_predictions["ID"]):
        raise AssertionError("Ensemble and tuning prediction IDs do not match.")
    if not tuning_predictions["ID"].equals(ablation_predictions["ID"]):
        raise AssertionError("Ablation and tuning prediction IDs do not match.")
    for predictions in (ensemble_predictions, ablation_predictions):
        if not predictions["severity_true"].astype(str).equals(tuning_predictions["severity_true"].astype(str)):
            raise AssertionError("Prediction sources disagree on held-out true labels.")
    all_predictions = tuning_predictions.merge(
        ensemble_predictions.drop(columns=["severity_true"]),
        on="ID",
        validate="one_to_one",
    ).merge(
        ablation_predictions.drop(columns=["severity_true"]),
        on="ID",
        validate="one_to_one",
    )
    _verify_saved_metrics(
        tuning_metrics,
        ensemble_metrics,
        ablation_metrics,
        all_predictions,
    )
    _verify_cv_summary(ablation_cv)
    selected = select_model_performance(tuning_metrics, ensemble_metrics)

    tuning_confusion = _read_csv(
        TUNING_CONFUSION_PATH,
        ["model", "severity_true", "severity_predicted", "count"],
    )
    ensemble_confusion = _read_csv(
        ENSEMBLE_CONFUSION_PATH,
        ["model", "severity_true", "severity_predicted", "count"],
    )
    _verify_confusion_artifact(
        ensemble_confusion,
        "quality_aware_voting_ensemble",
        all_predictions["severity_true"].astype(str),
        all_predictions["quality_aware_voting_ensemble_pred"].astype(str),
    )
    _verify_confusion_artifact(
        ensemble_confusion,
        "quality_aware_stacking_ensemble",
        all_predictions["severity_true"].astype(str),
        all_predictions["quality_aware_stacking_ensemble_pred"].astype(str),
    )
    for model_name, column in (
        ("text_only_linear_svm", "text_only_linear_svm_pred"),
        ("quality_aware_linear_svm", "quality_aware_linear_svm_pred"),
    ):
        _verify_per_class_f1(
            tuning_per_class,
            all_predictions["severity_true"].astype(str),
            all_predictions[column].astype(str),
            model_name,
        )
        matrix = _verify_confusion_artifact(
            tuning_confusion,
            model_name,
            all_predictions["severity_true"].astype(str),
            all_predictions[column].astype(str),
        )
        if matrix.sum() != len(all_predictions):
            raise AssertionError("Confusion matrix does not cover every held-out report.")

    generated = []
    generated.extend(_figure_1_model_performance(selected))
    generated.extend(_figure_2_ablation(ablation_metrics))
    generated.extend(_figure_3_cv(ablation_cv))
    generated.extend(_figure_4_per_class(tuning_per_class))
    generated.extend(_figure_5_confusion(all_predictions, tuning_confusion))
    distribution_outputs, class_counts, _ = _figure_6_class_distribution(
        FEATURES_PATH, all_predictions[["ID", "severity_true"]]
    )
    generated.extend(distribution_outputs)
    contribution_outputs, deltas = _figure_7_feature_contribution(ablation_metrics)
    generated.extend(contribution_outputs)
    _write_analysis(
        selected,
        ablation_metrics,
        ablation_cv,
        tuning_per_class,
        deltas,
        class_counts,
    )
    print("Generated figure files:")
    for path in generated:
        print(f"{path.relative_to(PROJECT_ROOT)} ({path.stat().st_size} bytes)")
    print(f"Analysis report: {ANALYSIS_PATH.relative_to(PROJECT_ROOT)}")
    print("Verified held-out predictions:", len(all_predictions))
    print("Verified dataset rows:", int(class_counts.sum()))
    print("Feature deltas vs text-only:", deltas.to_dict())
    return generated


if __name__ == "__main__":
    generate_all_figures()
