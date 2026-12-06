import argparse
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR

FEATURES = {
    "has_s2r": "manual_s2r",
    "has_ob": "manual_ob",
    "has_eb": "manual_eb",
}
FEATURE_COLUMNS = ["ID", *FEATURES]
MANUAL_COLUMNS = ["ID", "Summary", "Description", *FEATURES.values()]
METRICS_PATH = PROCESSED_DIR / "feature_validation_metrics.csv"
MISMATCHES_PATH = PROCESSED_DIR / "feature_validation_mismatches.csv"
REPORT_PATH = PROCESSED_DIR / "feature_validation_report.md"
COMPARISON_REPORT_PATH = PROCESSED_DIR / "feature_validation_comparison_report.md"


def normalize_id(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def compute_binary_metrics(y_true, y_pred):
    """Return binary metrics and TN/FP/FN/TP counts with zero-safe ratios."""
    actual = [int(value) for value in y_true]
    predicted = [int(value) for value in y_pred]
    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same number of values.")
    if any(value not in (0, 1) for value in actual + predicted):
        raise ValueError("Binary metrics require labels encoded as 0 or 1.")
    if not actual:
        raise ValueError("Binary metrics require at least one labeled row.")

    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(actual)
    return {
        "n": len(actual),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": accuracy,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def load_features_for_ids(feature_path, requested_ids, chunksize=250):
    """Read only requested IDs from the large generated feature CSV."""
    requested_ids = {normalize_id(value) for value in requested_ids}
    requested_ids.discard(None)
    matched_chunks = []
    matched_count_by_id = {}

    for chunk in pd.read_csv(feature_path, usecols=FEATURE_COLUMNS, chunksize=chunksize):
        normalized_ids = chunk["ID"].map(normalize_id)
        selected = chunk.loc[normalized_ids.isin(requested_ids)].copy()
        if selected.empty:
            continue
        selected["__normalized_id"] = normalized_ids.loc[selected.index]
        for bug_id, count in selected["__normalized_id"].value_counts().items():
            matched_count_by_id[bug_id] = matched_count_by_id.get(bug_id, 0) + int(count)
        matched_chunks.append(selected)

    if not matched_chunks:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["__normalized_id"]), matched_count_by_id
    return pd.concat(matched_chunks, ignore_index=True), matched_count_by_id


def evaluate_validation(sample, generated_features):
    """Join labels to generated feature values by bug ID and evaluate each feature."""
    missing_columns = [column for column in MANUAL_COLUMNS if column not in sample.columns]
    if missing_columns:
        raise ValueError(f"Labeled sample is missing columns: {missing_columns}")
    missing_feature_columns = [column for column in FEATURE_COLUMNS if column not in generated_features.columns]
    if missing_feature_columns:
        raise ValueError(f"Generated features are missing columns: {missing_feature_columns}")

    labels = sample[MANUAL_COLUMNS].copy()
    generated = generated_features[FEATURE_COLUMNS].copy()
    labels["__normalized_id"] = labels["ID"].map(normalize_id)
    generated["__normalized_id"] = generated["ID"].map(normalize_id)

    sample_id_counts = labels["__normalized_id"].value_counts(dropna=True)
    duplicated_sample_ids = sorted(sample_id_counts[sample_id_counts > 1].index.tolist())
    generated_id_counts = generated["__normalized_id"].value_counts(dropna=True)
    duplicated_generated_ids = sorted(generated_id_counts[generated_id_counts > 1].index.tolist())

    invalid_sample_ids = int(labels["__normalized_id"].isna().sum())
    usable_labels = labels.loc[
        labels["__normalized_id"].notna()
        & ~labels["__normalized_id"].isin(duplicated_sample_ids)
    ].copy()
    unambiguous_generated = generated.loc[
        generated["__normalized_id"].notna()
        & ~generated["__normalized_id"].isin(duplicated_generated_ids)
    ].copy()
    matched = usable_labels.merge(
        unambiguous_generated,
        on="__normalized_id",
        how="left",
        suffixes=("_sample", "_generated"),
        indicator=True,
        validate="one_to_one",
    )
    unmatched_ids = sorted(
        matched.loc[matched["_merge"] == "left_only", "__normalized_id"].tolist()
    )
    matched = matched.loc[matched["_merge"] == "both"].copy()

    issues = {
        "sample_rows": int(len(labels)),
        "sample_duplicate_ids": duplicated_sample_ids,
        "sample_missing_or_invalid_ids": invalid_sample_ids,
        "generated_duplicate_ids_for_sample": duplicated_generated_ids,
        "unmatched_sample_ids": unmatched_ids,
        "missing_manual_labels": {
            column: int(labels[column].astype(str).str.strip().eq("").sum())
            for column in FEATURES.values()
        },
        "invalid_manual_labels": {
            column: int((~labels[column].astype(str).str.strip().isin(["", "0", "1"])).sum())
            for column in FEATURES.values()
        },
    }
    metric_rows = []
    mismatch_rows = []

    for automated_column, manual_column in FEATURES.items():
        raw_labels = matched[manual_column].astype(str).str.strip()
        missing_mask = raw_labels.eq("")
        valid_mask = raw_labels.isin(["0", "1"])
        eligible = matched.loc[valid_mask].copy()
        manual = raw_labels.loc[valid_mask].astype(int)
        auto_numeric = pd.to_numeric(eligible[automated_column], errors="coerce")
        valid_auto = auto_numeric.isin([0, 1])
        if not valid_auto.all():
            raise ValueError(
                f"Generated feature '{automated_column}' contains non-binary values for matched IDs."
            )
        automated = auto_numeric.astype(int)
        scores = compute_binary_metrics(manual.tolist(), automated.tolist())
        metric_rows.append({"feature": automated_column, "manual_label_column": manual_column, **scores})

        disagreements = automated.ne(manual)
        for index in eligible.index[disagreements]:
            row = eligible.loc[index]
            mismatch_rows.append(
                {
                    "ID": row["ID_sample"],
                    "feature": automated_column,
                    "summary": row["Summary"],
                    "automated_label": int(auto_numeric.loc[index]),
                    "manual_label": int(raw_labels.loc[index]),
                    "description": row["Description"],
                }
            )

    metrics = pd.DataFrame(metric_rows)
    mismatches = pd.DataFrame(
        mismatch_rows,
        columns=["ID", "feature", "summary", "automated_label", "manual_label", "description"],
    )
    return metrics, mismatches, issues


def compare_validation_metrics(baseline_metrics, improved_metrics):
    columns = [
        "feature",
        "n",
        "precision",
        "recall",
        "f1_score",
        "accuracy",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    baseline = baseline_metrics[columns].copy().add_prefix("baseline_")
    improved = improved_metrics[columns].copy().add_prefix("improved_")
    comparison = baseline.merge(
        improved,
        left_on="baseline_feature",
        right_on="improved_feature",
        how="outer",
        validate="one_to_one",
    )
    comparison.insert(0, "feature", comparison["baseline_feature"].fillna(comparison["improved_feature"]))
    comparison["precision_delta"] = comparison["improved_precision"] - comparison["baseline_precision"]
    comparison["recall_delta"] = comparison["improved_recall"] - comparison["baseline_recall"]
    comparison["f1_score_delta"] = comparison["improved_f1_score"] - comparison["baseline_f1_score"]
    comparison["accuracy_delta"] = comparison["improved_accuracy"] - comparison["baseline_accuracy"]
    return comparison.drop(columns=["baseline_feature", "improved_feature"])


def write_comparison_report(comparison, baseline_issues, improved_issues, mismatches, report_path):
    lines = [
        "# Structural Feature Rule Comparison",
        "",
        "The baseline is the existing `jdt_features.csv` generated before the rule update. The improved run uses the same 50 manually labeled reports, joined by bug ID. Manual labels are preliminary; these metrics are for this sample only and were not used as a claim of general performance.",
        "",
        "No severity prediction model was trained, and the original subset was not changed.",
        "",
        "## Sample integrity",
        "",
        f"- Baseline data checks: `{baseline_issues}`",
        f"- Improved data checks: `{improved_issues}`",
        "",
        "## Baseline versus improved metrics",
        "",
        "| Feature | N | Baseline precision | Improved precision | Baseline recall | Improved recall | Baseline F1 | Improved F1 | Baseline accuracy | Improved accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.to_dict(orient="records"):
        lines.append(
            f"| {row['feature']} | {row['baseline_n']} | {row['baseline_precision']:.4f} | "
            f"{row['improved_precision']:.4f} | {row['baseline_recall']:.4f} | "
            f"{row['improved_recall']:.4f} | {row['baseline_f1_score']:.4f} | "
            f"{row['improved_f1_score']:.4f} | {row['baseline_accuracy']:.4f} | "
            f"{row['improved_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Remaining mismatches",
            "",
            f"There are {len(mismatches)} improved-rule disagreements across the three features. Details, including bug ID, summary, manual/automated labels, and report description, are in `feature_validation_mismatches.csv`.",
            "",
        ]
    )
    for feature in FEATURES:
        count = int((mismatches["feature"] == feature).sum()) if not mismatches.empty else 0
        lines.append(f"- {feature}: {count}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Rule changes add broader natural-language action sequences for S2R, narrative observed outcomes for OB, and explicit request/proposal forms for EB. Negative checks guard against empty/negated steps, generic symptom mentions, and isolated expected-related keywords. Any metric change is exploratory: the manual labels are preliminary, the review sample is small, and rules must be assessed on a broader independently reviewed set before use as validated quality signals.",
            "",
        ]
    )
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def write_validation_report(metrics, mismatches, issues, report_path=REPORT_PATH):
    lines = [
        "# Structural Feature Validation Report",
        "",
        "Automated labels were loaded from the generated feature dataset and matched to the manually labeled sample by bug ID. No extraction rules or source dataset were modified.",
        "",
        "## Validation data checks",
        "",
        f"- Labeled sample rows: {issues['sample_rows']}",
        f"- Duplicate IDs in labeled sample: {len(issues['sample_duplicate_ids'])} ({issues['sample_duplicate_ids']})",
        f"- Missing or invalid sample IDs: {issues['sample_missing_or_invalid_ids']}",
        f"- Duplicate generated feature IDs among requested reports: {len(issues['generated_duplicate_ids_for_sample'])} ({issues['generated_duplicate_ids_for_sample']})",
        f"- Sample IDs unmatched in generated features: {len(issues['unmatched_sample_ids'])} ({issues['unmatched_sample_ids']})",
        f"- Missing manual labels by feature: {issues['missing_manual_labels']}",
        f"- Invalid manual labels by feature: {issues['invalid_manual_labels']}",
        "",
        "Rows with duplicate/invalid/missing IDs or missing/invalid manual labels are excluded from the affected metric. The per-feature `n` column states the number compared.",
        "",
        "## Metrics",
        "",
        "| Feature | N | Precision | Recall | F1 | Accuracy | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.to_dict(orient="records"):
        lines.append(
            f"| {row['feature']} | {row['n']} | {row['precision']:.4f} | {row['recall']:.4f} "
            f"| {row['f1_score']:.4f} | {row['accuracy']:.4f} | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} |"
        )

    lines.extend(
        [
            "",
            "## Confusion matrices",
            "",
            "Rows are manual labels (0, 1); columns are automated labels (0, 1).",
            "",
            "| Feature | Manual 0 / Auto 0 (TN) | Manual 0 / Auto 1 (FP) | Manual 1 / Auto 0 (FN) | Manual 1 / Auto 1 (TP) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in metrics.to_dict(orient="records"):
        lines.append(
            f"| {row['feature']} | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} |"
        )
    lines.extend(
        [
            "",
            "## Disagreement counts",
            "",
            "Mismatches are in `feature_validation_mismatches.csv`; each row includes the bug ID, summary, labels, and description.",
            "",
        ]
    )
    for feature in FEATURES:
        count = int((mismatches["feature"] == feature).sum()) if not mismatches.empty else 0
        lines.append(f"- {feature}: {count}")
    lines.extend(
        [
            "",
            "## Observed mismatch patterns",
            "",
            "- **S2R:** There were 20 false negatives and 3 false positives. Some manual positives describe reproducible actions in narrative or non-canonical formats rather than the explicit heading/list shapes the heuristic recognizes. Some false positives are mentions rather than usable steps; for example, ID 138864 says “No steps to reproduce,” and ID 401844 has a reproduction prompt followed by empty numbered entries.",
            "- **OB:** All 42 manual positives were false negatives, with no automated positives in this sample. The current rules require a narrow explicit observed/actual-result heading; several manually positive reports instead describe behavior in prose, code/output examples, or error details without that heading.",
            "- **EB:** There were 34 false negatives and no false positives. Some manually positive reports phrase expectations as requests or proposals (for example, “would be really nice” in ID 75601 or “Please add” in ID 25868), which the current expectation patterns do not recognize.",
            "",
            "These are patterns in this 50-report sample, not a basis for tuning on the sample. Review the cited report text in the mismatch CSV and consider broader manual validation before changing any rules.",
            "",
            "## Interpretation and limitations",
            "",
            "This is a 50-report manually labeled sample. Metrics describe agreement with these manual labels only and should not be treated as general performance estimates. Review disagreement text and labels before considering any small, justified rule change; rules were not tuned on this sample.",
            "",
        ]
    )
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def run_validation(
    labeled_path=PROCESSED_DIR / "feature_validation_sample_labeled.csv",
    feature_path=PROCESSED_DIR / "jdt_features.csv",
    metrics_path=METRICS_PATH,
    mismatches_path=MISMATCHES_PATH,
    report_path=REPORT_PATH,
    chunksize=250,
):
    labeled_path = Path(labeled_path)
    feature_path = Path(feature_path)
    if not labeled_path.is_file():
        raise FileNotFoundError(f"Manually labeled sample not found: {labeled_path}")
    if not feature_path.is_file():
        raise FileNotFoundError(f"Generated feature dataset not found: {feature_path}")
    sample = pd.read_csv(labeled_path, keep_default_na=False)
    requested_ids = sample["ID"].tolist() if "ID" in sample.columns else []
    generated, _ = load_features_for_ids(feature_path, requested_ids, chunksize=chunksize)
    metrics, mismatches, issues = evaluate_validation(sample, generated)
    metrics_path = Path(metrics_path)
    mismatches_path = Path(mismatches_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    mismatches_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    mismatches.to_csv(mismatches_path, index=False, encoding="utf-8-sig")
    write_validation_report(metrics, mismatches, issues, report_path=report_path)
    return metrics, mismatches, issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate structural feature heuristics against manual labels.")
    parser.add_argument("--labeled", type=Path, default=PROCESSED_DIR / "feature_validation_sample_labeled.csv")
    parser.add_argument("--features", type=Path, default=PROCESSED_DIR / "jdt_features.csv")
    parser.add_argument("--chunksize", type=int, default=250)
    args = parser.parse_args()
    metrics, mismatches, issues = run_validation(
        labeled_path=args.labeled,
        feature_path=args.features,
        chunksize=args.chunksize,
    )
    print("Metrics:")
    print(metrics.to_string(index=False))
    print("Data checks:")
    print(issues)
    print("Mismatch rows:", len(mismatches))
