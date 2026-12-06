import pandas as pd

from src.feature_validation import (
    compare_validation_metrics,
    compute_binary_metrics,
    evaluate_validation,
)


def test_compute_binary_metrics_returns_zero_safe_metrics_and_confusion_counts():
    metrics = compute_binary_metrics([0, 0, 1, 1], [0, 1, 0, 1])

    assert metrics == {
        "n": 4,
        "precision": 0.5,
        "recall": 0.5,
        "f1_score": 0.5,
        "accuracy": 0.5,
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1,
    }
    no_positive_predictions = compute_binary_metrics([0, 0], [0, 0])
    assert no_positive_predictions["precision"] == 0
    assert no_positive_predictions["recall"] == 0
    assert no_positive_predictions["f1_score"] == 0


def test_validation_matches_by_id_and_reports_missing_labels_duplicate_ids_and_mismatches():
    sample = pd.DataFrame(
        [
            {"ID": 20, "Summary": "second", "Description": "report b", "manual_s2r": "1", "manual_ob": "0", "manual_eb": "1"},
            {"ID": 10, "Summary": "first", "Description": "report a", "manual_s2r": "0", "manual_ob": "", "manual_eb": "0"},
            {"ID": 10, "Summary": "duplicate", "Description": "duplicate report", "manual_s2r": "1", "manual_ob": "1", "manual_eb": "1"},
            {"ID": 30, "Summary": "unmatched", "Description": "report c", "manual_s2r": "0", "manual_ob": "0", "manual_eb": "0"},
        ]
    )
    generated = pd.DataFrame(
        [
            {"ID": 20, "Summary": "second", "Description": "report b", "has_s2r": 0, "has_ob": 0, "has_eb": 1},
            {"ID": 10, "Summary": "first", "Description": "report a", "has_s2r": 0, "has_ob": 1, "has_eb": 0},
        ]
    )

    metrics, mismatches, issues = evaluate_validation(sample, generated)

    s2r = metrics.loc[metrics["feature"] == "has_s2r"].iloc[0]
    assert s2r["n"] == 1
    assert int(s2r["fn"]) == 1
    assert issues["sample_duplicate_ids"] == ["10"]
    assert issues["unmatched_sample_ids"] == ["30"]
    assert issues["missing_manual_labels"]["manual_ob"] == 1
    assert len(mismatches) == 1
    assert mismatches.iloc[0]["ID"] == 20
    assert mismatches.iloc[0]["summary"] == "second"


def test_validation_uses_each_feature_manual_label_and_excludes_missing_label_from_metric():
    sample = pd.DataFrame(
        [
            {"ID": 1, "Summary": "a", "Description": "text a", "manual_s2r": "1", "manual_ob": "", "manual_eb": "0"},
            {"ID": 2, "Summary": "b", "Description": "text b", "manual_s2r": "0", "manual_ob": "1", "manual_eb": "1"},
        ]
    )
    generated = pd.DataFrame(
        [
            {"ID": 1, "Summary": "a", "Description": "text a", "has_s2r": 1, "has_ob": 0, "has_eb": 0},
            {"ID": 2, "Summary": "b", "Description": "text b", "has_s2r": 0, "has_ob": 1, "has_eb": 1},
        ]
    )

    metrics, _, issues = evaluate_validation(sample, generated)

    assert metrics.set_index("feature").loc["has_s2r", "n"] == 2
    assert metrics.set_index("feature").loc["has_ob", "n"] == 1
    assert metrics.set_index("feature").loc["has_eb", "n"] == 2
    assert issues["missing_manual_labels"]["manual_ob"] == 1


def test_compare_validation_metrics_reports_improved_minus_baseline_deltas():
    baseline = pd.DataFrame(
        [{"feature": "has_s2r", "n": 2, "precision": 0.5, "recall": 0.5, "f1_score": 0.5, "accuracy": 0.5,
          "tn": 1, "fp": 1, "fn": 1, "tp": 1}]
    )
    improved = pd.DataFrame(
        [{"feature": "has_s2r", "n": 2, "precision": 1.0, "recall": 0.5, "f1_score": 2 / 3, "accuracy": 0.75,
          "tn": 1, "fp": 0, "fn": 1, "tp": 1}]
    )

    comparison = compare_validation_metrics(baseline, improved).iloc[0]

    assert comparison["precision_delta"] == 0.5
    assert comparison["recall_delta"] == 0
    assert comparison["f1_score_delta"] == 2 / 3 - 0.5
    assert comparison["accuracy_delta"] == 0.25
