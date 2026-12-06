import pandas as pd
import pytest

from src.modeling import build_quality_pipeline, build_text_baseline_pipeline, compute_metrics, split_data


def test_model_builders_compile():
    baseline = build_text_baseline_pipeline(max_features=100)
    quality = build_quality_pipeline(max_features=100)
    assert baseline is not None
    assert quality is not None


def test_compute_metrics_value_ranges():
    metrics = compute_metrics(["normal", "major", "normal"], ["normal", "major", "major"])
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["weighted_f1"] <= 1


def test_split_data_raises_for_classes_with_one_row():
    df = pd.DataFrame(
        {
            "severity": ["normal", "major", "normal"],
            "text": ["alpha", "beta", "gamma"],
        }
    )

    with pytest.raises(ValueError, match="fewer than 2"):
        split_data(df, target_col="severity")


def test_model_builders_use_multiclass_capable_logistic_regression():
    baseline = build_text_baseline_pipeline(max_features=100)
    quality = build_quality_pipeline(max_features=100)

    assert baseline.named_steps["clf"].solver == "lbfgs"
    assert quality.named_steps["clf"].solver == "lbfgs"
