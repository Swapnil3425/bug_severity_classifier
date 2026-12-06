import pandas as pd
import pytest

from src.pipeline import prepare_modeling_dataframe
from src.utils import assert_minimum_class_size, assert_no_label_leakage


def test_prepare_modeling_dataframe_drops_empty_descriptions_and_avoids_metadata_text():
    df = pd.DataFrame(
        {
            "bug_id": [1, 2, 3],
            "summary": ["Crash in editor", "Window issue", "Sorting bug"],
            "description": ["The editor crashes after save.", "", "The list order is wrong."],
            "severity": ["normal", "major", "normal"],
            "product": ["JDT", "JDT", "JDT"],
            "component": ["UI", "UI", "UI"],
            "creation_time": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "status": ["RESOLVED", "OPEN", "VERIFIED"],
        }
    )

    model_df, report = prepare_modeling_dataframe(df)

    assert report["dropped_empty_description_rows"] == 1
    assert len(model_df) == 2
    assert all("jdt" not in text.lower() for text in model_df["text"])
    assert all("ui" not in text.lower() for text in model_df["text"])
    assert all("resolved" not in text.lower() for text in model_df["text"])


def test_assert_no_label_leakage_raises_for_leaky_text():
    df = pd.DataFrame(
        {
            "severity": ["normal"] * 5,
            "text": [
                "normal issue report",
                "normal crash occurs",
                "normal output is wrong",
                "this is expected behavior",
                "normal trace shown",
            ],
        }
    )

    with pytest.raises(ValueError, match="Label leakage detected"):
        assert_no_label_leakage(df)


def test_assert_minimum_class_size_raises_for_tiny_classes():
    df = pd.DataFrame({
        "severity": ["normal"] * 10 + ["major"] * 5,
    })

    with pytest.raises(ValueError, match="fewer than 10 rows"):
        assert_minimum_class_size(df, min_rows=10)
