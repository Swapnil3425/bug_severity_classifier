import pandas as pd

from src.data_cleaning import clean_bug_dataframe


def test_clean_bug_dataframe_rejects_missing_columns():
    df = pd.DataFrame({"bug_id": [1], "summary": ["x"], "description": ["y"]})
    try:
        clean_bug_dataframe(df)
        assert False, "Expected ValueError for missing columns"
    except ValueError:
        pass


def test_clean_bug_dataframe_removes_invalid_label_and_duplicates():
    df = pd.DataFrame(
        {
            "bug_id": [1, 1, 2],
            "summary": ["Summary 1", "Summary 1", "Summary 2"],
            "description": ["desc 1", "desc 1", "desc 2"],
            "severity": ["normal", "normal", "urgent"],
            "product": ["JDT", "JDT", "JDT"],
            "component": ["Debug", "Debug", "Debug"],
            "creation_time": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "status": ["RESOLVED", "RESOLVED", "VERIFIED"],
        }
    )
    cleaned, summary = clean_bug_dataframe(df)
    assert cleaned["bug_id"].nunique() == 1
    assert "urgent" not in cleaned["severity"].values
    assert summary["invalid_severity_labels"] == ["urgent"]
