import pandas as pd
import pytest

from src.data_collection import build_raw_dataset, fetch_bug_description


def test_fetch_bug_description_uses_first_available_comment_when_count_missing(monkeypatch):
    payload = {
        "bugs": {
            "42": {
                "comments": [
                    {"text": "Initial report text", "count": 1},
                    {"text": "Follow-up comment", "count": 1},
                ]
            }
        }
    }

    monkeypatch.setattr("src.data_collection.get_json", lambda *args, **kwargs: payload)

    bug_id, text = fetch_bug_description(42)

    assert bug_id == 42
    assert text == "Initial report text"


def test_build_raw_dataset_matches_descriptions_by_bug_id_even_when_keys_are_strings(monkeypatch, tmp_path):
    metadata_df = pd.DataFrame(
        [
            {"id": 101, "summary": "Summary 101", "severity": "normal", "product": "JDT", "component": "UI", "creation_time": "2024-01-01T00:00:00Z", "status": "OPEN"},
            {"id": 202, "summary": "Summary 202", "severity": "major", "product": "JDT", "component": "Debug", "creation_time": "2024-01-02T00:00:00Z", "status": "VERIFIED"},
        ]
    )

    monkeypatch.setattr("src.data_collection.RAW_DIR", tmp_path)
    monkeypatch.setattr("src.data_collection.fetch_bug_metadata", lambda product, max_records, batch_size=100: metadata_df)
    monkeypatch.setattr(
        "src.data_collection.fetch_descriptions_for_bug_ids",
        lambda bug_ids, workers=8, sleep_seconds=0.05: {"101": "Actual description text for bug 101", "202": "Actual description text for bug 202"},
    )

    result = build_raw_dataset(product="JDT", max_records=2, min_descriptions=0)

    assert (tmp_path / "eclipse_bugs.csv").is_file()
    assert (tmp_path / "collection_log.json").is_file()
    assert result.loc[result["bug_id"] == 101, "description"].iat[0] == "Actual description text for bug 101"
    assert result.loc[result["bug_id"] == 202, "description"].iat[0] == "Actual description text for bug 202"


def test_build_raw_dataset_raises_when_description_coverage_is_too_low(monkeypatch):
    metadata_df = pd.DataFrame(
        [{"id": i, "summary": f"Summary {i}", "severity": "normal", "product": "JDT", "component": "UI", "creation_time": "2024-01-01T00:00:00Z", "status": "OPEN"} for i in range(5)]
    )

    monkeypatch.setattr("src.data_collection.fetch_bug_metadata", lambda product, max_records, batch_size=100: metadata_df)
    monkeypatch.setattr(
        "src.data_collection.fetch_descriptions_for_bug_ids",
        lambda bug_ids, workers=8, sleep_seconds=0.05: {int(bug_id): "" for bug_id in bug_ids},
    )

    with pytest.raises(RuntimeError, match="Insufficient real descriptions"):
        build_raw_dataset(product="JDT", max_records=5, min_descriptions=1)
