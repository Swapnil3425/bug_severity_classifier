import json

import pandas as pd

from src.config import PROCESSED_DIR, REQUIRED_COLUMNS, VALID_SEVERITIES


def normalize_bug_dataframe(df):
    """Accept either a full bug export or a metadata-only export and standardize it."""
    if df is None or df.empty:
        raise ValueError("Input dataset is empty.")

    normalized = df.copy()
    if "bug_id" not in normalized.columns and "id" in normalized.columns:
        normalized = normalized.rename(columns={"id": "bug_id"})
    if "summary" not in normalized.columns:
        normalized["summary"] = ""
    if "description" not in normalized.columns:
        normalized["description"] = ""
    if "product" not in normalized.columns:
        normalized["product"] = "JDT"
    if "component" not in normalized.columns:
        normalized["component"] = ""
    if "creation_time" not in normalized.columns:
        normalized["creation_time"] = ""
    if "status" not in normalized.columns:
        normalized["status"] = ""

    missing = [col for col in REQUIRED_COLUMNS if col not in normalized.columns]
    if missing:
        raise ValueError(f"Missing required columns after normalization: {missing}")

    normalized["bug_id"] = pd.to_numeric(normalized["bug_id"], errors="coerce")
    normalized = normalized.dropna(subset=["bug_id"]).copy()
    normalized["bug_id"] = normalized["bug_id"].astype(int)

    for col in ["summary", "description", "severity", "product", "component", "creation_time", "status"]:
        normalized[col] = normalized[col].fillna("").astype(str)

    normalized["summary"] = normalized["summary"].str.strip()
    normalized["description"] = normalized["description"].str.strip()
    normalized["severity"] = normalized["severity"].str.strip().str.lower()
    return normalized


def validate_bug_dataframe(df):
    df = normalize_bug_dataframe(df)
    return df


def clean_bug_dataframe(df):
    df = validate_bug_dataframe(df)

    duplicate_bug_ids = df["bug_id"].duplicated().sum()
    duplicate_text_mask = df[["summary", "description"]].fillna("").astype(str).agg(
        lambda row: " ".join(row).strip().lower(), axis=1
    )
    duplicate_text_count = duplicate_text_mask.duplicated().sum()

    valid_mask = df["severity"].isin(VALID_SEVERITIES)
    invalid_severity_labels = sorted(df.loc[~valid_mask, "severity"].unique().tolist())
    if invalid_severity_labels:
        df = df.loc[valid_mask].copy()

    df = df.drop_duplicates(subset="bug_id", keep="first").reset_index(drop=True)

    summary_stats = {
        "total_records": int(len(df)),
        "unique_bug_ids": int(df["bug_id"].nunique()),
        "duplicate_bug_ids": int(duplicate_bug_ids),
        "duplicate_report_text": int(duplicate_text_count),
        "empty_summary": int((df["summary"].fillna("") == "").sum()),
        "empty_description": int((df["description"].fillna("") == "").sum()),
        "severity_counts": df["severity"].value_counts().to_dict(),
        "invalid_severity_labels": invalid_severity_labels,
    }
    return df, summary_stats


def save_cleaned_dataset(df, output_path=None):
    if output_path is None:
        output_path = PROCESSED_DIR / "eclipse_bugs_clean.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def save_quality_summary(summary, output_path=None):
    if output_path is None:
        output_path = PROCESSED_DIR / "data_quality_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return output_path
