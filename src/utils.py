import json
import re
from pathlib import Path

from src.config import PROJECT_ROOT


def relative_project_path(path):
    """Return a POSIX path relative to PROJECT_ROOT when inside the repo."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_json(data, output_path):
    ensure_parent(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def assert_no_label_leakage(df):
    """Reject severe label leakage when a class name appears in too many texts."""
    if "severity" not in df.columns or "text" not in df.columns:
        raise ValueError("df must contain 'severity' and 'text' columns for label-leakage checks.")

    df = df.copy()
    df["severity"] = df["severity"].fillna("").astype(str).str.strip().str.lower()
    df["text"] = df["text"].fillna("").astype(str).str.strip().str.lower()

    for severity, group in df.groupby("severity", sort=True):
        if group.empty:
            continue
        leak_count = int(
            group["text"].apply(lambda text: bool(re.search(rf"\b{re.escape(severity)}\b", text))).sum()
        )
        leak_ratio = leak_count / len(group)
        if leak_ratio > 0.20:
            raise ValueError(
                f"Label leakage detected for severity '{severity}': {leak_count}/{len(group)} texts contain the label word."
            )


def assert_minimum_class_size(df, min_rows=10):
    """Stop before training when any severity class is too small."""
    if "severity" not in df.columns:
        raise ValueError("df must contain a 'severity' column for class-size checks.")

    counts = df["severity"].fillna("").astype(str).str.strip().str.lower().value_counts()
    low = counts[counts < min_rows]
    if not low.empty:
        low_dict = low.to_dict()
        print(f"WARNING: classes with fewer than {min_rows} rows: {low_dict}")
        raise ValueError(f"Classes with fewer than {min_rows} rows: {low_dict}")
