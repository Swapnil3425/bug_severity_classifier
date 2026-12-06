
from collections import Counter

import pandas as pd

from src.config import RAW_DIR

SOURCE = RAW_DIR / "JDT_dataset_issues.csv"
CHUNK_SIZE = 10_000


def main():
    """Validate the raw JDT issue CSV in chunks and print summary counts."""
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE}")
    total_rows = 0
    empty_descriptions = 0
    missing_severity = 0
    missing_ids = 0
    severity_counts = Counter()
    seen_ids = set()
    duplicate_ids = 0

    print("Validating dataset in chunks...")

    for chunk in pd.read_csv(
        SOURCE,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        total_rows += len(chunk)

        descriptions = chunk["Description"].fillna("").astype(str).str.strip()
        empty_descriptions += descriptions.eq("").sum()

        missing_severity += chunk["Severity"].isna().sum()
        missing_ids += chunk["ID"].isna().sum()

        severity_counts.update(
            chunk["Severity"].dropna().astype(str).str.strip()
        )

        ids = chunk["ID"].dropna().astype(str)
        duplicate_ids += ids.isin(seen_ids).sum()
        seen_ids.update(ids)

        if total_rows % 100_000 < CHUNK_SIZE:
            print(f"Processed {total_rows:,} rows...")

    print("\n===== FULL DATASET REPORT =====")
    print("Total rows:", f"{total_rows:,}")
    print("Empty descriptions:", f"{empty_descriptions:,}")
    print("Missing severity:", f"{missing_severity:,}")
    print("Missing IDs:", f"{missing_ids:,}")
    print("Duplicate IDs:", f"{duplicate_ids:,}")
    print("\nSeverity distribution:")

    for severity, count in severity_counts.most_common():
        print(f"{severity}: {count:,}")

    print("\nValidation complete.")


if __name__ == "__main__":
    main()
