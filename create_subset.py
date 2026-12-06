
import numpy as np
import pandas as pd

from src.config import JDT_SUBSET_PATH, RANDOM_SEED, RAW_DIR

SOURCE = RAW_DIR / "JDT_dataset_issues.csv"
OUTPUT = JDT_SUBSET_PATH
SAMPLE_SIZE = 10_000
CHUNK_SIZE = 10_000


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE}")
    print("Reading dataset in chunks...")
    chunks = []

    for chunk in pd.read_csv(
        SOURCE, chunksize=CHUNK_SIZE, low_memory=False
    ):
        required = ["ID", "Summary", "Description", "Severity"]
        missing = [col for col in required if col not in chunk.columns]

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        chunk["Description"] = (
            chunk["Description"].fillna("").astype(str).str.strip()
        )
        chunk["Summary"] = (
            chunk["Summary"].fillna("").astype(str).str.strip()
        )
        chunk["Severity"] = (
            chunk["Severity"].fillna("").astype(str).str.strip()
        )

        chunk = chunk[
            chunk["ID"].notna()
            & chunk["Description"].ne("")
            & chunk["Severity"].ne("")
        ]

        chunks.append(chunk)

    if not chunks:
        raise ValueError("No usable reports found.")

    df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(subset="ID", keep="first").reset_index(drop=True)

    print(f"Usable unique reports: {len(df):,}")

    if len(df) < SAMPLE_SIZE:
        raise ValueError(f"Fewer than {SAMPLE_SIZE} usable reports.")

    # Calculate proportional sample sizes using NumPy.
    counts = df["Severity"].value_counts()
    exact_sizes = counts / len(df) * SAMPLE_SIZE
    sample_sizes = np.floor(exact_sizes).astype(int)

    # Allocate remaining rows to classes with the largest fractions.
    remaining = SAMPLE_SIZE - int(sample_sizes.sum())
    fractions = (exact_sizes - sample_sizes).sort_values(ascending=False)

    for severity in fractions.index[:remaining]:
        sample_sizes.loc[severity] += 1

    sampled_groups = []

    for severity, group in df.groupby("Severity", sort=True):
        n = int(sample_sizes.loc[severity])
        if n:
            sampled_groups.append(
                group.sample(n=n, random_state=RANDOM_SEED)
            )

    subset = pd.concat(sampled_groups, ignore_index=True)
    subset = subset.sample(
        frac=1, random_state=RANDOM_SEED
    ).reset_index(drop=True)

    if len(subset) != SAMPLE_SIZE:
        raise ValueError(f"Expected 10,000 rows, got {len(subset)}.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(OUTPUT, index=False)

    # Verify the saved file's essential columns and row count.
    check = pd.read_csv(
        OUTPUT, usecols=["ID", "Description", "Severity"]
    )

    print(f"\nSubset created: {OUTPUT}")
    print("Rows:", len(check))
    print("\nSeverity distribution:")
    print(check["Severity"].value_counts())
    print("\nEmpty descriptions:",
          check["Description"].fillna("").astype(str).str.strip().eq("").sum())
    print("Duplicate IDs:", check["ID"].duplicated().sum())
    print("\nValidation complete.")


if __name__ == "__main__":
    main()
