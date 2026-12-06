import json

import pandas as pd

from src.config import DEFAULT_MAX_RECORDS, DEFAULT_PRODUCT, FIGURES_DIR, PROCESSED_DIR, RANDOM_SEED, RAW_DIR
from src.data_cleaning import clean_bug_dataframe, save_cleaned_dataset, save_quality_summary
from src.data_collection import build_raw_dataset
from src.feature_engineering import add_structural_features, describe_rules, save_feature_summary
from src.modeling import split_data, train_and_evaluate_models
from src.plotting import plot_confusion_matrix, plot_severity_distribution
from src.utils import assert_minimum_class_size, assert_no_label_leakage


def prepare_modeling_dataframe(df):
    if "description" not in df.columns:
        raise ValueError("Input dataframe must contain a 'description' column.")

    df = df.copy()
    mask = df["description"].fillna("").astype(str).str.strip().ne("")
    dropped_count = int((~mask).sum())
    if dropped_count:
        print(f"Dropped {dropped_count} rows with empty description.")
    df = df.loc[mask].copy()
    df["text"] = (
        df["summary"].fillna("").astype(str).str.strip()
        + " "
        + df["description"].fillna("").astype(str).str.strip()
    ).str.replace(r"\s+", " ", regex=True).str.strip()
    return df, {"dropped_empty_description_rows": dropped_count}


def run_pipeline(skip_collection=False, product=DEFAULT_PRODUCT, max_records=DEFAULT_MAX_RECORDS, random_seed=RANDOM_SEED):
    raw_path = RAW_DIR / "eclipse_bugs.csv"
    if not raw_path.exists():
        if skip_collection:
            raise FileNotFoundError(
                f"Raw dataset not found at {raw_path}. Run without --skip-collection or provide the raw CSV."
            )
        build_raw_dataset(product=product, max_records=max_records)

    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    non_empty_description_count = int(df["description"].fillna("").astype(str).str.strip().ne("").sum())
    if non_empty_description_count < 500:
        raise ValueError("Not enough rows with descriptions. Run the description download first.")

    df, quality_summary = clean_bug_dataframe(df)
    save_cleaned_dataset(df)
    quality_summary["dropped_empty_description_rows"] = 0
    quality_summary["dropped_empty_description_reason"] = "not yet filtered"

    modeling_df, dropped_summary = prepare_modeling_dataframe(df)
    quality_summary["dropped_empty_description_rows"] = dropped_summary["dropped_empty_description_rows"]
    quality_summary["dropped_empty_description_reason"] = "empty description removed before modeling"

    if modeling_df.empty:
        raise ValueError("Not enough rows with descriptions. Run the description download first.")

    assert_no_label_leakage(modeling_df)
    class_counts = modeling_df["severity"].value_counts()
    print(f"Total rows: {len(modeling_df)}")
    print("Class counts:", class_counts.to_dict())

    low_classes = class_counts[class_counts < 10]
    if not low_classes.empty:
        print(f"WARNING: classes with fewer than 10 rows: {low_classes.to_dict()}")
        raise ValueError(f"Classes with fewer than 10 rows: {low_classes.to_dict()}")

    train_df, test_df = split_data(modeling_df, target_col="severity", random_state=random_seed)
    print("Train class counts:", train_df["severity"].value_counts().to_dict())
    print("Test class counts:", test_df["severity"].value_counts().to_dict())

    assert_minimum_class_size(modeling_df, min_rows=10)

    df = add_structural_features(modeling_df)
    df["severity"] = df["severity"].str.lower()

    feature_summary = {
        "manual_annotation_available": False,
        "feature_source": "summary + description text only",
        "detection_rules": describe_rules(),
        "feature_counts": {
            "has_S2R": int(df["has_S2R"].sum()),
            "has_OB": int(df["has_OB"].sum()),
            "has_EB": int(df["has_EB"].sum()),
        },
        "n_reports": int(len(df)),
    }
    save_feature_summary(feature_summary)

    results = train_and_evaluate_models(df, text_col="text", group_col=None, random_seed=random_seed)
    test_df = results["test_df"]
    labels = sorted(df["severity"].unique().tolist())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    plot_severity_distribution(df, FIGURES_DIR / "severity_distribution.png")
    plot_confusion_matrix(test_df["severity"], test_df["baseline_pred"], labels, FIGURES_DIR / "baseline_confusion_matrix.png", "Baseline confusion matrix")
    plot_confusion_matrix(test_df["severity"], test_df["quality_pred"], labels, FIGURES_DIR / "quality_confusion_matrix.png", "Quality-aware confusion matrix")

    with open(PROCESSED_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(results["metrics"], f, ensure_ascii=False, indent=2)

    save_quality_summary(quality_summary, PROCESSED_DIR / "data_quality_summary.json")

    return results