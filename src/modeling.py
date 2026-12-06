import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_SEED

QUALITY_COLS = ["has_S2R", "has_OB", "has_EB", "completeness_score"]


def build_text_baseline_pipeline(max_features=5000, random_seed=RANDOM_SEED):
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2, lowercase=True, strip_accents="unicode")),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed, solver="lbfgs")),
        ]
    )


def build_quality_pipeline(max_features=5000, random_seed=RANDOM_SEED, quality_cols=None):
    if quality_cols is None:
        quality_cols = QUALITY_COLS

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2, lowercase=True, strip_accents="unicode"),
                "text",
            ),
            ("quality", "passthrough", quality_cols),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=random_seed, solver="lbfgs")),
        ]
    )


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
    }


def split_data(df, target_col, group_col=None, test_size=0.2, random_seed=RANDOM_SEED):
    """
    Stratified train/test split. There is NO non-stratified fallback.
    If a class has fewer than 2 rows, this raises an error so you must decide
    explicitly how to handle that class (e.g. group or exclude it, and document why).
    If group_col is given, all rows of the same group (e.g. duplicate reports of
    one bug) stay on the same side of the split, which prevents duplicate leakage.
    """
    counts = df[target_col].value_counts()
    too_small = counts[counts < 2]
    if len(too_small) > 0:
        raise ValueError(
            "Cannot create a stratified split: these classes have fewer than 2 rows: "
            f"{too_small.to_dict()}. Decide how to handle them before training."
        )

    if group_col is None:
        return train_test_split(
            df, test_size=test_size, stratify=df[target_col], random_state=random_seed
        )

    n_splits = int(round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    train_idx, test_idx = next(sgkf.split(df, df[target_col], groups=df[group_col]))
    return df.iloc[train_idx], df.iloc[test_idx]


def train_and_evaluate_models(df, target_col="severity", text_col="text", group_col=None, random_seed=RANDOM_SEED):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found.")
    if group_col is not None and group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found.")

    df = df.reset_index(drop=True)
    train_df, test_df = split_data(df, target_col, group_col=group_col, random_seed=random_seed)

    cols = [text_col] + QUALITY_COLS

    # Baseline: text only. TF-IDF is fitted inside the pipeline on training data only.
    baseline_model = build_text_baseline_pipeline(random_seed=random_seed)
    baseline_model.fit(train_df[text_col].fillna(""), train_df[target_col])

    # Quality-aware: same text + same split + structural features.
    quality_model = build_quality_pipeline(random_seed=random_seed, quality_cols=QUALITY_COLS)
    quality_model.fit(train_df[cols].copy(), train_df[target_col])

    baseline_pred = baseline_model.predict(test_df[text_col].fillna(""))
    quality_pred = quality_model.predict(test_df[cols].copy())

    baseline_metrics = compute_metrics(test_df[target_col], baseline_pred)
    quality_metrics = compute_metrics(test_df[target_col], quality_pred)

    train_df = train_df.copy()
    test_df = test_df.copy()
    test_df["baseline_pred"] = baseline_pred
    test_df["quality_pred"] = quality_pred

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline_model, MODELS_DIR / "text_only_model.joblib")
    joblib.dump(quality_model, MODELS_DIR / "quality_model.joblib")

    metrics = {
        "baseline": {
            **baseline_metrics,
            "report": classification_report(test_df[target_col], baseline_pred, output_dict=True, zero_division=0),
        },
        "quality_aware": {
            **quality_metrics,
            "report": classification_report(test_df[target_col], quality_pred, output_dict=True, zero_division=0),
        },
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "random_seed": int(random_seed),
        "group_aware_split": group_col is not None,
    }

    return {
        "train_df": train_df,
        "test_df": test_df,
        "baseline_model": baseline_model,
        "quality_model": quality_model,
        "metrics": metrics,
    }