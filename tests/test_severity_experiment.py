import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
import pytest

from src.severity_experiment import (
    prepare_experiment_dataframe,
    train_compare_models,
)
from src.systematic_tuning import (
    _build_pipeline,
    _class_weight_comparison,
    _parameter_grid,
)
from src.quality_ensemble_experiment import (
    _build_quality_ensemble,
    _ensemble_search_spaces,
)
from src.feature_ablation_experiment import (
    ABLATION_CONFIGS,
    _ablation_input,
    _build_ablation_pipeline,
)
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold


def _experiment_frame(rows_per_class=20):
    rows = []
    for severity, marker in (("normal", "alpha"), ("major", "bravo")):
        for index in range(rows_per_class):
            rows.append(
                {
                    "ID": f"{severity}-{index}",
                    "Severity": severity,
                    "Summary": f"Report {marker} shared",
                    "Description": f"Shared report body {marker} item {index}",
                    "has_s2r": index % 2,
                    "has_ob": (index // 2) % 2,
                    "has_eb": (index // 3) % 2,
                    "completeness_score": (index % 2) + ((index // 2) % 2) + ((index // 3) % 2),
                    "Status": "RESOLVED",
                    "Priority": "P1",
                }
            )
    return pd.DataFrame(rows)


def test_prepare_experiment_dataframe_uses_only_summary_description_and_engineered_features():
    df = _experiment_frame()
    prepared = prepare_experiment_dataframe(df)

    assert prepared.loc[0, "text"] == "Report alpha shared Shared report body alpha item 0"
    assert "Status" not in prepared.columns
    assert "Priority" not in prepared.columns
    assert prepared["Severity"].tolist() == df["Severity"].tolist()


def test_prepare_experiment_dataframe_rejects_label_text_leakage():
    df = _experiment_frame()
    df.loc[df["Severity"] == "normal", "Description"] = "normal report label leaked"

    with pytest.raises(ValueError, match="Label leakage detected"):
        prepare_experiment_dataframe(df)


def test_train_compare_models_uses_same_stratified_test_reports_for_both_models():
    result = train_compare_models(_experiment_frame(), random_seed=42, test_size=0.2, max_features=100)

    assert len(result["train_ids"]) == 32
    assert len(result["test_ids"]) == 8
    assert set(result["train_ids"]).isdisjoint(result["test_ids"])
    assert result["predictions"]["ID"].tolist() == result["test_ids"]
    assert result["metrics"]["text_baseline"]["macro_f1"] >= 0
    assert result["metrics"]["quality_aware"]["macro_f1"] >= 0
    assert set(result["metrics"]) == {
        "text_baseline",
        "quality_aware",
        "majority_class_baseline",
    }


def test_train_compare_models_rejects_a_severity_class_with_one_row():
    df = _experiment_frame(rows_per_class=10)
    df = df[df["Severity"] == "normal"].copy()
    major_row = _experiment_frame(rows_per_class=10).query("Severity == 'major'").head(1)
    df = pd.concat([df, major_row], ignore_index=True)

    with pytest.raises(ValueError, match="at least 2 rows per severity class"):
        train_compare_models(df, max_features=50)


@pytest.mark.parametrize("quality_aware", [False, True])
@pytest.mark.parametrize("model_type", ["logistic_regression", "linear_svm"])
def test_tuning_pipelines_keep_vectorization_inside_estimator(model_type, quality_aware):
    pipeline = _build_pipeline(model_type, quality_aware, random_seed=42)

    if model_type == "linear_svm":
        classifier = pipeline.named_steps["clf"]
        assert classifier.__class__.__name__ == "LinearSVC"
    else:
        classifier = pipeline.named_steps["clf"]
        assert classifier.__class__.__name__ == "LogisticRegression"
    assert "tfidf" in pipeline.named_steps if not quality_aware else "preprocessor" in pipeline.named_steps


@pytest.mark.parametrize("quality_aware", [False, True])
def test_tuning_grid_has_defined_tfidf_weight_and_c_combinations(quality_aware):
    grid = _parameter_grid("linear_svm", quality_aware)

    assert len(grid) == 3
    assert all(len(configuration["clf__class_weight"]) == 2 for configuration in grid)
    assert all(len(configuration["clf__C"]) == 3 for configuration in grid)
    assert sum(
        len(configuration["clf__class_weight"]) * len(configuration["clf__C"])
        for configuration in grid
    ) == 18


def test_class_weight_comparison_reports_best_training_cv_score_per_strategy():
    cv_results = pd.DataFrame(
        [
            {"modality": "text_only", "model_type": "linear_svm", "clf__class_weight": None, "mean_test_score": 0.2},
            {"modality": "text_only", "model_type": "linear_svm", "clf__class_weight": None, "mean_test_score": 0.3},
            {"modality": "text_only", "model_type": "linear_svm", "clf__class_weight": "balanced", "mean_test_score": 0.4},
        ]
    )

    summary = _class_weight_comparison(cv_results).set_index("class_weight")

    assert summary.loc["none", "best_mean_macro_f1"] == 0.3
    assert summary.loc["balanced", "best_mean_macro_f1"] == 0.4


def test_quality_voting_ensemble_uses_lr_and_linear_svm_base_pipelines():
    ensemble = _build_quality_ensemble(
        "voting",
        random_seed=42,
        voting_weights=[2, 1],
        tfidf_config={"max_features": 100, "ngram_range": (1, 2), "min_df": 1},
    )

    assert isinstance(ensemble, VotingClassifier)
    assert ensemble.voting == "soft"
    assert ensemble.weights == [2, 1]
    assert [name for name, _ in ensemble.estimators] == ["lr", "svm"]
    assert ensemble.estimators[0][1].named_steps["clf"].C == 2.0
    assert ensemble.estimators[0][1].named_steps["clf"].class_weight == "balanced"
    calibrated_svm = ensemble.estimators[1][1]
    assert isinstance(calibrated_svm, CalibratedClassifierCV)
    assert calibrated_svm.estimator.named_steps["clf"].C == 0.5
    assert calibrated_svm.estimator.named_steps["clf"].class_weight == "balanced"


def test_quality_stacking_uses_stratified_oof_decision_scores():
    ensemble = _build_quality_ensemble(
        "stacking",
        random_seed=42,
        meta_c=0.5,
        stacking_folds=3,
        tfidf_config={"max_features": 100, "ngram_range": (1, 2), "min_df": 1},
    )
    frame = _experiment_frame(rows_per_class=9)
    X = frame.assign(text=frame["Summary"] + " " + frame["Description"])[
        ["text", "has_s2r", "has_ob", "has_eb", "completeness_score"]
    ]

    assert isinstance(ensemble, StackingClassifier)
    assert isinstance(ensemble.cv, StratifiedKFold)
    assert ensemble.cv.n_splits == 3
    assert ensemble.stack_method == "decision_function"
    assert all(
        "preprocessor" in estimator.named_steps
        for _, estimator in ensemble.estimators
    )

    ensemble.fit(X, frame["Severity"])
    oof_meta_features = ensemble.transform(X)
    assert oof_meta_features.shape[0] == len(frame)
    assert ensemble.stack_method_ == ["decision_function", "decision_function"]
    scores_per_estimator = len(ensemble.classes_) if len(ensemble.classes_) > 2 else 1
    assert oof_meta_features.shape[1] == 2 * scores_per_estimator
    assert all(
        estimator.classes_.tolist() == list(range(len(ensemble.classes_)))
        for estimator in ensemble.estimators_
    )
    meta_codes = ensemble.final_estimator_.predict(oof_meta_features).astype(int)
    decoded_predictions = ensemble.classes_[meta_codes]
    assert decoded_predictions.tolist() == ensemble.predict(X).tolist()


def test_ablation_defines_the_five_requested_feature_configurations():
    assert ABLATION_CONFIGS == {
        "text_only": [],
        "text_plus_s2r": ["has_s2r"],
        "text_plus_ob": ["has_ob"],
        "text_plus_eb": ["has_eb"],
        "text_plus_all_structural": [
            "has_s2r",
            "has_ob",
            "has_eb",
            "completeness_score",
        ],
    }


def test_ablation_pipelines_fit_tfidf_in_pipeline_and_use_only_selected_features():
    frame = _experiment_frame()
    frame["text"] = frame["Summary"] + " " + frame["Description"]
    for name, features in ABLATION_CONFIGS.items():
        pipeline = _build_ablation_pipeline(
            features,
            random_seed=42,
        )
        selected_input = _ablation_input(frame, features)
        assert pipeline.named_steps["clf"].C == 0.5
        assert pipeline.named_steps["clf"].class_weight == "balanced"
        if features:
            assert "preprocessor" in pipeline.named_steps
            assert selected_input.columns.tolist() == ["text"] + features
        else:
            assert "tfidf" in pipeline.named_steps
            assert selected_input.name == "text"


def test_ensemble_search_spaces_only_select_weights_or_meta_regularization():
    grids = _ensemble_search_spaces()

    assert grids["voting"]["weights"] == [[1, 1], [2, 1], [1, 2]]
    assert grids["stacking"]["final_estimator__C"] == [0.1, 1.0, 10.0]
