import pandas as pd
import pytest

from scripts.generate_result_visualizations import (
    calculate_feature_deltas,
    select_model_performance,
)


def test_model_performance_selection_uses_current_tuned_models_and_ensembles():
    tuning = pd.DataFrame(
        [
            {"model": name, "accuracy": 0.5, "macro_f1": 0.2, "weighted_f1": 0.4}
            for name in [
                "text_only_logistic_regression",
                "text_only_linear_svm",
                "quality_aware_logistic_regression",
                "quality_aware_linear_svm",
                "original_phase4_text_baseline",
            ]
        ]
    )
    ensembles = pd.DataFrame(
        [
            {"model": name, "accuracy": 0.5, "macro_f1": 0.2, "weighted_f1": 0.4}
            for name in [
                "quality_aware_voting_ensemble",
                "quality_aware_stacking_ensemble",
                "tuned_text_only_linear_svm",
            ]
        ]
    )

    selected = select_model_performance(tuning, ensembles)

    assert selected["model"].tolist() == [
        "text_only_logistic_regression",
        "text_only_linear_svm",
        "quality_aware_logistic_regression",
        "quality_aware_linear_svm",
        "quality_aware_voting_ensemble",
        "quality_aware_stacking_ensemble",
    ]


def test_feature_contribution_deltas_are_calculated_from_ablation_macro_f1():
    metrics = pd.DataFrame(
        [
            {"model": "text_only", "macro_f1": 0.30},
            {"model": "text_plus_s2r", "macro_f1": 0.29},
            {"model": "text_plus_ob", "macro_f1": 0.31},
            {"model": "text_plus_eb", "macro_f1": 0.30},
        ]
    )

    deltas = calculate_feature_deltas(metrics)

    assert deltas.to_dict() == pytest.approx(
        {
            "text_plus_s2r": -0.01,
            "text_plus_ob": 0.01,
            "text_plus_eb": 0.0,
        }
    )
