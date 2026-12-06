import pandas as pd
import pytest

from src.feature_engineering import (
    add_structural_features,
    detect_has_EB,
    detect_has_OB,
    detect_has_S2R,
    normalize_text,
)


def test_structural_feature_rules():
    assert detect_has_S2R("Steps to reproduce: open workspace, then click Run") is True
    assert detect_has_OB("Observed behavior: the editor shows a blank view") is True
    assert detect_has_EB("Expected behavior: the editor should display the results") is True

    assert detect_has_S2R("the program crashes") is False
    assert detect_has_OB("the editor crashes with an exception") is False
    assert detect_has_EB("the result is unexpected") is False


def test_structural_sections_accept_case_punctuation_and_linebreak_variations():
    assert detect_has_S2R("STEPS TO REPRODUCE:\n1) Open the project\n2) Select Run") is True
    assert detect_has_S2R(r"Steps to reproduce:\n1. Open the project\n2. Select Run") is True
    assert detect_has_OB("  Actual result -\n  the dialog remains open.") is True
    assert detect_has_EB("Expected Results:\nThe dialog closes after saving.") is True


def test_s2r_requires_evidence_and_rejects_negated_reproduction():
    assert detect_has_S2R("Steps to reproduce") is False
    assert detect_has_S2R("unable to reproduce the issue") is False
    assert detect_has_S2R("No steps to reproduce:") is False
    assert detect_has_S2R("Steps to reproduce: N/A") is False
    assert detect_has_S2R("1. Open the app") is False
    assert detect_has_S2R("1. Open the app\n2. Click Save") is True


def test_s2r_detects_natural_language_action_sequences():
    assert detect_has_S2R("Open the project, then select Run to reproduce the issue.") is True
    assert detect_has_S2R("Create a project. Next, open its properties and save.") is True
    assert detect_has_S2R("I would like the project to open, then save automatically.") is False


def test_missing_or_generic_sections_do_not_count_as_completeness():
    assert detect_has_OB("Observed behavior") is False
    assert detect_has_OB("what happens") is False
    assert detect_has_EB("Expected behavior") is False
    assert detect_has_EB("unexpected behavior from the editor") is False
    assert detect_has_OB("there was an error in the build") is False


def test_ob_detects_natural_language_observed_outcomes_without_generic_symptom_matches():
    assert detect_has_OB("When I save the file, the editor displays a blank view.") is True
    assert detect_has_OB("I get an error message after starting the compiler.") is True
    assert detect_has_OB("It reports: 1. ERROR in project X.") is True
    assert detect_has_OB("There is no search result for the selected declaration.") is True
    assert detect_has_OB("The validation logic is wrong.") is True
    assert detect_has_OB("The program crashes.") is False
    assert detect_has_OB("The report mentions an error in an unrelated example.") is False


def test_eb_detects_request_and_proposal_forms_with_desired_content():
    assert detect_has_EB("Please add a way to compare the two files.") is True
    assert detect_has_EB("It would be really nice to have a structured compare view.") is True
    assert detect_has_EB("I would like to see the complete result.") is True
    assert detect_has_EB("The validation should ensure that the target is compatible.") is True
    assert detect_has_EB("The word expected appears in this unrelated sentence.") is False


@pytest.mark.parametrize("value", [None, float("nan"), 17, [], {}])
def test_empty_and_malformed_text_is_handled_safely(value):
    assert detect_has_S2R(value) is False
    assert detect_has_OB(value) is False
    assert detect_has_EB(value) is False


def test_add_structural_features_preserves_original_fields_and_uses_only_report_text():
    df = pd.DataFrame(
        [
            {
                "ID": 42,
                "Severity": "critical",
                "Summary": "Export fails",
                "Description": "Expected behavior: the file should be created.",
                "Comments": "Steps to reproduce: secret post-report note",
                "Status": "RESOLVED",
            }
        ]
    )

    result = add_structural_features(df)

    assert result.loc[0, "ID"] == 42
    assert result.loc[0, "Severity"] == "critical"
    assert result.loc[0, "Summary"] == df.loc[0, "Summary"]
    assert result.loc[0, "Description"] == df.loc[0, "Description"]
    assert result.loc[0, "text"] == "Export fails Expected behavior: the file should be created."
    assert result.loc[0, "has_s2r"] == 0
    assert result.loc[0, "has_ob"] == 0
    assert result.loc[0, "has_eb"] == 1
    assert result.loc[0, "completeness_score"] == 1


def test_completeness_score_is_the_sum_of_binary_features_from_zero_to_three():
    df = pd.DataFrame(
        {
            "Summary": ["No cues", "Steps to reproduce: open it", "Observed behavior: it stays open", "All sections"],
            "Description": [
                "Plain report text.",
                "",
                "",
                "Steps to reproduce: open it\nObserved behavior: the view stays open\nExpected behavior: the view should close",
            ],
            "Severity": ["normal", "major", "minor", "critical"],
        }
    )

    result = add_structural_features(df)

    assert result["completeness_score"].tolist() == [0, 1, 1, 3]
    assert result["completeness_score"].between(0, 3).all()
    assert all(result[column].isin([0, 1]).all() for column in ("has_s2r", "has_ob", "has_eb"))


def test_empty_summary_and_description_leave_combined_text_empty():
    df = pd.DataFrame(
        [
            {
                "ID": 42,
                "Summary": None,
                "Description": float("nan"),
                "Severity": "normal",
                "Product": "JDT",
                "Component": "UI",
                "Status": "OPEN",
            }
        ]
    )

    result = add_structural_features(df)

    assert result.loc[0, "text"] == ""
    assert result.loc[0, "completeness_score"] == 0


def test_feature_calculations_are_independent_of_severity_and_comments():
    first = pd.DataFrame(
        [{"Summary": "Issue", "Description": "Observed behavior: the panel remains open", "Severity": "normal", "Comments": ""}]
    )
    second = first.copy()
    second.loc[0, "Severity"] = "blocker"
    second.loc[0, "Comments"] = "Steps to reproduce: this appeared in a later comment"

    first_result = add_structural_features(first)
    second_result = add_structural_features(second)

    feature_columns = ["text", "has_s2r", "has_ob", "has_eb", "completeness_score"]
    pd.testing.assert_frame_equal(first_result[feature_columns], second_result[feature_columns])


def test_lowercase_input_columns_remain_supported():
    result = add_structural_features(
        pd.DataFrame([{"summary": "Summary", "description": "Expected behavior: it should save"}])
    )

    assert result.loc[0, "text"] == "Summary Expected behavior: it should save"
    assert result.loc[0, "has_eb"] == 1


def test_normalize_text_converts_serialized_linebreaks_without_mutating_source():
    source = r"Steps to reproduce:\n1. Open\n2. Save"

    assert "\n" in normalize_text(source)
    assert source == r"Steps to reproduce:\n1. Open\n2. Save"
