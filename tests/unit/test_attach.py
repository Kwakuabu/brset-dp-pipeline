"""Tests for brset_dp_pipeline.fairness.attach -- demographics attached
AFTER prediction, never used to refit (Problem A)."""

import pandas as pd

from brset_dp_pipeline.fairness.attach import attach_group_labels
from brset_dp_pipeline.fairness.taxonomy import build_fairness_groups


def test_attach_preserves_all_prediction_rows():
    oof_df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p2", "p3"],
            "y_true": [0, 1, 0],
            "y_pred": [0, 1, 1],
        }
    )
    patient_df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p2", "p3"],
            "patient_sex_binary": [1, 0, 1],
            "diabetes_int": [0, 1, 0],
            "patient_age_scaled": [0.3, 0.55, 0.7],
        }
    ).set_index("patient_group_id", drop=False)

    schemes = build_fairness_groups(patient_df)
    merged = attach_group_labels(oof_df, schemes["sex"].labels, "sex")

    assert len(merged) == len(oof_df)
    assert "sex" in merged.columns
    assert merged.loc[merged.patient_group_id == "p1", "sex"].iloc[0] == "Male"
    assert merged.loc[merged.patient_group_id == "p2", "sex"].iloc[0] == "Female"


def test_attach_does_not_mutate_prediction_values():
    oof_df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p2"],
            "y_true": [1, 0],
            "y_pred": [1, 0],
        }
    )
    patient_df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p2"],
            "patient_sex_binary": [1, 0],
            "diabetes_int": [1, 0],
            "patient_age_scaled": [0.4, 0.6],
        }
    ).set_index("patient_group_id", drop=False)
    schemes = build_fairness_groups(patient_df)
    merged = attach_group_labels(oof_df, schemes["sex"].labels, "sex")
    pd.testing.assert_series_equal(merged["y_true"], oof_df["y_true"])
    pd.testing.assert_series_equal(merged["y_pred"], oof_df["y_pred"])


def test_attach_supports_repeated_predictions_per_patient():
    """Multiple OOF rows per patient (e.g. multiple noise replicates)
    must all receive the same group label."""
    oof_df = pd.DataFrame(
        {
            "patient_group_id": ["p1", "p1", "p1"],
            "replicate_idx": [0, 1, 2],
            "y_true": [1, 1, 1],
            "y_pred": [1, 0, 1],
        }
    )
    patient_df = pd.DataFrame(
        {
            "patient_group_id": ["p1"],
            "patient_sex_binary": [0],
            "diabetes_int": [1],
            "patient_age_scaled": [0.65],
        }
    ).set_index("patient_group_id", drop=False)
    schemes = build_fairness_groups(patient_df)
    merged = attach_group_labels(oof_df, schemes["age_band"].labels, "age_band")
    assert len(merged) == 3
    assert (merged["age_band"] == "60+").all()
