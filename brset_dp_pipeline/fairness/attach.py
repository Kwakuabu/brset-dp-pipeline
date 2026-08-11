"""Attach demographic group labels to predictions AFTER prediction.

This is the mechanical enforcement point for Problem A's core
requirement: "Attach demographic attributes to those predictions only
after prediction." Nothing in this module ever refits a model or
regenerates a prediction -- it only merges a label column onto an
already-produced out-of-fold predictions dataframe (e.g.
brset_dp_pipeline.evaluation.oof_runner.run_outer_cv output, or the
Track 1 / Track 2 equivalents), keyed by patient_group_id.
"""

import pandas as pd


def attach_group_labels(
    oof_df: pd.DataFrame,
    group_labels: pd.Series,
    scheme_name: str,
    patient_id_col: str = "patient_group_id",
) -> pd.DataFrame:
    """group_labels: a Series indexed by patient_group_id (i.e.
    GroupScheme.labels from brset_dp_pipeline.fairness.taxonomy,
    computed on a patient_df that was .set_index(patient_id_col)
    beforehand). Left join: prediction rows are never dropped or
    regenerated; unmatched patients get a null group label, which
    downstream taxonomy.assert_exhaustive_and_mutually_exclusive will
    catch rather than silently ignore."""
    labels_df = (
        group_labels.rename(scheme_name).rename_axis(patient_id_col).reset_index()
    )
    return oof_df.merge(
        labels_df, on=patient_id_col, how="left", validate="many_to_one"
    )
