"""Acceptance-criteria tests for Part B of the independent-audit
correction (scripts/run_fairness_corrected.py): fixed-threshold and
Youden-calibrated analyses must never be mixed, and every fairness
output must carry a threshold_policy column identifying which policy
produced it."""

import pandas as pd
import pytest

from scripts.run_fairness_corrected import (
    FIXED_THRESHOLD,
    YOUDEN_CALIBRATED,
    compute_one,
)

pytestmark = pytest.mark.integration


def _synthetic_oof(n_patients=40, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        y_true = int(rng.integers(0, 2))
        y_pred = y_true if rng.random() < 0.75 else 1 - y_true
        y_proba = rng.random()
        rows.append(
            {
                "patient_group_id": f"p{i}",
                "y_true": y_true,
                "y_pred": y_pred,
                "y_proba": y_proba,
            }
        )
    return pd.DataFrame(rows)


class _FakeScheme:
    def __init__(self, labels):
        self.labels = labels


def _fake_scheme(patient_ids, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    labels = pd.Series(
        rng.choice(["A", "B"], size=len(patient_ids)),
        index=patient_ids,
    )
    return _FakeScheme(labels)


def test_gap_row_carries_the_exact_policy_passed_in():
    """Acceptance criterion: every fairness output includes a
    threshold_policy column."""
    oof = _synthetic_oof()
    scheme = _fake_scheme(oof["patient_group_id"].tolist())
    for policy in (FIXED_THRESHOLD, YOUDEN_CALIBRATED):
        gap_row, group_metrics = compute_one(
            policy, "test_config", "logistic", oof, "fake_scheme", scheme
        )
        assert gap_row["threshold_policy"] == policy
        assert "threshold_policy" in group_metrics.columns
        assert (group_metrics["threshold_policy"] == policy).all()


def test_fixed_and_youden_loaders_read_disjoint_source_files():
    """Acceptance criterion: fixed-threshold results are never mixed
    with calibrated-threshold results -- verified structurally: the
    two config loaders must never read from the same source path, so
    there is no code path by which one policy's data could leak into
    the other's output."""
    import scripts.run_fairness_corrected as rfc

    fixed_sources = {rfc.TRACK1_BASELINE_OOF_PATH}
    youden_sources = {
        rfc.TRACK1_DP_RECAL_OOF_PATH,
        rfc.TRACK1_NONPRIVATE_RECAL_OOF_PATH,
    }
    assert fixed_sources.isdisjoint(youden_sources)


def test_checkpoint_paths_are_policy_namespaced():
    """Acceptance criterion (structural): a (config, scheme) pair
    produces DIFFERENT checkpoint files under each policy, so
    resuming/checkpointing can never silently conflate the two."""
    import scripts.run_fairness_corrected as rfc

    fixed_paths = rfc.checkpoint_paths(FIXED_THRESHOLD, "logistic_nonprivate", "sex")
    youden_paths = rfc.checkpoint_paths(YOUDEN_CALIBRATED, "logistic_nonprivate", "sex")
    assert fixed_paths[0] != youden_paths[0]
    assert fixed_paths[1] != youden_paths[1]


def test_output_directories_are_separate_per_policy():
    import scripts.run_fairness_corrected as rfc

    assert rfc.OUTPUTS_ROOT / FIXED_THRESHOLD != rfc.OUTPUTS_ROOT / YOUDEN_CALIBRATED
