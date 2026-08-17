"""Acceptance-criteria test for Part G item 7: Track 2's
threshold-independent metrics (ROC-AUC, PR-AUC, etc.) are generated
correctly. compute_clinical_metrics' own math is already covered by
tests/unit/test_metrics.py; this file instead exercises the actual
production scripts' grouping/aggregation wiring end-to-end, by
monkeypatching their module-level path constants to a tiny synthetic
CSV rather than duplicating their logic in a test-only reimplementation.
Also covers compute_track1_discrimination_calibration.py's
threshold_policy wiring for the same reason.
"""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.integration


def _perfectly_separated_group(n=20, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.array([0] * (n // 2) + [1] * (n // 2))
    y_proba = np.where(y_true == 1, rng.uniform(0.6, 1.0, n), rng.uniform(0.0, 0.4, n))
    y_pred = (y_proba >= 0.5).astype(int)
    return y_true, y_pred, y_proba


def _chance_group(n=20, seed=1):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, n)
    y_proba = rng.uniform(0.0, 1.0, n)
    y_pred = (y_proba >= 0.5).astype(int)
    return y_true, y_pred, y_proba


def test_track2_script_computes_roc_auc_correctly_per_group_and_aggregates(
    tmp_path, monkeypatch
):
    import scripts.compute_track2_discrimination_calibration as t2

    rows = []
    for replicate_idx in (0, 1):
        y_true, y_pred, y_proba = _perfectly_separated_group(seed=replicate_idx)
        for yt, yp, ypr in zip(y_true, y_pred, y_proba):
            rows.append(
                {
                    "architecture": "LogisticRegression",
                    "mechanism": "laplace",
                    "target_epsilon": 1.0,
                    "replicate_idx": replicate_idx,
                    "y_true": yt,
                    "y_pred": yp,
                    "y_proba": ypr,
                }
            )
        y_true, y_pred, y_proba = _chance_group(seed=100 + replicate_idx)
        for yt, yp, ypr in zip(y_true, y_pred, y_proba):
            rows.append(
                {
                    "architecture": "SVM",
                    "mechanism": "laplace",
                    "target_epsilon": 1.0,
                    "replicate_idx": replicate_idx,
                    "y_true": yt,
                    "y_pred": yp,
                    "y_proba": ypr,
                }
            )
    synthetic = pd.DataFrame(rows)
    source_path = tmp_path / "oof_predictions.csv"
    synthetic.to_csv(source_path, index=False)
    outputs_dir = tmp_path / "outputs"

    monkeypatch.setattr(t2, "SOURCE_PATH", source_path)
    monkeypatch.setattr(t2, "OUTPUTS_DIR", outputs_dir)

    t2.main()

    per_replicate = pd.read_csv(
        outputs_dir / "discrimination_calibration_per_replicate.csv"
    )
    summary = pd.read_csv(outputs_dir / "discrimination_calibration_summary.csv")

    perfect_rows = per_replicate[per_replicate["architecture"] == "LogisticRegression"]
    assert (perfect_rows["roc_auc"] > 0.95).all(), (
        "Perfectly-separated synthetic group should score near-1.0 ROC-AUC, "
        f"got {perfect_rows['roc_auc'].tolist()}"
    )

    # Aggregation math: the summary's mean must equal the per-replicate
    # rows' mean recomputed directly from the per-replicate file, i.e.
    # the script's own aggregation, not a value invented separately.
    perfect_summary = summary[summary["architecture"] == "LogisticRegression"].iloc[0]
    expected_mean = round(float(perfect_rows["roc_auc"].mean()), 4)
    assert perfect_summary["roc_auc_mean"] == expected_mean
    assert int(perfect_summary["n_replicates"]) == 2


def test_track1_script_tags_threshold_policy_and_covers_full_grid(
    tmp_path, monkeypatch
):
    import scripts.compute_track1_discrimination_calibration as t1

    def _rows_for(config_label, target_epsilon_value, pred_col="y_pred"):
        rows = []
        for arch in t1.ARCHITECTURES:
            y_true, y_pred, y_proba = _chance_group(
                seed=hash((arch, config_label)) % 1000
            )
            for yt, yp, ypr in zip(y_true, y_pred, y_proba):
                rows.append(
                    {
                        "architecture": arch,
                        "target_epsilon": target_epsilon_value,
                        "y_true": yt,
                        pred_col: yp,
                        "y_proba": ypr,
                    }
                )
        return rows

    baseline_rows = _rows_for("nonprivate", "nonprivate")
    for eps in t1.EPSILONS:
        baseline_rows += _rows_for(f"eps_{eps}", str(eps))
    baseline = pd.DataFrame(baseline_rows)

    nonpriv_recal_rows = _rows_for(
        "nonprivate_recal", None, pred_col="y_pred_nested_threshold"
    )
    nonpriv_recal = pd.DataFrame(nonpriv_recal_rows).drop(columns=["target_epsilon"])

    dp_recal_rows = []
    for eps in t1.EPSILONS:
        dp_recal_rows += _rows_for(
            f"eps_{eps}_recal", str(eps), pred_col="y_pred_nested_threshold"
        )
    dp_recal = pd.DataFrame(dp_recal_rows)

    baseline_path = tmp_path / "baseline.csv"
    dp_recal_path = tmp_path / "dp_recal.csv"
    nonpriv_recal_path = tmp_path / "nonpriv_recal.csv"
    baseline.to_csv(baseline_path, index=False)
    dp_recal.to_csv(dp_recal_path, index=False)
    nonpriv_recal.to_csv(nonpriv_recal_path, index=False)
    outputs_dir = tmp_path / "outputs"

    monkeypatch.setattr(t1, "BASELINE_PATH", baseline_path)
    monkeypatch.setattr(t1, "DP_RECAL_PATH", dp_recal_path)
    monkeypatch.setattr(t1, "NONPRIV_RECAL_PATH", nonpriv_recal_path)
    monkeypatch.setattr(t1, "OUTPUTS_DIR", outputs_dir)

    t1.main()

    result = pd.read_csv(outputs_dir / "discrimination_calibration_summary.csv")

    # 2 architectures x (1 nonprivate + 4 epsilons) x 2 threshold
    # policies = 20 rows, matching the real committed output's shape.
    assert len(result) == 2 * (1 + len(t1.EPSILONS)) * 2
    assert set(result["threshold_policy"]) == {"fixed_threshold", "youden_calibrated"}
    # Fixed and calibrated rows for the same config must never share a
    # row (never mixed within one comparison) -- each (architecture,
    # config) pair appears exactly once per policy.
    counts = result.groupby(["architecture", "config", "threshold_policy"]).size()
    assert (counts == 1).all()
