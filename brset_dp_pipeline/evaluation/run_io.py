"""Persist a run's resolved config, provenance, folds, out-of-fold
predictions, and fold reports/failures together under one versioned
run directory ("Save the resolved configuration beside every run").
CSV is used for tabular artifacts per "Prefer Parquet or CSV result
artifacts with a documented schema."
"""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from brset_dp_pipeline.evaluation.folds import Fold, save_folds


def save_run_artifacts(
    run_dir,
    run_id: str,
    config,
    provenance: dict,
    folds: list[Fold],
    oof_predictions_df: pd.DataFrame,
    fold_reports: list[dict],
    failures: list,
) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "run_config.json").write_text(
        json.dumps({"run_id": run_id, **config.to_dict()}, indent=2)
    )
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    save_folds(
        folds, run_dir / "folds.json", config={"run_id": run_id, **config.to_dict()}
    )
    oof_predictions_df.to_csv(run_dir / "oof_predictions.csv", index=False)
    (run_dir / "fold_reports.json").write_text(json.dumps(fold_reports, indent=2))
    (run_dir / "fold_failures.json").write_text(
        json.dumps([asdict(f) for f in failures], indent=2)
    )


def load_run_artifacts(run_dir) -> dict:
    run_dir = Path(run_dir)
    return {
        "run_config": json.loads((run_dir / "run_config.json").read_text()),
        "provenance": json.loads((run_dir / "provenance.json").read_text()),
        "oof_predictions": pd.read_csv(run_dir / "oof_predictions.csv"),
        "fold_reports": json.loads((run_dir / "fold_reports.json").read_text()),
        "fold_failures": json.loads((run_dir / "fold_failures.json").read_text()),
    }
