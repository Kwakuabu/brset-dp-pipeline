"""Fixed, training-fold-independent feature bounds for Track 1 (formal
DP-SGD). Loads configs/feature_bounds.yaml and performs min-max scaling
using those FIXED bounds -- never statistics computed from a training
fold, which is why this module exists separately from
evaluation/preprocessing.py's StandardScaler (appropriate for Track 2 /
non-private baselines, but data-dependent in a way Track 1 must avoid
per Problem D: "Avoid private data-dependent preprocessing unless its
privacy cost is accounted for").
"""

from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BOUNDS_PATH = REPO_ROOT / "configs" / "feature_bounds.yaml"


class BoundsError(ValueError):
    pass


def load_feature_bounds(path: Path = BOUNDS_PATH) -> dict:
    payload = yaml.safe_load(Path(path).read_text())
    return payload["features"]


def bounded_scale(
    X: np.ndarray, feature_cols: list, bounds: dict | None = None
) -> np.ndarray:
    """Min-max scale each column of X to [0, 1] using FIXED bounds
    (never fit on X). Values outside the declared bound are clipped --
    clipping uses only the fixed bound, not any statistic of X."""
    bounds = bounds if bounds is not None else load_feature_bounds()
    missing = [c for c in feature_cols if c not in bounds]
    if missing:
        raise BoundsError(
            f"No declared bound for feature(s): {missing}. "
            f"Add them to {BOUNDS_PATH}."
        )

    X = np.asarray(X, dtype=float).copy()
    for j, col in enumerate(feature_cols):
        lo, hi = bounds[col]["min"], bounds[col]["max"]
        if hi <= lo:
            raise BoundsError(f"Invalid bound for {col}: min={lo} >= max={hi}")
        X[:, j] = np.clip(X[:, j], lo, hi)
        X[:, j] = (X[:, j] - lo) / (hi - lo)
    return X


def bounded_scale_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_cols: list,
    bounds: dict | None = None,
) -> tuple:
    """Both train and test are scaled with the SAME fixed bounds --
    unlike evaluation.preprocessing.fit_transform_train_test, there is
    no notion of "fitting" here at all, by design."""
    bounds = bounds if bounds is not None else load_feature_bounds()
    return (
        bounded_scale(X_train, feature_cols, bounds),
        bounded_scale(X_test, feature_cols, bounds),
    )
