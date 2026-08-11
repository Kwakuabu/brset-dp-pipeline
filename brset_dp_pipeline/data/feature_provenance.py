"""Feature provenance registry: the single source of truth for which
columns may enter a model's feature matrix.

Backed by configs/feature_provenance.csv (machine-readable; edited by
hand, loaded here, never duplicated inline in code). Every column that
has ever been considered as a feature for DR prediction must have a row
in that file with an explicit status. See
docs/methodology/patient_unit_definition.md for the aggregation rules
behind each entry and docs/audit/current_methodology_audit.md Sec 3.3
for the leakage history this registry exists to prevent a repeat of.
"""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO_ROOT / "configs" / "feature_provenance.csv"

VALID_STATUSES = {
    "INCLUDED",
    "EXCLUDED",
    "TARGET",
    "GROUPING_ONLY",
    "STRATIFICATION_ONLY",
}


class LeakageError(ValueError):
    """Raised when a forbidden (target-derived or grouping-only) column
    is found in a feature matrix or model input."""


def load_registry(path: Path = REGISTRY_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_cols = {"feature_name", "status", "leakage_assessment", "reason"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Feature provenance registry missing columns: {missing}")
    bad_status = set(df["status"]) - VALID_STATUSES
    if bad_status:
        raise ValueError(f"Unknown status value(s) in registry: {bad_status}")
    return df


def get_primary_feature_columns(registry: pd.DataFrame | None = None) -> list[str]:
    """The primary leakage-free feature set: everything marked INCLUDED,
    regardless of feature_set tag (i.e. demographic_clinical_history +
    image_quality_anatomical combined)."""
    registry = registry if registry is not None else load_registry()
    return sorted(
        registry.loc[registry["status"] == "INCLUDED", "feature_name"].tolist()
    )


def get_feature_set(name: str, registry: pd.DataFrame | None = None) -> list[str]:
    """Named sensitivity-analysis feature sets (Problem C.6):
    'demographic_clinical_history', 'image_quality_anatomical', or
    'combined_leakage_free' (== get_primary_feature_columns())."""
    registry = registry if registry is not None else load_registry()
    if name == "combined_leakage_free":
        return get_primary_feature_columns(registry)
    valid_sets = set(registry["feature_set"].dropna()) - {"none"}
    if name not in valid_sets:
        raise ValueError(
            f"Unknown feature set '{name}'; valid: {sorted(valid_sets)} "
            f"or 'combined_leakage_free'"
        )
    mask = (registry["status"] == "INCLUDED") & (registry["feature_set"] == name)
    return sorted(registry.loc[mask, "feature_name"].tolist())


def get_forbidden_columns(registry: pd.DataFrame | None = None) -> list[str]:
    """Columns that must never appear in a feature matrix: EXCLUDED,
    TARGET, GROUPING_ONLY, and STRATIFICATION_ONLY entries."""
    registry = registry if registry is not None else load_registry()
    forbidden_statuses = {"EXCLUDED", "TARGET", "GROUPING_ONLY", "STRATIFICATION_ONLY"}
    return sorted(
        registry.loc[
            registry["status"].isin(forbidden_statuses), "feature_name"
        ].tolist()
    )


def assert_no_leakage(columns, registry: pd.DataFrame | None = None) -> None:
    """Raise LeakageError if any column in `columns` is a forbidden
    (target-derived, grouping-only, or stratification-only) column per
    the registry. Call this on every feature matrix immediately before
    fitting or exporting a model."""
    registry = registry if registry is not None else load_registry()
    forbidden = set(get_forbidden_columns(registry))
    present = sorted(forbidden & set(columns))
    if present:
        raise LeakageError(
            f"Forbidden column(s) present in feature matrix: {present}. "
            f"See configs/feature_provenance.csv for status/reason."
        )
