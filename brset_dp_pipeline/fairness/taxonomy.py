"""Fairness subgroup taxonomy (Problem E).

Replaces the legacy overlapping six-group scheme
(src/dp/dp_engine_v2.SUBGROUPS, experiment_e_full.GROUP_DEFS_6), which
mixed two different partitions into one flat list and silently omitted
ages 50-59 (docs/audit/current_methodology_audit.md Sec 3.5).

Every scheme defined here is an EXHAUSTIVE, MUTUALLY EXCLUSIVE
partition of the patient population by construction: each is built as
the Cartesian product of exhaustive single-dimension partitions, so
every patient falls into exactly one group per scheme.
"""

from dataclasses import dataclass

import pandas as pd

# Age bands: <50 / 50-59 / 60+. Chosen to directly correct the named
# bug (legacy Age_under_50 = age<50, Age_over_60 = age>=60, silently
# excluding 50-59) with the minimal change that makes the partition
# exhaustive: the legacy thresholds (50, 60) are kept, and the gap
# between them becomes its own band rather than being dropped.
AGE_BAND_EDGES = [0, 50, 60, 200]
AGE_BAND_LABELS = ["<50", "50-59", "60+"]

# Prespecified minimum-evaluable-subgroup rule (Problem E.3): decided
# BEFORE looking at any group's performance, applied uniformly.
MIN_SUBGROUP_N = 30
MIN_CLASS_N = 5  # minimum count of EACH outcome class within a subgroup


def assign_age_band(age_years: pd.Series) -> pd.Series:
    return pd.cut(
        age_years,
        bins=AGE_BAND_EDGES,
        labels=AGE_BAND_LABELS,
        right=False,
        include_lowest=True,
    )


def assign_sex(patient_sex_binary: pd.Series) -> pd.Series:
    return patient_sex_binary.map({1: "Male", 0: "Female"})


def assign_diabetes_status(diabetes_int: pd.Series) -> pd.Series:
    """Clinical stratification variable (Problem E.3), not
    automatically treated as a protected attribute -- see
    docs/methodology/fairness_evaluation.md Sec 2."""
    return diabetes_int.map({1: "Diabetic", 0: "NonDiabetic"})


@dataclass
class GroupScheme:
    name: str
    is_protected_attribute_scheme: (
        bool  # False for pure-diabetes/clinical stratifier schemes
    )
    labels: pd.Series  # one group label per patient, aligned to the input df's index


def build_fairness_groups(
    patient_df: pd.DataFrame, age_scaled_col: str = "patient_age_scaled"
) -> dict:
    """Returns {scheme_name: GroupScheme} for every taxonomy scheme.
    patient_df must have patient_sex_binary, diabetes_int, and
    age_scaled_col columns. age_scaled_col is transformer.py's
    patient_age_scaled (= age_imputed.clip(0,100)/100.0); multiplying
    by 100 recovers the (possibly clipped) age in years exactly, so no
    separate un-scaled age column is required."""
    age_years = patient_df[age_scaled_col] * 100.0
    sex = assign_sex(patient_df["patient_sex_binary"])
    age = assign_age_band(age_years)
    diabetes = assign_diabetes_status(patient_df["diabetes_int"])

    schemes = {
        "sex": GroupScheme("sex", True, sex),
        "age_band": GroupScheme("age_band", True, age),
        "diabetes_status": GroupScheme("diabetes_status", False, diabetes),
        "sex_x_age": GroupScheme(
            "sex_x_age", True, sex.astype(str) + "_" + age.astype(str)
        ),
        "sex_x_diabetes": GroupScheme(
            "sex_x_diabetes", True, sex.astype(str) + "_" + diabetes.astype(str)
        ),
        "age_x_diabetes": GroupScheme(
            "age_x_diabetes", True, age.astype(str) + "_" + diabetes.astype(str)
        ),
        "sex_x_age_x_diabetes": GroupScheme(
            "sex_x_age_x_diabetes",
            True,
            sex.astype(str) + "_" + age.astype(str) + "_" + diabetes.astype(str),
        ),
    }
    for scheme in schemes.values():
        scheme.labels.index = patient_df.index
    return schemes


def assert_exhaustive_and_mutually_exclusive(
    labels: pd.Series, patient_ids: pd.Series
) -> None:
    """Every patient must be assigned to exactly one non-null group."""
    if labels.isna().any():
        n_missing = int(labels.isna().sum())
        raise ValueError(
            f"{n_missing} patient(s) have no assigned group -- "
            f"scheme is not exhaustive for this data."
        )
    if len(labels) != len(patient_ids) or not labels.index.equals(patient_ids.index):
        raise ValueError(
            "labels must be aligned 1:1 with patient_ids (mutual exclusivity "
            "requires exactly one label per patient)."
        )


def subgroup_stability(
    group_counts: pd.DataFrame,
    positive_col: str = "n_positive",
    negative_col: str = "n_negative",
    n_col: str = "n",
) -> pd.Series:
    """Marks a subgroup UNSTABLE (not dropped) if it fails the
    prespecified minimum-N rule. Problem E.5: 'Mark estimates as
    unstable when positive or negative outcome counts are too small.'
    Problem E.4: 'Do not drop a subgroup after seeing its
    performance' -- callers must retain and report unstable rows, only
    flag them."""
    return (
        (group_counts[n_col] >= MIN_SUBGROUP_N)
        & (group_counts[positive_col] >= MIN_CLASS_N)
        & (group_counts[negative_col] >= MIN_CLASS_N)
    )
