"""Build the primary one-row-per-patient analytical table from an
eye/image-level dataframe.

Input contract (matches src/transform/transformer.py output as of
methodology-v2 Phase 2 -- patient_group_id retained, n_non_dr_diagnoses
in place of the leaky n_diagnoses):

    patient_group_id, DR_ICDR, patient_sex_binary, diabetes_int,
    patient_age_scaled, has_hypertension, has_hypothyroidism,
    has_hypercholesterolemia, insuline_binary, camera_binary,
    vessels, macula, focus, Illuminaton, image_field, artifacts,
    optic_disc_int, and the 12 non-DR diagnosis columns from
    src.transform.transformer.DIAG_COLS (diabetic_retinopathy itself is
    read only to be excluded, never aggregated into a feature).

Aggregation rules are declared and documented in
docs/methodology/patient_unit_definition.md -- nothing here is decided
silently; that document is the source of truth for *why*, this module
is the implementation.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.transform.transformer import DIAG_COLS

PATIENT_ID_COL = "patient_group_id"
NON_DR_DIAG_COLS = [c for c in DIAG_COLS if c != "diabetic_retinopathy"]

# demographic / clinical-history columns that must be a SINGLE consistent
# value per patient (verified, not silently assumed -- Problem B instruction)
_CONSISTENCY_CHECKED_COLS = [
    "patient_sex_binary",
    "diabetes_int",
    "patient_age_scaled",
    "has_hypertension",
    "has_hypothyroidism",
    "has_hypercholesterolemia",
    "insuline_binary",
    "camera_binary",
]

# eye-level image-quality/anatomical columns aggregated by mean (declared
# rule; raw-code semantic direction not independently verified -- see
# docs/methodology/patient_unit_definition.md)
_MEAN_AGGREGATED_COLS = {
    "vessels": "vessels",
    "macula": "macula",
    "focus": "focus",
    "Illuminaton": "illumination",
    "image_field": "image_field",
    "artifacts": "artifacts",
    "optic_disc_int": "optic_disc_int",
}


@dataclass
class PatientTableBuildLog:
    n_images: int
    n_unique_patients: int
    records_per_patient_min: int
    records_per_patient_median: float
    records_per_patient_max: int
    n_patients_inconsistent_demographics: int
    inconsistent_fields: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "n_images": self.n_images,
            "n_unique_patients": self.n_unique_patients,
            "records_per_patient_min": self.records_per_patient_min,
            "records_per_patient_median": self.records_per_patient_median,
            "records_per_patient_max": self.records_per_patient_max,
            "n_patients_inconsistent_demographics": (
                self.n_patients_inconsistent_demographics
            ),
            "inconsistent_fields": self.inconsistent_fields,
        }


def _mode_or_nan(series: pd.Series):
    non_null = series.dropna()
    if non_null.empty:
        return np.nan
    return non_null.mode(dropna=True).iloc[0]


def build_patient_level_table(
    df_eye_level: pd.DataFrame,
) -> tuple[pd.DataFrame, PatientTableBuildLog]:
    required = {
        PATIENT_ID_COL,
        "DR_ICDR",
        *_CONSISTENCY_CHECKED_COLS,
        *_MEAN_AGGREGATED_COLS,
    } | set(NON_DR_DIAG_COLS)
    missing = required - set(df_eye_level.columns)
    if missing:
        raise ValueError(
            f"build_patient_level_table: missing required columns: {sorted(missing)}"
        )

    grouped = df_eye_level.groupby(PATIENT_ID_COL, sort=False)

    records_per_patient = grouped.size()
    inconsistent_fields: dict[str, int] = {}
    inconsistent_mask = pd.Series(False, index=records_per_patient.index)

    rows = []
    for patient_id, g in grouped:
        row = {PATIENT_ID_COL: patient_id, "n_eyes": len(g)}

        # target: any-positive across eligible eyes
        row["DR_binary_patient"] = int((g["DR_ICDR"] > 0).any())

        # demographics / clinical history: verify single consistent value
        for col in _CONSISTENCY_CHECKED_COLS:
            n_unique = g[col].dropna().nunique()
            if n_unique > 1:
                inconsistent_fields[col] = inconsistent_fields.get(col, 0) + 1
                inconsistent_mask.loc[patient_id] = True
            row[col] = _mode_or_nan(g[col])

        # image-quality/anatomical: mean across eligible eyes
        for src_col, out_col in _MEAN_AGGREGATED_COLS.items():
            row[out_col] = g[src_col].mean()

        # non-DR diagnosis count: per-code any-eye-positive, then summed
        row["n_non_dr_diagnoses"] = sum(
            int((g[c] == 1).any()) for c in NON_DR_DIAG_COLS
        )

        rows.append(row)

    patient_df = pd.DataFrame(rows)

    build_log = PatientTableBuildLog(
        n_images=len(df_eye_level),
        n_unique_patients=df_eye_level[PATIENT_ID_COL].nunique(),
        records_per_patient_min=int(records_per_patient.min()),
        records_per_patient_median=float(records_per_patient.median()),
        records_per_patient_max=int(records_per_patient.max()),
        n_patients_inconsistent_demographics=int(inconsistent_mask.sum()),
        inconsistent_fields=inconsistent_fields,
    )

    return patient_df, build_log
