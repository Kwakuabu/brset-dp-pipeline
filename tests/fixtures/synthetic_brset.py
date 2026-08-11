"""Synthetic eye/image-level BRSET-shaped fixture generator.

Shape matches src/transform/transformer.py output as of methodology-v2
Phase 2 (patient_group_id retained, n_non_dr_diagnoses in place of the
legacy n_diagnoses; raw DIAG_COLS/DR_ICDR/DR_SDRG still passed through
for downstream patient-table aggregation). No real BRSET data is used
or required to generate or consume this fixture.
"""

import numpy as np
import pandas as pd

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.data.patient_group_id import compute_patient_group_id
from src.transform.transformer import DIAG_COLS

TEST_SALT = "unit-test-salt-not-for-real-data"


def make_synthetic_patient_level_df(
    n_patients: int = 200,
    seed: int = 0,
    positive_rate: float = 0.3,
) -> pd.DataFrame:
    """Directly synthesize a one-row-per-patient analytical table
    (patient_group_id, DR_binary_patient, every INCLUDED feature from
    the provenance registry, plus patient_sex_binary/diabetes_int for
    downstream fairness-stratification tests). Used by Phase 3+ tests
    that need patient-level input without going through the eye-level
    aggregation path. No real BRSET data involved."""
    rng = np.random.default_rng(seed)
    feature_cols = get_primary_feature_columns()

    df = pd.DataFrame(
        {
            "patient_group_id": [
                compute_patient_group_id(1000 + i, salt=TEST_SALT)
                for i in range(n_patients)
            ],
            "DR_binary_patient": rng.choice(
                [0, 1], size=n_patients, p=[1 - positive_rate, positive_rate]
            ),
            "patient_sex_binary": rng.integers(0, 2, n_patients),
            "diabetes_int": rng.integers(0, 2, n_patients),
        }
    )
    for col in feature_cols:
        df[col] = rng.normal(size=n_patients)
    return df


def make_synthetic_eye_level_df(
    n_patients: int = 50,
    seed: int = 0,
    inconsistent_patient_idx: list[int] | None = None,
) -> pd.DataFrame:
    """Build a synthetic eye-level dataframe with 1-2 rows per patient
    (most patients get both eyes, some get one, mirroring the real
    dataset's distribution). Optionally inject demographic
    inconsistency for specific patients (by positional index) to
    exercise the consistency-check path.
    """
    rng = np.random.default_rng(seed)
    inconsistent_patient_idx = set(inconsistent_patient_idx or [])

    rows = []
    for i in range(n_patients):
        raw_patient_id = 1000 + i
        patient_group_id = compute_patient_group_id(raw_patient_id, salt=TEST_SALT)
        n_eyes = rng.choice([1, 2], p=[0.15, 0.85])

        sex = int(rng.integers(0, 2))
        diabetes = int(rng.integers(0, 2))
        age_scaled = float(rng.uniform(0.1, 0.9))
        has_htn = int(rng.integers(0, 2))
        has_hypothy = int(rng.integers(0, 2))
        has_hyperchol = int(rng.integers(0, 2))
        insuline = int(diabetes and rng.integers(0, 2))
        camera = int(rng.integers(0, 2))

        # patient-level DR status: any-positive across eyes, so give at
        # least one eye a chance to be positive for diabetic patients
        dr_icdr_positive_eye = (
            rng.integers(0, n_eyes) if diabetes and rng.random() < 0.4 else -1
        )

        for eye_idx in range(n_eyes):
            row = {
                "patient_group_id": patient_group_id,
                "image_id": f"img_{raw_patient_id}_{eye_idx}",
                "exam_eye": eye_idx + 1,
                "patient_sex_binary": sex,
                "diabetes_int": diabetes,
                "patient_age_scaled": age_scaled,
                "has_hypertension": has_htn,
                "has_hypothyroidism": has_hypothy,
                "has_hypercholesterolemia": has_hyperchol,
                "insuline_binary": insuline,
                "camera_binary": camera,
                "vessels": int(rng.integers(1, 3)),
                "macula": int(rng.integers(1, 3)),
                "focus": int(rng.integers(0, 3)),
                "Illuminaton": int(rng.integers(1, 3)),
                "image_field": int(rng.integers(1, 3)),
                "artifacts": int(rng.integers(1, 3)),
                "optic_disc_int": float(rng.uniform(0, 1)),
                "DR_ICDR": 2 if eye_idx == dr_icdr_positive_eye else 0,
                "DR_SDRG": 1 if eye_idx == dr_icdr_positive_eye else 0,
            }
            for col in DIAG_COLS:
                row[col] = int(rng.random() < 0.05)
            if i in inconsistent_patient_idx and eye_idx == 1:
                # deliberately disagree with eye 0 on a demographic field
                row["patient_sex_binary"] = 1 - sex
            rows.append(row)

    return pd.DataFrame(rows)
