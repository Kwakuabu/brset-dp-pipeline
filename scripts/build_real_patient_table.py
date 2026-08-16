#!/usr/bin/env python3
"""Phase 8, step 1: build the real one-row-per-patient analytical
table from data/labels_brset.csv, using the SAME transformation logic
as src/transform/transformer.py Steps 1, 2, 3, 6 (schema
standardisation, comorbidity parsing, imputation, feature
construction -- reproduced directly here rather than invoking
DataTransformer because that class also drives the legacy encrypted
ETL DB chain, which is out of scope for methodology-v2's corrected
statistical pipeline; the column-for-column logic is identical, and
tests/unit/test_real_transform_matches_transformer.py pins the two
together so they cannot silently drift).

Missing-value strategy (Problem: "not silent row-dropping" --
docs/audit/remediation_plan.md Phase 4 open item): COMPLETE-CASE
ANALYSIS is used as the primary/documented strategy. Every patient
with at least one missing value among the primary feature set is
EXCLUDED, and the exact count/percentage excluded is logged and saved
alongside the analytical table -- this is a disclosed, defensible
default (not an imputation strategy), not a silent decision.

Outputs (git-ignored, all under the top-level `data`/`databases`
patterns already excluded, EXCEPT the small summary JSON which
contains no patient-level values and is safe to commit):
  data/derived/real_patient_table.parquet   (git-ignored: contains
                                              real per-patient rows)
  outputs/dataset/table1_characteristics.csv (aggregate only, safe)
  outputs/dataset/build_summary.json         (aggregate only, safe)
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns
from brset_dp_pipeline.data.patient_group_id import compute_patient_group_id_series
from brset_dp_pipeline.data.patient_table import build_patient_level_table

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = REPO_ROOT / "data" / "labels_brset.csv"
DERIVED_DIR = REPO_ROOT / "data" / "derived"
OUTPUTS_DATASET_DIR = REPO_ROOT / "outputs" / "dataset"

SALT_ENV_VAR = "BRSET_PATIENT_GROUP_ID_SALT"


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    """A fingerprint that identifies the exact input without exposing
    any patient-level value: hash of (sorted column names, row count,
    per-column dtype, per-column non-null count)."""
    parts = [f"n_rows={len(df)}"]
    for col in sorted(df.columns):
        parts.append(f"{col}:{df[col].dtype}:{df[col].notna().sum()}")
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def apply_transformer_steps_1_2_3_6(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors src/transform/transformer.py DataTransformer.transform()
    Steps 1 (schema), 2 (comorbidities), 3 (imputation), 6 (features)
    exactly -- see that file for line-numbered reference. Step 4
    (quality filter), 5 (alerts), 7 (de-identify), 8 (sensitivity
    metadata) are DB-pipeline concerns not needed when working
    directly from the plaintext raw CSV."""
    from src.transform.transformer import DIAG_COLS

    df = df.copy()

    # Step 1: schema
    df["patient_sex_binary"] = df["patient_sex"].map({1: 1, 2: 0})
    df["diabetes_int"] = df["diabetes"].str.strip().str.lower().map({"yes": 1, "no": 0})
    df.loc[df["optic_disc"] == "bv", "optic_disc"] = np.nan
    df["optic_disc_int"] = pd.to_numeric(df["optic_disc"], errors="coerce")
    # `focus` is documented (PhysioNet BRSET v1.0.2 project page, Data
    # Description, fetched 2026-08-15) as taking only {1: normal,
    # 2: abnormal} -- but the raw data contains 2 rows (of 16,266,
    # affecting 2 of 8,524 patients: patient_id 5047 and 8040) with
    # focus==0, a value the authoritative source does not describe.
    # Recoded to NaN rather than guessed at, mirroring the existing
    # optic_disc=='bv' -> NaN treatment immediately above. See
    # docs/methodology/patient_unit_definition.md Sec 3.3 for the full
    # verification record; this affects at most 2 of 8,524 patients'
    # focus feature value and was judged immaterial to any aggregate
    # result, not a trigger for rerunning already-completed grids.
    df.loc[df["focus"] == 0, "focus"] = np.nan
    df["camera_binary"] = (df["camera"] == "Canon CR").astype(int)

    # Step 2: comorbidities
    for col, pat in {
        "has_hypertension": "hypertension",
        "has_hypothyroidism": "hypothyroid",
        "has_hypercholesterolemia": "hypercholesterol",
    }.items():
        df[col] = (
            df["comorbidities"]
            .astype(str)
            .str.contains(pat, case=False, na=False)
            .astype(int)
        )

    # Step 3: imputation
    df["patient_age_imputed"] = df["patient_age"].copy()
    df["patient_age_imputed"] = df.groupby(["patient_sex_binary", "diabetes_int"])[
        "patient_age_imputed"
    ].transform(lambda x: x.fillna(x.median()))
    gm = df["patient_age_imputed"].median()
    df["patient_age_imputed"] = df["patient_age_imputed"].fillna(gm)
    df["insuline_binary"] = (
        df["insuline"].astype(str).str.strip().str.lower().eq("yes").astype(int)
    )
    df.loc[df["diabetes_int"] == 0, "insuline_binary"] = 0

    # Step 6: features (n_non_dr_diagnoses, not legacy n_diagnoses -- Phase 2 fix)
    non_dr_diag_cols = [c for c in DIAG_COLS if c != "diabetic_retinopathy"]
    df["n_non_dr_diagnoses"] = df[non_dr_diag_cols].sum(axis=1)
    df["DR_binary"] = (df["DR_ICDR"] > 0).astype(int)
    df["patient_age_scaled"] = df["patient_age_imputed"].clip(0, 100) / 100.0

    return df


def main():
    # compute_patient_group_id resolves from SALT_ENV_VAR or a
    # documented test-only fallback
    salt = None
    import os

    if SALT_ENV_VAR not in os.environ:
        print(
            f"WARNING: {SALT_ENV_VAR} not set -- using the documented non-production "
            f"fallback salt (see brset_dp_pipeline/data/patient_group_id.py). "
            f"Set {SALT_ENV_VAR} before any release-quality run."
        )

    df = pd.read_csv(RAW_CSV)
    raw_fingerprint = compute_dataset_fingerprint(df)
    print(f"[fingerprint] raw CSV: {raw_fingerprint} ({len(df)} rows)")

    df["patient_group_id"] = compute_patient_group_id_series(
        df["patient_id"], salt=salt
    )
    df = apply_transformer_steps_1_2_3_6(df)

    patient_df, build_log = build_patient_level_table(df)
    print(
        f"[patient_table] n_images={build_log.n_images} "
        f"n_unique_patients={build_log.n_unique_patients} "
        f"records/patient min/median/max="
        f"{build_log.records_per_patient_min}/{build_log.records_per_patient_median}/"
        f"{build_log.records_per_patient_max}"
    )
    print(
        f"[patient_table] inconsistent demographics: "
        f"{build_log.n_patients_inconsistent_demographics} patients, "
        f"fields={build_log.inconsistent_fields}"
    )

    feature_cols = get_primary_feature_columns()
    n_before = len(patient_df)
    complete_case_df = patient_df.dropna(subset=feature_cols).copy()
    n_after = len(complete_case_df)
    n_dropped = n_before - n_after
    print(
        f"[missing-value] complete-case analysis: {n_dropped}/{n_before} "
        f"({n_dropped/n_before*100:.1f}%) patients excluded for at least one "
        f"missing primary feature value. This is the DISCLOSED primary "
        f"analysis strategy -- see docs/audit/remediation_plan.md Phase 4 "
        f"open item and manuscript/v2/sections/10_limitations.md."
    )

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    complete_case_df.to_parquet(DERIVED_DIR / "real_patient_table.parquet", index=False)

    summary = {
        "raw_dataset_fingerprint": raw_fingerprint,
        "n_images": build_log.n_images,
        "n_unique_patients": build_log.n_unique_patients,
        "records_per_patient_min": build_log.records_per_patient_min,
        "records_per_patient_median": build_log.records_per_patient_median,
        "records_per_patient_max": build_log.records_per_patient_max,
        "n_patients_inconsistent_demographics": (
            build_log.n_patients_inconsistent_demographics
        ),
        "inconsistent_fields": build_log.inconsistent_fields,
        "n_patients_before_complete_case_filter": n_before,
        "n_patients_after_complete_case_filter": n_after,
        "n_patients_dropped_missing_values": n_dropped,
        "pct_patients_dropped_missing_values": round(n_dropped / n_before * 100, 2),
        "dr_prevalence_after_filter": round(
            float(complete_case_df["DR_binary_patient"].mean()), 4
        ),
    }
    (OUTPUTS_DATASET_DIR / "build_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    char_rows = [
        {"Characteristic": "Total images (raw CSV)", "Value": build_log.n_images},
        {
            "Characteristic": "Unique patients (raw)",
            "Value": build_log.n_unique_patients,
        },
        {"Characteristic": "Patients after complete-case filter", "Value": n_after},
        {
            "Characteristic": "Patients dropped (missing feature values)",
            "Value": n_dropped,
        },
        {
            "Characteristic": "DR positive prevalence (post-filter)",
            "Value": f"{summary['dr_prevalence_after_filter']:.4f}",
        },
        {
            "Characteristic": "Patients with inconsistent eye-level demographics",
            "Value": build_log.n_patients_inconsistent_demographics,
        },
    ]
    pd.DataFrame(char_rows).to_csv(
        OUTPUTS_DATASET_DIR / "table1_characteristics.csv", index=False
    )

    print(f"\nWrote {DERIVED_DIR / 'real_patient_table.parquet'} ({n_after} patients)")
    print(f"Wrote {OUTPUTS_DATASET_DIR / 'build_summary.json'}")
    print(f"Wrote {OUTPUTS_DATASET_DIR / 'table1_characteristics.csv'}")


if __name__ == "__main__":
    main()
