"""Pins scripts/build_real_patient_table.py's
apply_transformer_steps_1_2_3_6 (a reimplementation of
src/transform/transformer.py's Steps 1/2/3/6, needed because that
DB-coupled method can't be called directly against a plaintext CSV --
see that script's module docstring) to the actual, current
transformer.py source. If transformer.py's Step 1/2/3/6 logic changes,
this test fails and flags that the replication needs re-syncing,
rather than allowing silent drift between the two.

Also runs the replicated function against synthetic data and checks
its output against hand-computed expected values, which a source-text
comparison alone cannot catch (e.g. an off-by-one in a threshold).
"""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_real_patient_table.py"
TRANSFORMER_PATH = REPO_ROOT / "src" / "transform" / "transformer.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "build_real_patient_table", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Exact snippets from src/transform/transformer.py Steps 1/2/3/6 (see
# that file for line numbers). If any of these change in
# transformer.py, this test fails -- the two must be updated together.
PINNED_TRANSFORMER_SNIPPETS = [
    'df["patient_sex_binary"] = df["patient_sex"].map({1:1,2:0})',
    'df["diabetes_int"]       = df["diabetes"].str.strip()'
    '.str.lower().map({"yes":1,"no":0})',
    'df.loc[df["optic_disc"]=="bv","optic_disc"] = np.nan',
    'df["camera_binary"]    = (df["camera"]=="Canon CR").astype(int)',
    '"has_hypertension":"hypertension"',
    '"has_hypothyroidism":"hypothyroid"',
    '"has_hypercholesterolemia":"hypercholesterol"',
    'df["patient_age_imputed"] = df["patient_age"].copy()',
    'df.loc[df["diabetes_int"]==0,"insuline_binary"] = 0',
    'non_dr_diag_cols          = [c for c in DIAG_COLS if c != "diabetic_retinopathy"]',
    'df["n_non_dr_diagnoses"]  = df[non_dr_diag_cols].sum(axis=1)',
    'df["DR_binary"]          = (df["DR_ICDR"]>0).astype(int)',
    'df["patient_age_scaled"] = df["patient_age_imputed"].clip(0,100)/100.0',
]


def _normalize(s: str) -> str:
    return re.sub(r"\s+", "", s)


@pytest.mark.parametrize("snippet", PINNED_TRANSFORMER_SNIPPETS)
def test_pinned_snippet_still_present_in_transformer(snippet):
    source = _normalize(TRANSFORMER_PATH.read_text())
    assert _normalize(snippet) in source, (
        f"transformer.py no longer contains the pinned Step 1/2/3/6 "
        f"logic: {snippet!r}. scripts/build_real_patient_table.py's "
        f"replication must be updated to match."
    )


def _synthetic_raw_df(n=20, seed=0):
    rng = np.random.default_rng(seed)
    from src.transform.transformer import DIAG_COLS

    df = pd.DataFrame(
        {
            "patient_id": range(1000, 1000 + n),
            "patient_sex": rng.choice([1, 2], n),
            "diabetes": rng.choice(["Yes", "No", "yes ", " no"], n),
            "optic_disc": rng.choice(["1", "2", "bv"], n),
            "focus": rng.choice([0, 1, 2], n),
            "camera": rng.choice(["Canon CR", "Other"], n),
            "comorbidities": rng.choice(["hypertension", "hypothyroidism", "none"], n),
            "patient_age": rng.choice([25.0, 50.0, np.nan], n),
            "insuline": rng.choice(["Yes", "No"], n),
            "DR_ICDR": rng.integers(0, 3, n),
        }
    )
    for col in DIAG_COLS:
        df[col] = rng.integers(0, 2, n)
    return df


def test_replicated_transform_produces_expected_columns_and_no_crash():
    module = _load_script_module()
    df = _synthetic_raw_df()
    out = module.apply_transformer_steps_1_2_3_6(df)
    for col in (
        "patient_sex_binary",
        "diabetes_int",
        "optic_disc_int",
        "camera_binary",
        "has_hypertension",
        "has_hypothyroidism",
        "has_hypercholesterolemia",
        "patient_age_imputed",
        "insuline_binary",
        "n_non_dr_diagnoses",
        "DR_binary",
        "patient_age_scaled",
    ):
        assert col in out.columns


def test_replicated_transform_sex_mapping_matches_transformer():
    module = _load_script_module()
    df = _synthetic_raw_df()
    out = module.apply_transformer_steps_1_2_3_6(df)
    expected = df["patient_sex"].map({1: 1, 2: 0})
    pd.testing.assert_series_equal(
        out["patient_sex_binary"], expected, check_names=False
    )


def test_replicated_transform_n_non_dr_diagnoses_excludes_dr():
    from src.transform.transformer import DIAG_COLS

    module = _load_script_module()
    df = _synthetic_raw_df()
    df["diabetic_retinopathy"] = 1  # force positive
    out = module.apply_transformer_steps_1_2_3_6(df)
    non_dr_cols = [c for c in DIAG_COLS if c != "diabetic_retinopathy"]
    expected = df[non_dr_cols].sum(axis=1)
    pd.testing.assert_series_equal(
        out["n_non_dr_diagnoses"], expected, check_names=False
    )


def test_replicated_transform_recodes_undocumented_focus_zero_to_nan():
    """Regression test for a real finding during BRSET feature-
    semantics verification (Part E of the independent-audit
    correction, 2026-08-15): the raw data contains a `focus` value of
    0 that the authoritative PhysioNet source does not document (only
    1=normal/2=abnormal are described) -- 2 of 16,266 real rows. This
    is NOT part of src/transform/transformer.py (the frozen legacy
    reference this module otherwise pins against), so it is
    intentionally NOT in PINNED_TRANSFORMER_SNIPPETS -- it is new,
    documented behavior specific to the active builder, mirroring the
    existing optic_disc=='bv' -> NaN treatment."""
    module = _load_script_module()
    df = _synthetic_raw_df(n=30)
    df["focus"] = [1, 2] * 14 + [0, 0]  # deterministic: last 2 rows are the 0 case
    zero_rows = df.index[df["focus"] == 0]
    nonzero_rows = df.index[df["focus"] != 0]
    out = module.apply_transformer_steps_1_2_3_6(df)
    assert out.loc[zero_rows, "focus"].isna().all()
    # untouched values (1 or 2) must survive unchanged
    pd.testing.assert_series_equal(
        out.loc[nonzero_rows, "focus"],
        df.loc[nonzero_rows, "focus"].astype(out.loc[nonzero_rows, "focus"].dtype),
        check_names=False,
    )


def test_replicated_transform_age_scaled_uses_imputed_not_raw():
    """Regression test for the exact bug found during Phase 8: an
    earlier ad-hoc check computed patient_age_scaled from raw
    (unimputed) patient_age, producing spurious missingness. This test
    asserts patient_age_scaled has NO missing values even when raw
    patient_age does, proving imputation (Step 3) runs first."""
    module = _load_script_module()
    df = _synthetic_raw_df(n=50)
    assert df["patient_age"].isna().any()  # the synthetic fixture does include NaNs
    out = module.apply_transformer_steps_1_2_3_6(df)
    assert not out["patient_age_scaled"].isna().any()
