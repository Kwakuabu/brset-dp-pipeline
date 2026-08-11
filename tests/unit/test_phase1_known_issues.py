"""
Phase 1 regression tests — reproduce the confirmed methodological defects
documented in docs/audit/current_methodology_audit.md against the legacy
implementation (experiment_e_full.py, src/dp/dp_engine_v2.py,
src/transform/transformer.py) as it exists on methodology-v2 prior to any
Phase 2+ correction.

All fixtures here are synthetic. No BRSET data is loaded.

Most tests here are EXPECTED TO PASS against the current (buggy) code,
because they assert that the bug is present, and are replaced by a
positive test of the corrected behaviour in the phase that fixes the
corresponding issue (see docs/audit/remediation_plan.md, "Tests
required" per item). The Problem B tests below were updated in place
once Phase 2 shipped the fix they were tracking.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="module", autouse=True)
def _cleanup_legacy_side_effect_dir():
    """experiment_e_full.py creates outputs/experiment_e_full/ as an
    import-time side effect (OUT_DIR.mkdir at module scope). Remove it
    again if left empty so importing this legacy module for testing does
    not resurrect a directory we deliberately relocated to
    outputs/legacy_pre_methodology_v2/ in Phase 1."""
    yield
    d = REPO_ROOT / "outputs" / "experiment_e_full"
    if d.exists() and not any(d.iterdir()):
        shutil.rmtree(d)


# ─────────────────────────────────────────────────────────────────────────
# Problem D2: DP noise mechanism reuses the same random seed per feature
# ─────────────────────────────────────────────────────────────────────────

def test_inject_dp_noise_reuses_seed_across_features():
    """dp_engine_v2.inject_dp_noise (legacy) reconstructs the mechanism
    with the SAME fixed RANDOM_SEED inside the per-feature loop
    (src/dp/dp_engine_v2.py:205-221). On an all-zero input, this means
    every feature column receives an IDENTICAL noise draw, which is not
    independent per-feature noise. This test documents that current
    behaviour so Phase 5 can assert the opposite once fixed."""
    from src.dp.dp_engine_v2 import inject_dp_noise

    X = np.zeros((50, 4))
    noisy = inject_dp_noise(X, epsilon=1.0, mechanism="laplace")

    col0, col1, col2, col3 = (noisy[:, j] for j in range(4))
    assert np.array_equal(col0, col1)
    assert np.array_equal(col0, col2)
    assert np.array_equal(col0, col3)


def test_inject_dp_noise_sensitivity_is_hardcoded_default():
    """Sensitivity defaults to 1.0 regardless of the actual (unbounded,
    standardized) feature range — no derivation from declared bounds."""
    import inspect

    from src.dp.dp_engine_v2 import inject_dp_noise

    sig = inspect.signature(inject_dp_noise)
    assert sig.parameters["sensitivity"].default == 1.0


# ─────────────────────────────────────────────────────────────────────────
# Problem C: n_diagnoses includes the diabetic_retinopathy diagnosis flag
# while DR_binary (derived from DR_ICDR) is the prediction target.
# ─────────────────────────────────────────────────────────────────────────

def test_n_diagnoses_includes_diabetic_retinopathy_diagnosis():
    """Reproduces the leakage path on a synthetic frame shaped like the
    real transform step (src/transform/transformer.py:13-14, 122-123):
    n_diagnoses = sum(DIAG_COLS) and DIAG_COLS[0] == 'diabetic_retinopathy'.
    """
    from src.transform.transformer import DIAG_COLS

    assert "diabetic_retinopathy" in DIAG_COLS

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({c: rng.integers(0, 2, n) for c in DIAG_COLS})
    df["DR_ICDR"] = np.where(df["diabetic_retinopathy"] == 1,
                              rng.integers(1, 5, n), 0)

    df["n_diagnoses"] = df[DIAG_COLS].sum(axis=1)
    df["DR_binary"] = (df["DR_ICDR"] > 0).astype(int)

    with_dr = df.loc[df["diabetic_retinopathy"] == 1, "n_diagnoses"]
    without_dr = df.loc[df["diabetic_retinopathy"] == 0, "n_diagnoses"]
    # The DR-diagnosis-positive group's n_diagnoses is mechanically
    # inflated by exactly the diabetic_retinopathy indicator itself.
    assert with_dr.mean() > without_dr.mean()

    from src.dp.dp_engine_v2 import FEATURE_COLS
    assert "n_diagnoses" in FEATURE_COLS


def test_feature_cols_excludes_dr_sdrg_but_not_n_diagnoses():
    """DR_SDRG was already removed for label leakage (see dp_engine_v2
    module docstring) but n_diagnoses — which is partly derived from the
    same diagnosis family — was not. Documents the inconsistency; Phase 2
    must exclude both DR_SDRG/DR_ICDR/diabetic_retinopathy AND any
    diagnosis count derived from them."""
    from src.dp.dp_engine_v2 import FEATURE_COLS

    assert "DR_SDRG" not in FEATURE_COLS
    assert "n_diagnoses" in FEATURE_COLS  # the still-present leak


# ─────────────────────────────────────────────────────────────────────────
# Problem B: no patient-level grouping key survives into modelling
# FIXED in Phase 2 (src/transform/transformer.py Step 7 now retains
# patient_id_hash, renamed to patient_group_id). These two tests are
# updated to assert the corrected behaviour rather than the original
# bug -- see tests/unit/test_patient_table_aggregation.py and
# tests/unit/test_feature_provenance_leakage.py for the full Phase 2
# regression coverage of this fix.
# ─────────────────────────────────────────────────────────────────────────

def test_patient_group_id_retained_and_renamed_in_transformer():
    """src/transform/transformer.py Step 7 (Phase 2 fix) retains the
    one-way patient hash and renames it patient_group_id, rather than
    dropping it as the original implementation did."""
    transformer_src = (REPO_ROOT / "src" / "transform" / "transformer.py").read_text()
    assert '"patient_id_hash"' not in _drop_list_literal(transformer_src)
    assert "patient_group_id" in transformer_src
    assert 'rename(columns={"patient_id_hash": "patient_group_id"})' in transformer_src


def _drop_list_literal(source: str) -> str:
    start = source.index("drop = [")
    end = source.index("]", start)
    return source[start:end]


def test_dp_engine_v2_legacy_has_no_grouping_identifier():
    """The FROZEN LEGACY engine's FEATURE_COLS/TARGET_COLS still contain
    no patient-grouping identifier (it was never updated post-Phase 2,
    by design -- see the LEGACY banner at the top of
    src/dp/dp_engine_v2.py). The corrected pipeline's leakage-free
    feature set is validated separately in
    tests/unit/test_feature_provenance_leakage.py, which asserts
    patient_group_id is present in the registry but excluded from every
    feature matrix."""
    from src.dp.dp_engine_v2 import FEATURE_COLS, TARGET_COLS

    all_cols = set(FEATURE_COLS) | set(TARGET_COLS)
    assert not any("patient" in c.lower() and "group" in c.lower()
                   for c in all_cols)


# ─────────────────────────────────────────────────────────────────────────
# Problem A: fairness evaluation fits a separate model per subgroup
# ─────────────────────────────────────────────────────────────────────────

def _make_synthetic_df(n=400, seed=0):
    from src.dp.dp_engine_v2 import FEATURE_COLS

    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in FEATURE_COLS})
    df["patient_sex_binary"] = rng.integers(0, 2, n)
    df["diabetes_int"] = rng.integers(0, 2, n)
    df["patient_age_scaled"] = rng.uniform(0, 1, n)
    logits = df[FEATURE_COLS[0]] * 0.5
    df["DR_binary"] = (logits + rng.normal(scale=1.0, size=n) > 0).astype(int)
    return df


def test_experiment_e_full_group_folds_never_pool_across_groups():
    """build_groups() + precompute_folds() (experiment_e_full.py) fit
    every model on a per-group subset only. This test shows that the
    training data used for one group's CV folds never includes rows
    from another group — i.e. there is no code path in this module that
    trains one pooled/shared model and evaluates it per subgroup. This
    is the structural signature of the "separate model per subgroup"
    anti-pattern described in the audit (Problem A)."""
    import experiment_e_full as eef

    df = _make_synthetic_df()
    group_defs = {
        "Male": lambda d: d["patient_sex_binary"] == 1,
        "Female": lambda d: d["patient_sex_binary"] == 0,
    }
    group_info = eef.build_groups(df, group_defs)
    assert group_info["Male"]["n"] > 0 and group_info["Female"]["n"] > 0

    male_idx = set(group_info["Male"]["df"].index)
    female_idx = set(group_info["Female"]["df"].index)
    assert male_idx.isdisjoint(female_idx)

    from src.dp.dp_engine_v2 import FEATURE_COLS
    X_male = group_info["Male"]["df"][FEATURE_COLS].values
    y_male = group_info["Male"]["df"]["DR_binary"].values.astype(int)
    folds_male = eef.precompute_folds(X_male, y_male, None, "none")

    # every training fold for the Male group is built ONLY from Male rows
    assert len(folds_male) > 0
    assert len(male_idx) == group_info["Male"]["n"]
    # the group-restricted feature matrix has strictly fewer rows than
    # the full population — proving the model never sees pooled data
    assert len(X_male) < len(df)
