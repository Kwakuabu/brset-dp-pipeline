# Final Validation Report (Interim — Phase 8 Not Yet Run)

**This report is interim.** It validates Phases 1–7 (methodology
design, implementation, and synthetic-data testing) of the
`methodology-v2` remediation. It does **not** validate any real-data
result, because none exists yet — Phase 8 is gated behind explicit
authorisation. This document must be updated (not replaced) once
Phase 8 runs, with a new section confirming every displayed
manuscript value traces to a corrected real-data result artifact.

## 1. What was audited and what was built

`docs/audit/current_methodology_audit.md` documents every confirmed
defect in the pre-remediation implementation, each traced to specific
files and line ranges. `docs/audit/remediation_plan.md` maps every
defect (items A–L) to the file(s) that fix it, its status, and the
tests that prove the fix — that document, not this one, is the
authoritative phase-by-phase status; this report summarizes it.

All eight problems named in the remediation brief (fairness
per-subgroup training; patient-level leakage; target leakage; no
formal DP; overlapping fairness taxonomy; insufficient fairness
metrics; invalid cross-validation design; statistics over correlated
samples; unvalidated RDP/zCDP accounting; missing uncertainty
reporting; clinical overclaiming; governance documentation gaps) have
a corresponding **DONE (synthetic-validated)** entry in
`docs/audit/remediation_plan.md`.

## 2. Acceptance criteria checklist

Checked against the 20 acceptance criteria in the task brief. Each
maps to a specific test or artifact — checked, not asserted from
memory:

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | `patient_group_id` never in a feature matrix | ✅ | `feature_provenance.assert_no_leakage`, enforced at every runner's entry point; `tests/unit/test_feature_provenance_leakage.py` |
| 2 | No patient overlap train/test | ✅ | `evaluation/patient_overlap.py`, called in `folds.py` (generation-time) and every runner (use-time); `tests/unit/test_folds.py`, `test_patient_overlap.py` |
| 3 | No target-derived feature in primary model | ✅ | `configs/feature_provenance.csv` registers `DR_SDRG`/`DR_ICDR`/`diabetic_retinopathy`/legacy `n_diagnoses` as `EXCLUDED`; parametrized leakage tests |
| 4 | Formal-DP results use a verified accountant | ✅ | Opacus RDP accountant, `privacy_engine.get_epsilon()`; `tests/integration/test_dpsgd_runner.py` |
| 5 | Achieved epsilon and delta recorded | ✅ | `PrivacyRunRecord` (`target_epsilon`, `achieved_epsilon`, `delta`, ...) |
| 6 | Formal privacy unit is one patient | ✅ | One-row-per-patient table (Phase 2) + Opacus per-example DP-SGD; documented in `docs/methodology/privacy_threat_model.md` Sec 2 |
| 7 | Independent DP-noise seeds used and tested | ✅ | `noise_seeds` per config; `test_different_noise_seeds_give_different_predictions`, `test_achieved_epsilon_identical_across_noise_seeds_same_config` |
| 8 | Fairness metrics from one population model's predictions | ✅ | `oof_runner.py` fits one model per fold; `fairness/attach.py` merges demographics post-hoc; `test_one_model_per_fold_covers_every_subgroup` |
| 9 | Subgroup definitions exhaustive/mutually exclusive | ✅ | 7 schemes, all parametrically tested (`test_taxonomy.py`) |
| 10 | Fairness gap uncertainty calculated directly | ✅ | `bootstrap_gap_directly`, tested against endpoint-subtraction |
| 11 | Multiple comparisons corrected | ✅ | Holm/BH, validated to 1e-10 against `statsmodels` |
| 12 | No test reports p=0.0 | ✅ | `safe_p_value` floor, tested including a `diffs=0` degenerate case |
| 13 | No hard-coded local paths remain | ✅ (corrected package) | No `brset_dp_pipeline/` file hardcodes a path; `experiment_e_full.py`'s legacy hardcoded path is untouched by design (frozen legacy) |
| 14 | No credentialed data, secrets, or DBs tracked | ✅ | `scripts/check_no_data_or_secrets.py` against 186 tracked files, zero violations; `.gitignore` anchored to repo root |
| 15 | Synthetic CI passes without BRSET access | ✅ | `.github/workflows/ci.yml`; every test uses `tests/fixtures/synthetic_brset.py` |
| 16 | Legacy outputs cannot be mistaken for corrected results | ✅ | Relocated to `outputs/legacy_pre_methodology_v2/` with a README; every legacy script carries an in-file LEGACY banner |
| 17 | New manuscript values generated, not manually typed | ✅ | `manuscript/v2/build_manuscript_v2.py`; consistency-tested against a fabricated result artifact |
| 18 | README reproduces a synthetic run from a clean environment | ✅ | `pytest tests/ -v` documented and verified to pass (182/182 at time of writing) |
| 19 | Corrected code on a clean, reviewable branch | ✅ | `methodology-v2`, small purpose-grouped commits throughout |
| 20 | Final limitations document identifies unresolved items | ✅ | `manuscript/v2/sections/10_limitations.md`, Sec 3 below |

## 3. Known unresolved items (carried forward, not silently dropped)

1. **No real-data results exist.** This is the largest open item —
   everything above is validated on synthetic fixtures only.
2. **Missing-value strategy undefined.** ~34% of real patients have a
   missing primary feature value (real-data smoke check, Phase 4); no
   imputation rule is chosen yet.
3. **Image-quality field semantics unverified** against an
   authoritative BRSET data dictionary.
4. **`n_non_dr_diagnoses` concurrency caveat** — same grading session
   as the DR target.
5. **Track 1 model-release composition accounting not implemented**
   (no model weights are exported, so this is currently moot, but
   would need to be built before any release).
6. **Track 2 provides no complete formal local-DP proof** — a
   documented scope limit, not an oversight.
7. **BRSET's full legal DUA text was not read clause-by-clause** —
   only the PhysioNet listing's summary metadata was verified.
8. **Whether this analysis needs separate institutional review** is
   explicitly not determined by this repository's documentation.
9. **No unified CLI** for the corrected pipeline yet — components are
   composed programmatically (see README).

## 4. Commands used to produce this validation

```bash
pip install -r requirements.txt -r requirements-dev.txt -r requirements-privacy.txt
black --check .
ruff check .
mypy
pytest tests/ -v
python3 scripts/check_no_data_or_secrets.py tracked
python3 manuscript/v2/build_manuscript_v2.py
```

All pass as of the commit this file was added in.

## 5. What Phase 8 must add to this report

- The dataset fingerprint and version actually used.
- Confirmation that the real-data run passed every invariant tested
  here (no patient overlap, no leakage, achieved-epsilon recorded,
  etc.) against real data, not just synthetic fixtures.
- A value-by-value trace from every number in the rebuilt
  `manuscript/v2/manuscript_v2.md` back to a specific
  `outputs/<track>/...csv` row.
- An updated Sec 3 reflecting which unresolved items were closed
  during Phase 8 and which remain.
