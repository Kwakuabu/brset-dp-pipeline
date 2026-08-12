# Final Validation Report (Interim — Phase 8 Initial Pass Complete)

**This report is still interim.** It validates Phases 1–7
(methodology design, implementation, synthetic-data testing) plus an
**initial, narrower-than-final Phase 8 pass** (real BRSET data,
2026-08-12, authorised by explicit user instruction). Real-data
results now exist for: Track 1's full prespecified grid; Track 2's
grid (reduced from the prespecified one for a documented compute-cost
reason); and a fairness analysis restricted to one architecture, two
illustrative configurations, one noise seed, and a reduced bootstrap
count. This is real, non-fabricated output, not a placeholder — but it
is not yet the exhaustive final Phase 8 analysis (MLP fairness, more
epsilon values, Track 2's full grid, and a threshold-recalibrated
re-analysis all remain outstanding — Sec 3). This document must be
updated again (not replaced) once that fuller pass completes.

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
| 18 | README reproduces a synthetic run from a clean environment | ✅ | `pytest tests/ -v` documented and verified to pass (203/203 at time of writing) |
| 19 | Corrected code on a clean, reviewable branch | ✅ | `methodology-v2`, small purpose-grouped commits throughout |
| 20 | Final limitations document identifies unresolved items | ✅ | `manuscript/v2/sections/10_limitations.md`, Sec 3 below |

## 3. Phase 8 initial pass: what was run, on real data

Run on 2026-08-12, real BRSET v1.0.2 data (`data/labels_brset.csv`,
credentialed access — `docs/governance/data_access_and_ethics.md`).

- **Dataset fingerprint:** `a2a6cf948b1b0300` (hash of column names,
  dtypes, and non-null counts — no patient value exposed;
  `scripts/build_real_patient_table.py`).
- **Cohort:** 16,266 images, 8,524 unique patients, 1-4 images/patient.
  45 patients (0.5%) had inconsistent eye-level demographics, logged
  not silently resolved. **0 patients excluded** by the complete-case
  filter — all 14 primary features had 0 missing values once the
  transform pipeline's existing age-imputation step was correctly
  applied (see the correction in Sec 5 below).
- **Track 1** (`scripts/run_track1_full.py`): full prespecified grid —
  2 architectures × 4 epsilons × 3 seeds × 25 folds, plus a
  non-private comparator on the same folds. **0 training failures.**
  Achieved epsilon within ~0.006 of every target (e.g. target 2.0 →
  mean achieved 1.9947 across seeds/folds).
- **Track 2** (`scripts/run_track2_reduced.py`): grid reduced from
  `configs/privacy_track2.yaml` for a documented, measured reason (the
  full grid was timed at ~6.5h, SVM dominating at ~4.4s/combination) —
  ran 4 architectures × 2 mechanisms × 6 epsilons × 3 replicates × 5
  folds instead. **0 training failures.**
- **Fairness** (`scripts/run_fairness_analysis.py`): shared-model
  analysis (demographics attached post-hoc, never used to retrain),
  logistic architecture, non-private baseline vs. one illustrative
  epsilon=2.0 configuration, all 7 taxonomy schemes, patient-level
  bootstrap (300 replicates, Holm-corrected across schemes) — scope
  reduced to one noise seed after a first 1000-replicate/3-seed attempt
  was killed by the environment with no output at all (documented, not
  silently retried at the same size).
- **Every real-data invariant held:** patient-overlap and leakage
  guards never triggered across any fold/config in either track (they
  would have raised, not silently passed, had they triggered).
- `manuscript/v2/manuscript_v2.md` rebuilt from these artifacts — the
  Results section for the four analyses that ran shows real tables,
  not `PENDING CORRECTED ANALYSIS`.

**A substantively important real finding surfaced by this run:** at
the default 0.5 threshold, Track 1's DP-SGD models show sensitivity
≈0 across nearly every tested epsilon (both architectures), while
ROC-AUC remains ≈0.85-0.90 — the model retains ranking ability but is
non-functional as a screening classifier under this dataset's ~7.5%
DR prevalence without threshold recalibration. The non-private
baseline shows the same collapse for large, low-prevalence subgroups
(e.g. NonDiabetic, `outputs/fairness/subgroup_metrics_summary.csv`).
This is exactly the scenario Phase 6's `nested_threshold_runner.py`
was built for; a threshold-recalibrated re-analysis of Track 1 is
listed as outstanding work (Sec 6), not glossed over.

**Two real bugs were caught and fixed during this run** (not
pre-specified — found by actually running the pipeline on real data):
(1) a `pandas.groupby` silently dropping the non-private comparator's
rows due to a `NaN` grouping key in `run_track1_full.py`, fixed and
recomputed from already-saved raw predictions without retraining; (2)
a bootstrap p-value that floored to `1e-300` for a unanimous 300/300
bootstrap result, then **collapsed back to a displayed `0.0`** once
rounded for a CSV — silently reintroducing the exact p=0.0 bug
`safe_p_value` exists to prevent. Fixed with the standard continuity
correction and relocated into `brset_dp_pipeline/statistics/
bootstrap.bootstrap_p_value` as a tested, reusable utility.

## 4. Known unresolved items (carried forward, not silently dropped)

1. **Phase 8 is an initial pass, not exhaustive.** MLP-architecture
   fairness, additional epsilon values, Track 2's full prespecified
   grid, and a threshold-recalibrated Track 1 re-analysis remain.
2. **Image-quality field semantics unverified** against an
   authoritative BRSET data dictionary.
3. **`n_non_dr_diagnoses` concurrency caveat** — same grading session
   as the DR target.
4. **Track 1 model-release composition accounting not implemented**
   (no model weights are exported, so this is currently moot, but
   would need to be built before any release).
5. **Track 2 provides no complete formal local-DP proof** — a
   documented scope limit, not an oversight.
6. **BRSET's full legal DUA text was not read clause-by-clause** —
   only the PhysioNet listing's summary metadata was verified.
7. **Whether this analysis needs separate institutional review** is
   explicitly not determined by this repository's documentation.
8. **No unified CLI** for the corrected pipeline yet — components are
   composed programmatically (see README and
   `manuscript/v2/sections/09_reproducibility.md`).
9. **No value-by-value manuscript-to-CSV trace has been written yet**
   for the Phase 8 numbers now in `manuscript/v2/manuscript_v2.md` —
   the automated consistency test
   (`tests/integration/test_manuscript_v2_consistency.py`) verifies the
   *mechanism* (every number the builder emits comes from a loaded
   CSV), but a human-readable table mapping each manuscript number to
   its source row is still open work for the fuller Phase 8 pass.

## 5. Correction to a previously reported Phase 4 finding

The Phase 4 smoke check reported ~34% of real patients missing a
primary feature value. Phase 8 traced this to a bug in that ad-hoc
script — it computed `patient_age_scaled` from raw, unimputed
`patient_age` instead of `transformer.py`'s existing imputed version.
The properly replicated pipeline (`scripts/build_real_patient_table.py`,
pinned to `transformer.py`'s actual source by
`tests/unit/test_real_transform_matches_transformer.py`) shows 0
missing values across all 14 primary features for all 8,524 patients.
Corrected everywhere this was previously stated: this document,
`docs/audit/remediation_plan.md`, `manuscript/v2/sections/
10_limitations.md`, `README.md`.

## 6. Commands used to produce this validation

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

## 7. What a fuller Phase 8 pass must still add to this report

- Fairness analysis for the MLP architecture and additional epsilon
  values; Track 2's full prespecified grid (or a further-justified
  reduction, if the full grid remains infeasible).
- A threshold-recalibrated re-analysis of Track 1 addressing the
  default-threshold sensitivity collapse (Sec 3).
- A value-by-value trace from every number in
  `manuscript/v2/manuscript_v2.md` back to a specific
  `outputs/<track>/...csv` row (Sec 4, item 9).
- An updated Sec 4 reflecting which items were closed and which
  remain.
