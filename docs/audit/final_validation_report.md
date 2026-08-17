# Final Validation Report

**Update (2026-08-16/17):** an independent audit found the fairness
comparison described below (Sec 6 and elsewhere) confounded by
threshold policy — non-private Track 1 models were only ever evaluated
at the default 0.5 threshold while DP models were also
nested-threshold-calibrated. This was corrected on branch
`manuscript-threshold-correction`; the corrected fairness numbers,
threshold-policy methodology, and the reversed sex-gap finding are in
`docs/audit/final_manuscript_correction_log.md` (Part B and the Part H
final report), and the submission-track manuscript is now
`manuscript/draft_for_human_review/manuscript_draft.md`, not
`manuscript/v2/manuscript_v2.md`. Everything below this notice
describes the pre-correction state and remains accurate for the parts
of the methodology the correction did not touch (formal-DP mechanism,
leakage controls, evaluation design, Track 1/Track 2 base grids) — it
is retained unchanged for provenance rather than rewritten in place.

**All prespecified primary-analysis scope is now complete on both
privacy tracks.** This report validates Phases 1–7 (methodology
design, implementation, synthetic-data testing) plus a three-part
Phase 8 real-data pass (2026-08-12 through 2026-08-14, authorised by
explicit user instruction). Part 1: Track 1's full prespecified grid,
Track 2's grid (reduced, documented reason), and an initial narrow
fairness pass. Part 2 (closing out three of that pass's four open
items): a threshold-calibrated re-analysis of Track 1, and a fairness
analysis expanded to both architectures across the full epsilon grid
using those calibrated predictions, plus this report's value-by-value
manuscript trace (`docs/audit/manuscript_value_trace.md`). Part 3:
Track 2's full prespecified grid (`configs/privacy_track2.yaml` — 4
architectures x 2 mechanisms x 15 epsilons x 5 replicates x 25 folds =
15,000 combinations, 0 failures, `scripts/run_track2_full.py`), which
supersedes the earlier documented compute-cost reduction as the
primary Track 2 result (the reduced grid is retained in the repository
and manuscript as a secondary, smaller-scope cross-check). This is
real, non-fabricated output, not a placeholder.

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
| 18 | README reproduces a synthetic run from a clean environment | ✅ | `pytest tests/ -v` documented and verified to pass (208/208 at time of writing) |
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
  folds instead. **0 training failures.** (Superseded as the primary
  Track 2 result by the full-grid run in Sec 3 Part 3 below; retained
  here as a secondary cross-check.)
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
was built for.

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

### Part 2 (2026-08-13): threshold recalibration and fairness expansion

`brset_dp_pipeline/privacy/dpsgd_nested_threshold.py` extends the same
inner-train/inner-validation-split discipline `nested_threshold_
runner.py` already used for sklearn models to the Opacus DP-SGD
models — proven test-fold-independent the same way (corrupting outer-
test labels does not change the selected threshold).
`scripts/run_track1_threshold_recalibrated.py` ran both architectures
× all 4 epsilons × seed 1001 × the same 25 folds as the original
Track 1 run, 0 failures, ~10.4 min. **Sensitivity recovers from ~0.0
to 0.81-0.85 across every epsilon, both architectures**, once the
threshold is calibrated on held-out data instead of left at 0.5 —
confirming the default-threshold collapse was a threshold artifact,
not a failure of the DP-SGD models to learn.

`scripts/run_fairness_analysis_expanded.py` then ran fairness across
both architectures × the full epsilon grid (70 rows: 10 configs × 7
schemes), using these calibrated predictions for every DP
configuration (the default-threshold predictions would have made
every gap trivially ~0 for the wrong reason — a non-functional
classifier, not equalized performance). **Finding: DP's effect on the
sensitivity gap is heterogeneous and non-monotonic across demographic
axes.** Relative to the non-private baseline: the sex gap *increases*
under DP (~0.001 → ~0.07-0.09, stable across epsilon, both
architectures); the diabetes-status gap *decreases substantially*
(~0.33-0.35 → ~0.02-0.07); age_band increases moderately (~0.13-0.15
→ ~0.17-0.23); the three-way intersection gap stays large throughout
(~0.43-0.44 → ~0.48-0.54). This is reported as axis-dependent, not as
a universal claim in either direction — see `outputs/fairness/
gap_summary_expanded.csv` for the full table with bootstrap CIs and
Holm-corrected p-values.

### Part 3 (2026-08-13/14): Track 2's full prespecified grid

`scripts/run_track2_full.py` ran Track 2's grid exactly as specified
in `configs/privacy_track2.yaml`, with no reduction: 4 architectures ×
2 mechanisms × 15 epsilons × 5 replicates × 25 folds = 15,000
combinations, **0 training failures**. This supersedes
`scripts/run_track2_reduced.py`'s output as the primary Track 2
result; the reduced-grid output remains in the repository and the
manuscript's Results section as a secondary, smaller-scope
cross-check, not deleted or overwritten.

The run was executed as 120 checkpointed chunks (one per architecture
× mechanism × epsilon combination, each covering all 5 replicates ×
25 folds) across several separate process launches between
2026-08-13 and 2026-08-14, after this execution environment was
repeatedly observed to kill long-running background processes at
roughly the 30-40 minute mark (cause not fully diagnosed — no OOM, no
reboot, and no sleep event found in system logs for any of the
kills). Per-chunk seeds are content-keyed via `derive_child_seed`
(`brset_dp_pipeline/privacy/perturbation.py` — same master seed +
same (architecture, mechanism, epsilon, fold, replicate) key always
derives the same seed, regardless of execution order or how the grid
is partitioned across process launches), so splitting the run into
chunks and resuming across sessions is bit-for-bit equivalent to one
uninterrupted run. Chunk-level checkpoints are written atomically
(temp file + rename) so a kill mid-write never leaves a checkpoint
file that exists but is truncated. The script only writes the final
combined `outputs/track2_perturbation_robustness/full/{summary,
composition_summary}.csv` once all 120 chunks are confirmed present
on disk; a partial run never produces a file that looks like a
complete result.

**Finding: the full grid confirms the reduced grid's
architecture-level pattern held across the finer 15-point epsilon
resolution.** Across all epsilons, SVM alone retains meaningful
sensitivity under perturbation (mean ≈0.79, range ≈0.69-0.90 across
the grid) while Logistic Regression, Random Forest, and MLP collapse
toward ~0 sensitivity (Random Forest: exactly 0.0 at every tested
epsilon) despite retaining high accuracy — the same default-threshold
screening-classifier failure mode already documented for Track 1
(Sec 3 Part 2 above), now confirmed on the full epsilon grid rather
than the reduced grid's 6 points. See `outputs/
track2_perturbation_robustness/full/summary.csv` for the complete
per-(architecture, mechanism, epsilon) table.

## 4. Known unresolved items (carried forward, not silently dropped)

1. **Image-quality field semantics unverified** against an
   authoritative BRSET data dictionary.
2. **`n_non_dr_diagnoses` concurrency caveat** — same grading session
   as the DR target.
3. **Track 1 model-release composition accounting not implemented**
   (no model weights are exported, so this is currently moot, but
   would need to be built before any release). This now also covers
   the threshold-selection step itself (Sec 3 Part 2) — its own
   release cost is likewise not accounted for, documented as an
   extension of this same limitation, not a new one.
4. **Track 2 provides no complete formal local-DP proof** — a
   documented scope limit, not an oversight. (Track 2's *grid* is now
   full-scope — see Sec 3 Part 3 — this item is about the mechanism's
   theoretical guarantee, not the experiment's coverage.)
5. **BRSET's full legal DUA text was not read clause-by-clause** —
   only the PhysioNet listing's summary metadata was verified.
6. **Whether this analysis needs separate institutional review** is
   explicitly not determined by this repository's documentation.
7. **No unified CLI** for the corrected pipeline yet — components are
   composed programmatically (see README and
   `manuscript/v2/sections/09_reproducibility.md`).

**Closed since the previous version of this report:** MLP-architecture
fairness and additional epsilon values (Sec 3 Part 2); a
threshold-recalibrated Track 1 re-analysis (Sec 3 Part 2); the
value-by-value manuscript trace (`docs/audit/
manuscript_value_trace.md`); Track 2's full prespecified grid
(Sec 3 Part 3) — the only remaining scope limit named in the previous
version of this report.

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

## 7. Status

Every item this section previously tracked as remaining (Track 2's
full prespecified grid, MLP fairness and additional epsilons,
threshold recalibration, the value-by-value manuscript trace) is now
done — see Sec 3 Parts 1–3 and `docs/audit/manuscript_value_trace.md`.
What remains outstanding is Sec 4's list of items that are documented
scope limits or open questions by nature, not scheduled work items
(the formal local-DP proof for Track 2, model-release composition
accounting, unverified BRSET field semantics, and the institutional-
review determination this repository explicitly does not make).
