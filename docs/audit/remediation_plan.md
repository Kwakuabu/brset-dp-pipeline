# Remediation Plan

Maps every issue in `docs/audit/current_methodology_audit.md` to
affected files, scientific consequence, proposed correction, required
tests, and status. Status is updated at the end of every phase; this
file is the single source of truth for "is X actually fixed yet."

Status values: `PLANNED` (not started) · `IN PROGRESS` · `DONE
(synthetic-validated)` · `DONE (real-data-validated)` · `BLOCKED`.

---

## A. Fairness trains a separate model per subgroup

- **Affected files:** `experiment_e_full.py`, `experiment_e.py`
  (to be replaced); new: `brset_dp_pipeline/fairness/`,
  `brset_dp_pipeline/evaluation/`
- **Scientific consequence:** reported "fairness gaps" reflect
  differences between independently trained, differently-sized models,
  not the behavior of one deployed model — invalidates every fairness
  claim in the current manuscript.
- **Proposed correction:** one model per (outer fold × architecture ×
  privacy config × seed) fit on the full population training split;
  predict on the full population test split; attach demographic
  attributes to predictions *after* prediction; compute subgroup
  metrics from those shared predictions. Persist fold-level predictions
  with stable IDs (patient_group_id, fold_id, run_id).
- **Tests required:** one fitted model instance produces predictions
  for every subgroup present in a test fold (assert single
  `model.fit` call precedes all subgroup metric computation for a
  given fold/config); no per-subgroup `.fit()` call exists in the
  fairness path except an explicitly labeled sensitivity analysis.
- **Status:** DONE (synthetic-validated). Phase 3's `oof_runner.py`
  provides the shared-model harness (one model per fold, predictions
  for every patient before demographics are attached). Phase 6 closes
  the remaining piece: `brset_dp_pipeline/fairness/attach.py`
  (`attach_group_labels`) merges demographic labels onto already-
  produced predictions with no `.fit()` call anywhere in the module;
  `brset_dp_pipeline/fairness/disparity.py`
  (`compute_group_metrics`) computes every subgroup's metrics from
  those shared, post-hoc-labeled predictions; fold-level predictions
  already carry stable IDs (`patient_group_id`, `fold_id`, `config_id`
  — Phase 3). Full chain tested end-to-end:
  `tests/unit/test_attach.py`, `tests/unit/test_disparity.py`, plus
  the Phase 3 mechanics test
  (`tests/integration/test_oof_runner.py::
  test_one_model_per_fold_covers_every_subgroup`). No per-subgroup
  `.fit()` call exists anywhere in `brset_dp_pipeline/fairness/`.

## B. Patient-level leakage (no grouping key survives to modelling)

- **Affected files:** `src/extract/extractor.py`,
  `src/transform/transformer.py`; new:
  `brset_dp_pipeline/data/patient_table.py`,
  `brset_dp_pipeline/evaluation/folds.py`
- **Scientific consequence:** if any patient contributes multiple
  images, train/test leakage at the patient level is possible and
  currently unmeasured — all reported generalization performance is of
  unknown validity.
- **Proposed correction:** retain a non-reversible `patient_group_id`
  (derived from the existing hash, or the existing hash itself) through
  transform → analytics → modelling; use it only for grouping/
  deduplication/fold assignment, never as a feature; build the primary
  one-row-per-patient analytical table (see item under "patient unit
  definition" below); add a hard abort if any patient appears in both
  train and test.
- **Tests required:** no-patient-overlap invariant across all folds
  (synthetic fixture with known repeated patient IDs); grouping
  identifier provably excluded from every feature matrix and exported
  model; record/patient count logging test.
- **Status:** DONE (synthetic-validated). `src/transform/
  transformer.py` Step 7 now retains the one-way patient hash, renamed
  `patient_group_id` (HMAC-SHA256 with a project secret salt via
  `brset_dp_pipeline/data/patient_group_id.py` — stronger than the
  legacy unsalted hash, documented in
  `docs/methodology/patient_unit_definition.md` Sec 2).
  `brset_dp_pipeline/evaluation/patient_overlap.py` provides the hard
  abort check (`validate_no_patient_overlap`,
  `assert_one_row_per_patient`); `feature_provenance.assert_no_leakage`
  enforces exclusion from feature matrices. Tests:
  `tests/unit/test_patient_group_id.py`,
  `tests/unit/test_patient_overlap.py`,
  `tests/unit/test_patient_table_aggregation.py`
  (`test_output_is_one_row_per_patient`). Smoke-validated (not a
  claimed result) against the real local `data/labels_brset.csv`
  shape: 16,266 images, 8,524 unique patients, records/patient
  min/median/max = 1/2/4, matching the count in
  `docs/methodology/patient_unit_definition.md` Sec 1. **Not yet
  wired into an actual train/test fold generator** — that integration,
  including exercising `validate_no_patient_overlap` against a real
  fold split, is Phase 3.

## C. Target leakage via `n_diagnoses`

- **Affected files:** `src/transform/transformer.py`,
  `src/dp/dp_engine_v2.py` (`FEATURE_COLS`)
- **Scientific consequence:** DR-prediction utility (F1/AUC) is
  inflated by an unquantified amount because a DR-diagnosis-derived
  count is used as a predictor.
- **Proposed correction:** exclude `DR_SDRG`, `DR_ICDR`,
  `diabetic_retinopathy`, and any diagnosis count that includes it;
  add `n_non_dr_diagnoses` (sum of `DIAG_COLS` minus
  `diabetic_retinopathy`) as the replacement feature; build a
  machine-readable feature provenance registry (name, source column,
  transformation, time-of-availability, clinically-available-at-
  prediction-time flag, leakage assessment, included/excluded, reason).
- **Tests required:** automated leakage test that fails the build if
  any forbidden target-derived column enters the feature matrix for
  the DR-prediction task.
- **Status:** DONE (synthetic-validated). `transformer.py` Step 6 now
  computes `n_non_dr_diagnoses` (excludes `diabetic_retinopathy` from
  the sum entirely, not subtracted after the fact).
  `configs/feature_provenance.csv` +
  `brset_dp_pipeline/data/feature_provenance.py` implement the
  machine-readable registry (`load_registry`,
  `get_primary_feature_columns`, `get_feature_set`,
  `get_forbidden_columns`, `assert_no_leakage` /
  `LeakageError`) with all required fields (source column,
  transformation, time-of-availability, clinically-available flag,
  leakage assessment, status, reason) for every column ever considered
  as a DR-prediction feature, including the three named sensitivity
  feature sets (`demographic_clinical_history`,
  `image_quality_anatomical`, `combined_leakage_free`). Automated
  leakage tests in `tests/unit/test_feature_provenance_leakage.py`
  parametrically assert `assert_no_leakage` raises for every forbidden
  column (`DR_SDRG`, `DR_ICDR`, `diabetic_retinopathy`, `n_diagnoses`,
  `patient_group_id`, `patient_sex_binary`, `diabetes_int`,
  `DR_binary_patient`, `exam_eye`) and passes for the clean primary
  feature set; `tests/unit/test_patient_table_aggregation.py` includes
  a hand-computed case proving `diabetic_retinopathy` never
  contributes to `n_non_dr_diagnoses`. Smoke-validated end-to-end
  against real local data: `assert_no_leakage` passes on the real
  14-column primary feature matrix built from
  `data/labels_brset.csv`. **Documented, not silently resolved,
  residual caveat:** `n_non_dr_diagnoses` is established via the same
  clinical grading session as the DR target (concurrent- rather than
  prior-diagnosis information) — see
  `docs/methodology/patient_unit_definition.md` Sec 3.4.

## D. No formal end-to-end differential privacy

- **Affected files:** `src/dp/dp_engine_v2.py` (`inject_dp_noise`,
  `evaluate_with_dp`); new: `brset_dp_pipeline/privacy/models_torch.py`,
  `brset_dp_pipeline/privacy/dpsgd_runner.py`,
  `brset_dp_pipeline/privacy/bounds.py`,
  `configs/privacy_track1.yaml`, `configs/feature_bounds.yaml`,
  `requirements-privacy.txt`
- **Scientific consequence:** the pipeline's central claim — "this is
  differentially private machine learning" — is not supported. There
  is a confirmed per-feature seed-reuse bug, an undocumented/unbounded
  sensitivity assumption, unaccounted composition across features, and
  no accountant.
- **Proposed correction:** implement Track 1 (primary, formal) using
  Opacus DP-SGD (pinned exact version) for logistic regression and an
  MLP, operating on the one-row-per-patient table so record-level DP
  corresponds to patient-level DP; documented, training-fold-
  independent feature bounds; per-sample gradient clipping; formal
  accountant; explicit target epsilon, delta (rule-based, `< 1/N`),
  achieved epsilon recorded (not assumed); multiple independent DP
  noise seeds; non-private comparator per architecture. Track 2
  (existing perturbation approach) relabeled and separated — see item
  E below.
- **Tests required:** accountant reference-value tests; target vs.
  achieved epsilon test; independent-noise-stream test (different
  seeds ⇒ different noised outputs, same seed ⇒ reproducible);
  reproducibility-under-same-seed test.
- **Status:** DONE (synthetic-validated). No engineering blocker was
  hit — Opacus 1.5.4 / torch 2.11.0 were already present in this
  environment and pinned in `requirements-privacy.txt`. Implemented:
  `brset_dp_pipeline/privacy/models_torch.py` (linear + one-hidden-
  layer MLP, no BatchNorm, `ModuleValidator`-clean), `privacy/
  bounds.py` (fixed training-fold-independent min-max scaling from
  `configs/feature_bounds.yaml`, replacing `StandardScaler` for this
  track specifically — see item below on why), `privacy/
  dpsgd_runner.py` (`run_outer_cv_dp` / `run_outer_cv_nonprivate`,
  reusing the exact same `Fold` objects as every other track).
  `compute_delta(n) = 1/(10n)`, computed per fold, always `< 1/n`.
  `achieved_epsilon` read from `privacy_engine.get_epsilon(delta)`
  after training, not assumed — 10 integration tests validate this
  directly, including `abs(achieved_epsilon - target_epsilon) < 0.5`
  for both architectures, `achieved_epsilon` provably identical across
  noise seeds for the same config (a property of the mechanism, not
  the draw), different seeds provably giving different predictions,
  and exact reproducibility under the same seed. No manual RDP/zCDP
  re-derivation exists in Track 1 (item I is satisfied for this track
  by not re-implementing accountant math at all, only by correctly
  invoking Opacus's own accountant). Full documentation:
  `docs/methodology/privacy_threat_model.md` (privacy unit,
  neighbouring-datasets definition, delta policy, accountant,
  multi-seed semantics, explicit no-recommended-epsilon statement,
  model-release/composition limitations, `secure_mode=False`
  limitation). 17 new tests; full suite 92/92. Smoke-validated (not a
  claimed result) end-to-end against real local data: 4,519-patient
  training fold, `achieved_epsilon=1.993` for `target_epsilon=2.0`,
  `delta=0.0000221` matching `1/(10·4519)` exactly. **Correction to an
  item previously logged here as an open finding:** the Phase 4 smoke
  check reported ~34% of real patients (8,524 → 5,649) missing at
  least one primary feature value. That number was traced in Phase 8
  to a bug in the ad-hoc verification script itself, not the pipeline
  — it computed `patient_age_scaled` directly from raw (unimputed)
  `patient_age` instead of from `patient_age_imputed`
  (`transformer.py` Step 3, which was already part of the corrected
  pipeline and simply wasn't replicated in that quick check). The
  properly replicated pipeline
  (`scripts/build_real_patient_table.py`, which mirrors Steps 1/2/3/6
  exactly) shows **0 missing values across all 14 primary features for
  all 8,524 patients** — see Phase 8 below. This correction is
  recorded here rather than silently overwritten, per the operating
  rule against quietly reusing or revising numbers without a trace.
  Track 1 does not release trained model weights as artifacts (Sec 8
  of the threat model doc) — only OOF predictions and privacy metadata.

## D2. Perturbation-robustness track mislabeled as DP, RNG seed-reuse

- **Affected files:** `src/dp/dp_engine_v2.py`
  (`inject_dp_noise`), `experiment_e_full.py`; new:
  `brset_dp_pipeline/privacy/perturbation.py`,
  `brset_dp_pipeline/privacy/perturbation_runner.py`,
  `configs/privacy_track2.yaml`
- **Scientific consequence:** results currently called "DP-trained
  models" are actually LR/RF/SVM/MLP fit on noise-perturbed
  standardized features with a documented same-seed-per-feature bug —
  neither a valid DP guarantee nor even correctly independent
  perturbation.
- **Proposed correction:** rename throughout to "calibrated
  input-perturbation robustness"; fix RNG via a master seed with
  independent child seeds derived per (fold, architecture, epsilon,
  mechanism, feature, replicate) using `numpy.random.SeedSequence` or
  equivalent; derive sensitivity from declared bounded input ranges
  instead of a hardcoded `1.0`; account for epsilon/delta composition
  correctly across the multiple feature mechanisms; never combine
  Track 2 results with Track 1 privacy conclusions.
- **Tests required:** different seeds ⇒ different noise draws per
  feature (this directly tests the confirmed bug); same master seed ⇒
  full reproducibility; composition accounting test.
- **Status:** DONE (synthetic-validated). Relabeled throughout as
  "calibrated input-perturbation robustness" (`PRIVACY_TRACK_LABEL =
  "track2_perturbation_robustness"` constant, never a free-text string
  chosen per call site — mechanically prevents drift back to "DP-
  trained"). `derive_child_seed()` (hash of master seed + fold +
  architecture + epsilon + mechanism + feature + replicate) gives every
  feature its own independent noise stream —
  `test_no_two_features_ever_share_a_seed_within_one_call` disproves
  the exact bug `test_inject_dp_noise_reuses_seed_across_features`
  (Phase 1) documented. Sensitivity is now derived from the same fixed,
  declared bounds Track 1 uses (`configs/feature_bounds.yaml`) rather
  than assigned `1.0` to unbounded standardized data. Epsilon AND delta
  are both split evenly across features (basic composition) — the
  legacy code only split epsilon and silently passed the full delta to
  every per-feature Gaussian mechanism, meaning the true composed delta
  was `n_features×` the nominal value and was never reported;
  `composed_epsilon`/`composed_delta` are now recorded per row and
  tested to equal the requested total. **Found and fixed a real bug
  during test-writing, not just the pre-specified ones:** diffprivlib's
  classic `Gaussian` mechanism refuses `epsilon > 1` (its tail-bound
  proof requires it); once epsilon is split across few features this
  is hit in practice, not hypothetically — switched to diffprivlib's
  `GaussianAnalytic` (exact calibration, valid for any epsilon > 0),
  documented in `docs/methodology/privacy_threat_model.md` Sec 11 and
  covered by
  `test_gaussian_mechanism_handles_high_per_feature_epsilon_without_error`.
  All four required architectures (LogisticRegression, RandomForest,
  SVM, MLP — `get_track2_models()`) run successfully. `docs/
  methodology/privacy_threat_model.md` Sec 11 states explicitly that no
  complete formal local-DP proof is supplied, that basic (not RDP)
  composition is used, and that Track 2 results must never be combined
  with a Track 1 conclusion. 17 new tests; full suite 109/109.

## E. Fairness definitions overlap / non-exhaustive / age gap

- **Affected files:** `experiment_e_full.py` (`GROUP_DEFS_6`,
  `GROUP_DEFS_8`), `src/dp/dp_engine_v2.py` (`SUBGROUPS`); new:
  `brset_dp_pipeline/fairness/taxonomy.py`
- **Scientific consequence:** the 6-group scheme is not one exhaustive
  partition and silently drops ages 50–59; comparing its gap against
  the 8-group scheme's gap and calling the difference
  "underestimation" compares incomparable group systems.
- **Proposed correction:** explicit taxonomy — sex (M/F); age in
  exhaustive, mutually exclusive bands covering the full range
  including 50–59; diabetes status as a clinical stratifier (not
  automatically protected); 2-way (sex×age, sex×diabetes if
  justified, age×diabetes if justified); 3-way (sex×age×diabetes) only
  where sample size supports it. Minimum evaluable subgroup rule fixed
  in advance; no subgroup dropped post-hoc after seeing performance;
  small-count estimates flagged unstable, not hidden.
- **Tests required:** exhaustiveness/mutual-exclusivity test per
  scheme (every patient assigned to exactly one group within a scheme);
  minimum-N rule enforcement test.
- **Status:** DONE (synthetic-validated). `brset_dp_pipeline/fairness/
  taxonomy.py` implements all seven schemes (`sex`, `age_band`,
  `diabetes_status`, `sex_x_age`, `sex_x_diabetes`, `age_x_diabetes`,
  `sex_x_age_x_diabetes`) as Cartesian products of exhaustive
  single-dimension partitions; `assert_exhaustive_and_mutually_
  exclusive` is a hard check, tested for all seven
  (`tests/unit/test_taxonomy.py`, parametrized). `age_band` uses `<50
  / 50-59 / 60+`, directly fixing the named ages-50-59-omitted bug
  while keeping the legacy code's evident 50/60 thresholds — the
  minimal change that makes the partition exhaustive
  (`test_age_band_50_59_is_not_omitted`). `diabetes_status` carries an
  explicit `is_protected_attribute_scheme=False` flag. `MIN_SUBGROUP_N
  = 30`, `MIN_CLASS_N = 5` prespecified and enforced by
  `subgroup_stability()`, which flags (never drops) unstable rows.
  Structural-incomparability guidance (never compare gaps across
  different schemes) documented in `docs/methodology/
  fairness_evaluation.md` Sec 2.

## F. Fairness metrics limited to Macro-F1 gap

- **Affected files:** `experiment_e_full.py`
  (`evaluate_model_on_folds`, `compute_gap`); new:
  `brset_dp_pipeline/fairness/metrics.py`
- **Scientific consequence:** for a screening task, the metric most
  relevant to clinical harm (false-negative-rate disparity) is never
  computed.
- **Proposed correction:** compute the full clinical metric set
  (sensitivity, specificity, FPR, FNR, PPV, NPV, balanced accuracy,
  macro-F1, ROC-AUC, PR-AUC, Brier score, calibration
  intercept/slope, ECE, demographic-parity difference [labeled
  descriptive], equal-opportunity difference, equalized-odds
  difference, max–min gap for selected clinical metrics) from the same
  shared-model predictions; prespecify sensitivity/FNR disparity as
  primary endpoints for this screening task; threshold selected on
  train/validation only, never on the test fold.
- **Tests required:** threshold-selected-on-training-only test;
  single-class-subgroup graceful handling test; metric computation
  test against known-answer synthetic confusion matrices.
- **Status:** DONE (synthetic-validated).
  `brset_dp_pipeline/fairness/metrics.py` computes the complete
  required set (sensitivity, specificity, FPR, FNR, PPV, NPV, balanced
  accuracy, macro-F1, ROC-AUC, PR-AUC, Brier score, calibration
  intercept/slope, ECE with declared fixed bins) with graceful `NaN`
  degradation (not a crash) for non-estimable cases, verified against
  hand-computed confusion matrices and a well-calibrated synthetic
  reference (`tests/unit/test_metrics.py`, 8 tests).
  `brset_dp_pipeline/fairness/disparity.py` computes
  `demographic_parity_difference` (explicitly labeled descriptive),
  `equal_opportunity_difference` (**primary** endpoint for this
  screening task), `equalized_odds_difference`, and `max_min_gap`
  restricted to `stable` groups (`tests/unit/test_disparity.py`, 7
  tests). Threshold analysis: `brset_dp_pipeline/fairness/
  thresholds.py` implements the default (0.5), a clinically motivated
  target-sensitivity threshold, and a Youden threshold; **genuine**
  train-only selection (not just documented policy) is implemented in
  `brset_dp_pipeline/fairness/nested_threshold_runner.py` via a real
  inner train/validation split inside each outer training fold, proven
  test-fold-independent by directly corrupting the outer test fold's
  labels and confirming the selected threshold is unchanged
  (`tests/integration/test_nested_threshold_runner.py::
  test_removing_test_fold_labels_cannot_change_selected_threshold`).
  25 new tests across metrics/disparity/thresholds/attach/nested-runner.

## G. Cross-validation / evaluation design gaps

- **Affected files:** `src/dp/dp_engine_v2.py`,
  `experiment_e_full.py`; new: `brset_dp_pipeline/evaluation/folds.py`
- **Scientific consequence:** "same outer folds across
  architectures/epsilons" is assumed, not verified; silently dropped
  failed folds and blanket warning suppression can hide real failures
  from the reported means.
- **Proposed correction:** persist patient-level outer fold assignment
  to a versioned file; inner CV within outer-train fold only if
  tuning; identical outer folds reused across architectures/epsilons/
  mechanisms by construction (loaded, not regenerated per config);
  catch only expected exceptions with configuration-identifying logs;
  abort on zero valid folds rather than silently continuing; record
  package versions/platform/runtime with every run.
- **Tests required:** same-outer-folds-across-configs test; abort-on-
  zero-valid-folds test; failed-configuration-is-reported-not-deleted
  test.
- **Status:** DONE (synthetic-validated). `brset_dp_pipeline/
  evaluation/folds.py` generates patient-level outer folds
  (`StratifiedGroupKFold`, grouped by `patient_group_id` as a
  defense-in-depth measure even though the input is already one row
  per patient), validates them (hard abort via `FoldGenerationError`
  on any overlap or empty split), and persists/reloads them to/from a
  versioned JSON file (`save_folds`/`load_folds`, schema version
  `"1.0"`). `brset_dp_pipeline/evaluation/oof_runner.py` is the shared
  harness every later track (Phase 4/5/6) will call: it takes a
  pre-generated `folds` list (never regenerates folds itself, so reuse
  across architectures is structural, not assumed — proven by
  `test_same_folds_reused_across_two_architectures_give_same_test_sets`),
  fits preprocessing on the training fold only
  (`evaluation/preprocessing.py`), catches only `ValueError` (not a
  blanket `except Exception`) for expected per-fold failures (single-
  class training fold, missing patient IDs), logs each with the
  fold/config identifier via `logging` rather than suppressing
  warnings globally, and raises `NoValidFoldsError` if every fold in a
  configuration fails rather than returning an empty/misleading
  summary. `brset_dp_pipeline/evaluation/provenance.py` +
  `brset_dp_pipeline/config/run_config.py` +
  `brset_dp_pipeline/evaluation/run_io.py` provide package-version/
  platform/git-commit capture, a deterministic run ID (config +
  commit hash), and persistence of config/provenance/folds/OOF-
  predictions/fold-reports/failures together under one run directory.
  25 new tests (unit + `tests/integration/test_oof_runner.py`), full
  suite 75/75. **This is also where the Problem A fix becomes
  mechanically real**, not just planned: `oof_runner.py` has no
  per-subgroup branching anywhere — one model is fit per fold on all
  training patients and predicts on all test patients before any
  demographic attribute is attached, proven by
  `test_one_model_per_fold_covers_every_subgroup`. Fairness metric
  computation from these predictions (attaching demographics, computing
  subgroup disparities) is still Phase 6's job — Phase 3 only
  guarantees the predictions themselves are shared-model, leakage-free,
  and patient-overlap-free.

## H. Statistical analysis over correlated samples

- **Affected files:** `src/dp/dp_engine_v2.py` (`bootstrap_ci`,
  `cohens_d`, `experiment_b_v2`), `experiment_e_full.py`
  (`compute_gap`, `build_comparison_and_stats`); new:
  `brset_dp_pipeline/statistics/`
- **Scientific consequence:** CIs computed from 25 correlated CV
  scores understate uncertainty; the fairness-gap CI built by
  subtracting two separate CI endpoints is not a valid CI for the gap;
  Friedman non-significance is mislabeled "invariant"; no multiplicity
  correction despite many tests; `round(p, 6)` can print `p=0.0`.
- **Proposed correction:** patient-level / hierarchical bootstrap
  (patients → folds → DP-noise repetitions) on out-of-fold predictions;
  bootstrap the gap statistic directly, never by CI subtraction;
  Holm or Benjamini–Hochberg correction within each defined comparison
  family, with adjusted and unadjusted p reported; effect sizes with
  CIs; p-values floored to a stated bound, never `0.0`; equivalence
  testing with a prespecified margin for any "no material difference"
  claim; remove or replace the Friedman-based invariance framing;
  explicit exploratory-vs-confirmatory labeling throughout.
- **Tests required:** patient-level bootstrap test; direct
  gap-bootstrap test (vs. endpoint-subtraction, on a synthetic case
  where the two methods disagree); multiplicity-correction test;
  p-value-never-exactly-zero test.
- **Status:** DONE (synthetic-validated).
  `brset_dp_pipeline/statistics/bootstrap.patient_level_bootstrap`
  resamples patients (all of a resampled patient's OOF rows — across
  CV repeats and DP-noise replicates — travel together), tested
  directly (`test_all_rows_for_a_patient_travel_together`).
  `bootstrap_gap_directly` computes the max−min gap *within* each
  replicate rather than subtracting separate CI endpoints, and its
  point estimate is tested to equal the full-data direct gap exactly.
  `brset_dp_pipeline/statistics/multiplicity.py`: `holm_correction`
  and `benjamini_hochberg_correction` validated to `1e-10` against
  `statsmodels.stats.multitest.multipletests` as an authoritative
  reference implementation; `safe_p_value` floors at `1e-300`, tested
  to never emit `0.0` even from `diffs=0` inputs.
  `brset_dp_pipeline/statistics/equivalence.tost_equivalence_test`
  implements TOST with a required (non-optional) prespecified margin
  argument, replacing the legacy Friedman-non-significance-as-
  invariance pattern; a dedicated test demonstrates that a
  non-significant plain-difference scenario is NOT automatically
  declared equivalent. 21 new tests
  (`tests/unit/test_bootstrap.py`, `test_multiplicity.py`,
  `test_equivalence.py`). Effect sizes: no drop-in `cohens_d` on raw
  correlated fold scores is provided in the corrected statistics
  module by design (Problem H.16) — see `docs/methodology/
  statistical_analysis_plan.md` Sec 7.

## I. RDP/zCDP accounting unvalidated

- **Affected files:** `src/dp/dp_engine_v2.py` (`pure_dp_to_rdp`,
  `rdp_to_dp`, `epsilon_to_zcdp`)
- **Scientific consequence:** an unsourced, unvalidated conversion is
  presented as a separately achieved privacy guarantee, of a
  nominal per-feature epsilon that is not itself the effective
  end-to-end guarantee.
- **Proposed correction:** for Track 1, use the accountant produced by
  the formal DP framework (Opacus) directly — no manual RDP/zCDP
  re-derivation. Verify any retained conversion equations against
  authoritative sources with reference-value unit tests, state the
  exact theorem/direction/assumptions, and clearly scope what is being
  accounted (one mechanism / one run / one released model / multiple
  released models). Remove the section entirely if it cannot be made
  rigorous and does not materially aid interpretation.
- **Tests required:** reference-value tests against a published
  source; overflow-safety test.
- **Status:** DONE for Track 1's scope. Track 1
  (`brset_dp_pipeline/privacy/dpsgd_runner.py`) uses Opacus's RDP
  accountant directly via `privacy_engine.get_epsilon(delta)` and
  contains no manual RDP/zCDP formula anywhere — the "verify equations
  against authoritative sources" requirement is satisfied by not
  re-deriving the math at all, only by correctly invoking a verified
  library (validated indirectly by the achieved-vs-target-epsilon
  integration tests). `docs/methodology/privacy_threat_model.md` Sec 5
  states this explicitly and contrasts it with the frozen-legacy
  `dp_engine_v2.py` functions, which remain unvalidated and are never
  called by Track 1. The legacy `pure_dp_to_rdp`/`rdp_to_dp`/
  `epsilon_to_zcdp` functions themselves are untouched (frozen legacy,
  per the LEGACY banner added to that file in Phase 2) — per the
  "remove if it cannot be made rigorous" option, they are not carried
  forward into any corrected output or manuscript claim, which
  resolves this item's scientific consequence without requiring a
  code deletion.

## J. Confidence intervals / uncertainty reporting

- **Affected files:** all result-generating code; new:
  `brset_dp_pipeline/statistics/uncertainty.py`
- **Scientific consequence:** figure bands and reported CIs do not
  currently distinguish data-sampling, model-training, and DP-noise
  uncertainty, and are not documented per-result (estimand, unit of
  analysis, resampling unit, N patients, N folds, N noise reps).
- **Proposed correction:** every major result reports estimand, unit
  of analysis, resampling unit, patient count, fold/replicate counts,
  and which uncertainty source(s) are reflected; figure bands match
  the documented method exactly.
- **Tests required:** CI code resamples patients, not aggregated fold
  means (direct unit test).
- **Status:** DONE for the mechanism; DEFERRED for the reporting
  template. The resampling-patients-not-fold-means requirement is
  satisfied and tested (Sec H above — no separate `uncertainty.py`
  module was needed; `bootstrap.py` covers it directly).
  `docs/methodology/statistical_analysis_plan.md` Sec 3 specifies the
  estimand/unit-of-analysis/resampling-unit/N-patients/N-folds/N-
  noise-reps reporting requirement and which OOF dataframe columns
  (`repeat_idx`, `noise_seed`/`replicate_idx`) carry each uncertainty
  source through to analysis. Applying this template to actual
  generated tables/figures is Phase 7 (Reporting), since no
  table/figure exists yet to apply it to.

## K. Clinical / scientific overclaiming in text

- **Affected files:** README.md, `build_manuscript.py`,
  `build_manuscript_bmc.py`, `generate_publication_outputs.py`
- **Scientific consequence:** language such as "retinal image
  classifier," "hospital-grade," "clinical deployment," and
  "recommended epsilon" without a decision criterion overstates what
  was actually studied (structured metadata only, no deployment study,
  no formal security certification, epsilon chosen post hoc).
- **Proposed correction:** repository-wide language pass per the
  banned/preferred phrase lists in the task brief; applies to README,
  manuscript v2, and any generated summary text.
- **Tests required:** none (documentation correction); optionally a
  grep-based CI check for specific banned phrases.
- **Status:** DONE. README.md fully rewritten: removed "hospital-grade,"
  "suitable for clinical deployment," the unverified "Best MSc Research
  in Machine Learning, 2025" award claim, the unverified military-
  hospital institutional affiliation claim, and the entire legacy
  "Experimental Results" section (hardcoded numbers plus "**directly
  contradicts** Bagdasaryan et al. (2019)" and "structurally invariant"
  language — both banned phrasings named explicitly in the task brief).
  Replaced with an accurate project-status table, the three-track
  distinction (Track 1 / Track 2 / legacy), the research question,
  dataset access requirements, privacy threat model summary,
  installation, synthetic smoke test, real-data prep, a worked
  composition example for running the corrected pipeline (no unified
  CLI exists yet — stated honestly, not invented), output structure,
  reproducibility, limitations, a "pending publication" citation
  placeholder, and licence information. `manuscript/v2/sections/
  01_research_question.md` explicitly lists banned framings as
  out-of-scope claims (no epsilon recommended, not an image classifier,
  no clinical deployment claim, no Bagdasaryan-contradiction claim).

## L. Data ethics / governance documentation

- **Affected files:** README.md; new:
  `docs/governance/data_access_and_ethics.md`
- **Scientific consequence:** current README does not state dataset
  version, access date, credentialing requirements, or original ethics
  approval as reported by BRSET's authors; risk of implying open
  public access when credentialed access is required.
- **Proposed correction:** verify BRSET's actual DUA/citation
  requirements from official/local documentation before writing final
  ethics language (not yet done); document dataset version, access
  date, credentialing, original ethics approval, and whether this
  analysis required institutional review (without making a legal
  determination); repository secret/data scan; pre-commit hook against
  accidental data/secret commits.
- **Tests required:** repository scan test (no data files, DBs, keys,
  credentials, or patient identifiers tracked by git).
- **Status:** DONE. `docs/governance/data_access_and_ethics.md` created,
  citing BRSET v1.0.2's actual PhysioNet listing (fetched and verified
  2026-08-11, not assumed): required citation, PhysioNet Credentialed
  Health Data License 1.5.0, credentialing/CITI-training/DUA
  requirements, and the original UNIFESP IRB approval (CAAE
  33842220.7.0000.5505) as reported by the dataset's own authors. Also
  found and fixed, while verifying: the README's BRSET URL
  (`physionet.org/content/brset/`) returned HTTP 404 — corrected to
  `physionet.org/content/brazilian-ophthalmological/`, confirmed live.
  Explicitly does not make a legal determination about this
  repository's institutional-review obligations (Sec 4 of the doc).
  Repository scan (`scripts/check_no_data_or_secrets.py`, 6 unit
  tests) checks tracked files for data-directory paths, DB/key
  extensions, and private-key-shaped content; run standalone in CI
  and wired into `.pre-commit-config.yaml` for staged commits.
  Confirmed clean against the actual repository (186 tracked files,
  zero violations) as of this phase.

## Repository engineering (paths, config, environment, CI)

- **Affected files:** `experiment_e_full.py` (hardcoded `BASE`),
  `requirements.txt`, all scripts using implicit machine paths
- **Scientific consequence:** not reproducible on another machine
  as-is.
- **Proposed correction:** `pathlib.Path`-based config resolved
  relative to repo root or via CLI/YAML, no hardcoded absolute paths;
  pinned dependency lock file including Opacus; separate dev
  dependencies; CI running synthetic smoke test + lint + type-check +
  secret/data scan + hardcoded-numeric-result scan on manuscript
  builders.
- **Tests required:** none besides CI itself; a grep-based check for
  absolute paths outside `$HOME`-relative config.
- **Status:** DONE. `requirements.txt` pinned to exact installed
  versions (was all `>=`, no lock file at all) and corrected to
  include `scipy`/`python-docx`, which the legacy manuscript builders
  import but which were entirely missing from the file.
  `requirements-privacy.txt` (Track 1: `torch==2.11.0`,
  `opacus==1.5.4`) and `requirements-dev.txt` (test/lint/type-check
  tooling) kept separate so the synthetic CI path doesn't require a
  torch install unless Track 1 is being exercised.
  `.github/workflows/ci.yml`: dependency install, `black --check`,
  `ruff check`, `mypy` (scoped to `brset_dp_pipeline/` via
  `pyproject.toml`'s `explicit_package_bases`/`follow_imports=silent`
  so frozen-legacy `src/` type errors don't block the corrected
  package's check), `pytest tests/ -v`, a standalone hard-coded-
  numeric-result scan of the manuscript builder, and a separate
  secret/data-scan job — none require credentialed BRSET data.
  `.pre-commit-config.yaml` wires `scripts/check_no_data_or_secrets.py`
  to staged commits. All of `brset_dp_pipeline/`, `tests/`,
  `manuscript/v2/build_manuscript_v2.py`, and `scripts/` pass `black
  --check`, `ruff check`, and `mypy` with zero findings as of this
  phase (3 real mypy findings were caught and fixed along the way —
  an `ndarray`/`list` type-narrowing issue in `bootstrap.py`, a
  heterogeneous dict-literal type inference issue in
  `perturbation_runner.py`, and a missing `types-PyYAML` stub —
  none were behavior bugs, all were real typing imprecision).
  `experiment_e_full.py`'s hardcoded absolute path remains untouched
  by design (frozen legacy, not patched in place, to avoid silently
  changing legacy-output provenance) — the corrected pipeline never
  hardcodes a machine path anywhere in `brset_dp_pipeline/`.

---

## Phase completion log

| Phase | Status | Notes |
|---|---|---|
| 1 — Audit and preservation | **DONE** | This document + audit doc created; `methodology-v2` branched from `fd0268b`; legacy outputs moved to `outputs/legacy_pre_methodology_v2/` with notice; package/test scaffold created; 4 regression tests added on synthetic data (see `tests/unit/test_phase1_known_issues.py`) reproducing issues A, B, C, D2. |
| 2 — Patient-level dataset & leakage controls | **DONE** | `patient_group_id` retained through `transformer.py` (salted, grouping-only, enforced by `assert_no_leakage`); one-row-per-patient table builder (`brset_dp_pipeline/data/patient_table.py`) with documented aggregation rules (`docs/methodology/patient_unit_definition.md`); `n_diagnoses` -> `n_non_dr_diagnoses` leakage fix; machine-readable feature provenance registry (`configs/feature_provenance.csv`); hard patient-overlap check (`brset_dp_pipeline/evaluation/patient_overlap.py`); legacy `dp_engine.py`/`dp_engine_v2.py`/`experiment_e.py`/`experiment_e_full.py` marked with LEGACY banners. 27 new tests, all passing; full suite 50/50. Smoke-validated (not a claimed result) against real local data (8,524 patients, leakage-free 14-feature matrix passes `assert_no_leakage`). Not yet wired into a fold generator (Phase 3). |
| 3 — Correct evaluation foundation | **DONE** | Persisted/versioned patient-level outer folds (`evaluation/folds.py`, `StratifiedGroupKFold`, independent per-repeat seeds); train-only preprocessing (`evaluation/preprocessing.py`); shared one-model-per-fold harness (`evaluation/oof_runner.py`) with expected-exception-only handling, per-fold logging, and hard abort on zero valid folds; run provenance + deterministic run ID + full run-artifact persistence (`evaluation/provenance.py`, `config/run_config.py`, `evaluation/run_io.py`). 25 new tests; full suite 75/75. Mechanically proves the Problem A shared-model precondition (not yet the fairness metrics themselves — Phase 6). |
| 4 — Formal DP track | **DONE** | Opacus DP-SGD (pinned `opacus==1.5.4`/`torch==2.11.0`) for linear + MLP architectures, fixed training-fold-independent bounds, per-fold delta rule, achieved-epsilon read from Opacus's own RDP accountant (no manual re-derivation), multiple independent noise seeds, non-private comparator. 17 new tests; full suite 92/92. `docs/methodology/privacy_threat_model.md` covers privacy unit, neighbouring-datasets definition, composition/model-release limitations, and explicitly forbids any "recommended epsilon" from this layer. Smoke-validated (not claimed) on real data (4,519-patient fold, achieved ε=1.993 for target 2.0). Surfaced an apparent missing-data gap that Phase 8 later traced to a bug in the smoke-check script itself, not the pipeline — see Phase 4 item D status above and Phase 8 below. |
| 5 — Perturbation robustness track | **DONE** | Relabeled "calibrated input-perturbation robustness" throughout via a `PRIVACY_TRACK_LABEL` constant; fixed RNG seed reuse (`derive_child_seed`, independent per fold/architecture/epsilon/mechanism/feature/replicate), bounds-derived sensitivity (reuses Track 1's `configs/feature_bounds.yaml`), and epsilon+delta composition (both split evenly across features, composed totals recorded and tested). Switched the Gaussian mechanism to diffprivlib's `GaussianAnalytic` after hitting a real `epsilon>1` restriction in the classic mechanism during test-writing. All four required architectures run. `docs/methodology/privacy_threat_model.md` Sec 11 documents the "no local-DP proof supplied" scope limit and forbids combining with Track 1. 17 new tests; full suite 109/109. |
| 6 — Fairness and statistics | **DONE** | Exhaustive/mutually-exclusive fairness taxonomy (7 schemes incl. all required 2-/3-way intersections, prespecified min-N stability rule); full clinical metric set with graceful single-class degradation; sensitivity/FNR disparity as primary endpoints; demographics attached to shared-model predictions only after prediction; genuine inner-validation threshold selection (test-fold independence directly proven by label corruption); patient-level/hierarchical bootstrap; direct gap bootstrap (not CI subtraction); Holm/BH correction validated against statsmodels; p-values floored, never 0.0; TOST equivalence testing replacing the Friedman-as-invariance pattern. `docs/methodology/fairness_evaluation.md` and `statistical_analysis_plan.md` document all of it. 61 new tests; full suite 170/170. |
| 7 — Reporting and repository presentation | **DONE** | `manuscript/v2/` generated (not hand-typed) with PENDING Results/Conclusion, consistency-tested against fabricated result artifacts; README fully rewritten (removed all banned phrases, unverified award/affiliation claims, and the legacy Results section); `docs/governance/data_access_and_ethics.md` with PhysioNet-verified BRSET facts; fixed a corrupted LICENSE file (literal ANSI escape bytes) and a dead PhysioNet URL found while verifying; pinned `requirements*.txt` and added missing `scipy`/`python-docx` deps; CI workflow (lint/type-check/test/secret-scan, no BRSET dependency); pre-commit data/secret guard; all corrected code passes black/ruff/mypy with zero findings. 12 new tests; full suite 182/182. |
| 8 — Real-data run | **DONE for the scope run (2026-08-12/13); Track 2 full grid deliberately deferred** | Authorised by explicit user instruction after Phases 1–7 completed. `scripts/build_real_patient_table.py`: 8,524 patients, raw fingerprint `a2a6cf948b1b0300`, 0 patients dropped by complete-case filtering (0 missing values across all 14 primary features — see the Phase 4 finding correction below), 45 patients (0.5%) with inconsistent eye-level demographics, logged not silently resolved. `scripts/run_track1_full.py`: Track 1's full prespecified grid (`configs/privacy_track1.yaml` — 2 architectures × 4 epsilons × 3 seeds × 25 folds), 0 failures, achieved epsilon within ~0.006 of every target (e.g. target 2.0 → mean achieved 1.9947). `scripts/run_track2_reduced.py`: Track 2 grid reduced from the prespecified one for a documented reason (full grid timed at ~6.5h, dominated by SVM at ~4.4s/combination) to 4 architectures × 2 mechanisms × 6 epsilons × 3 replicates × 5 folds, 0 failures. `scripts/run_fairness_analysis.py`: shared-model fairness analysis (logistic architecture, non-private baseline vs. one illustrative epsilon=2.0 configuration, all 7 taxonomy schemes, patient-level bootstrap with Holm-corrected p-values) — restricted to one noise seed and 300 bootstrap replicates after an initial 1000-replicate/3-seed attempt was killed by the environment with no output (documented, not silently retried at the same scope). All real-data invariants held: zero training failures across every fold/config in both tracks, patient-overlap and leakage guards never triggered. `manuscript/v2/manuscript_v2.md` rebuilt from these real result artifacts (no PENDING in Results/Conclusion for the analyses that ran). **Caught and fixed two real bugs during this run, not pre-specified ones:** (1) `run_track1_full.py`'s non-private-comparator summary silently produced 0 rows because `pandas.groupby` drops `NaN` keys by default and the script set `target_epsilon = np.nan` before grouping — fixed to keep the `"nonprivate"` string label through the groupby, recomputed from the already-saved raw predictions (no retraining needed). (2) The bootstrap gap p-value computation floored a unanimous (0/300) bootstrap proportion to `1e-300` via `safe_p_value`, which then collapsed back to a **displayed** `0.0` once rounded for the CSV — silently reintroducing the exact p=0.0 reporting bug `safe_p_value` exists to prevent. Fixed with the standard Davison & Hinkley continuity correction ((count+1)/(n+1)), relocated from the one-off script into `brset_dp_pipeline/statistics/bootstrap.bootstrap_p_value` as a reusable, tested utility (4 new tests). **Also corrected, in this phase, an earlier wrong finding:** the Phase 4 "~34% of real patients missing a primary feature value" smoke-check result was traced to a bug in that ad-hoc script (it computed `patient_age_scaled` from raw, unimputed `patient_age` instead of `transformer.py`'s existing imputed version) — the properly replicated pipeline shows 0 missing values for all 8,524 patients; corrected everywhere this was previously stated (this document, `docs/audit/final_validation_report.md`, `manuscript/v2/sections/10_limitations.md`, `README.md`). **Substantively important real finding:** at the default 0.5 threshold, Track 1's DP-SGD models show sensitivity ≈0 across nearly every tested epsilon for both architectures, while ROC-AUC remains ≈0.85-0.90 — the model retains discriminative ranking ability but is non-functional as a screening classifier without threshold recalibration under this ~7.5%-prevalence class imbalance; the non-private baseline shows the same collapse for large, low-prevalence subgroups (e.g. NonDiabetic). This is exactly the scenario Phase 6's `nested_threshold_runner.py` was built for, and is flagged as a required next step rather than glossed over. 4 new tests (`bootstrap_p_value`); full suite 203/203. |
| 8 (continued) — Threshold recalibration and fairness expansion | **DONE (2026-08-13)** | Closes three of the four items the initial pass left open (Track 2's full grid remains a deliberate, documented choice — see below). `brset_dp_pipeline/privacy/dpsgd_nested_threshold.py` (5 new tests): extends the same inner-train/inner-validation-split discipline `nested_threshold_runner.py` already used for sklearn models to the Opacus DP-SGD models — trains an inner-train-only model (never released) purely to select a Youden threshold from inner-validation scores, then trains the real (would-be-released) model on the full outer-training set and applies that threshold to its outer-test predictions; proven test-fold-independent by corrupting outer-test labels and confirming the threshold is unchanged, exactly as the sklearn version was. Documents an explicit privacy-accounting caveat (the threshold itself is a data-dependent statistic whose own release cost is not accounted for) as an extension of the existing model-selection limitation, not a new gap. `scripts/run_track1_threshold_recalibrated.py`: both architectures × all 4 epsilons × seed 1001 × the same 25 folds as the original Track 1 run (loaded from its saved fold file — same outer folds across configs), 0 failures, ~10.4 min. **Result: sensitivity recovers from ~0.0 to 0.81-0.85 across every epsilon, both architectures**, once the threshold is calibrated instead of left at the default 0.5 — confirming the earlier default-threshold collapse was a threshold artifact, not evidence the DP-SGD models had failed to learn anything. `scripts/run_fairness_analysis_expanded.py`: fairness across both architectures × the full epsilon grid (10 configs × 7 schemes = 70 rows), using the threshold-calibrated predictions for every DP configuration (the default-threshold predictions would have made every gap trivially ~0 for the wrong reason). **Substantively important finding:** DP's effect on the sensitivity gap is heterogeneous and non-monotonic across demographic axes — the sex gap *increases* under DP (~0.001 → ~0.07-0.09, stable across epsilon, both architectures) while the diabetes-status gap *decreases substantially* (~0.33-0.35 → ~0.02-0.07); age_band increases moderately; the three-way intersection gap stays large throughout. This is reported as axis-dependent, not as a universal claim in either direction. `docs/audit/manuscript_value_trace.md` added (the fourth outstanding item): a human-readable table-to-source-file map for every number in the manuscript's Results section, complementing the automated mechanism-level test. `manuscript/v2/build_manuscript_v2.py`'s `RESULTS_MANIFEST` expanded from 4 to 12 entries; manuscript rebuilt. Full suite: 208/208. **Still open by deliberate choice, not oversight:** Track 2's full prespecified grid (~6.5h, SVM-dominated) — the currently-committed reduced grid is treated as a documented, sufficient secondary-track result; running the full grid was offered to the user and not requested. |
| 8 (continued) — Track 2 full prespecified grid | **DONE (2026-08-13/14)** | Closes the one remaining scope limit from the two rows above, at explicit user request (to remove a reviewer objection to the reduced grid rather than defend it). `scripts/run_track2_full.py`: Track 2's full grid exactly as specified in `configs/privacy_track2.yaml` — 4 architectures × 2 mechanisms × 15 epsilons × 5 replicates × 25 folds = 15,000 combinations, **0 training failures**. Supersedes `scripts/run_track2_reduced.py`'s output as the primary Track 2 result; the reduced-grid output is retained in the repository and the manuscript's Results section as a secondary, smaller-scope cross-check (`RESULTS_MANIFEST` in `manuscript/v2/build_manuscript_v2.py` now has both `track2_summary`/`track2_composition_summary`, reduced, and `track2_full_summary`/`track2_full_composition_summary`, full — expanded from 12 to 14 entries). Run as 120 checkpointed chunks (one per architecture × mechanism × epsilon, each covering all 5 replicates × 25 folds) across several process launches spanning 2026-08-13/14, after this execution environment was repeatedly observed to kill long-running background processes at roughly the 30-40 minute mark (cause not fully diagnosed — no OOM, no reboot, no sleep event found in system logs for any kill). Per-chunk seeds are content-keyed via the existing `derive_child_seed` (`brset_dp_pipeline/privacy/perturbation.py`), so resuming across process launches is bit-for-bit equivalent to one uninterrupted run; checkpoints are written atomically (temp file + rename); the script only finalizes combined outputs once all 120 chunks are confirmed present, so a partial run can never masquerade as a complete one. **Finding: the full grid confirms the reduced grid's architecture-level pattern held across the finer 15-point epsilon resolution** — SVM alone retains meaningful sensitivity under perturbation (mean ≈0.79, range ≈0.69-0.90) while Logistic Regression, Random Forest (exactly 0.0 at every epsilon), and MLP collapse toward ~0 sensitivity despite high accuracy, the same default-threshold screening-classifier failure mode already documented for Track 1. `docs/audit/manuscript_value_trace.md` and `docs/audit/final_validation_report.md` updated accordingly (the latter's title and framing changed from "Interim — Track 2 Full Grid Deliberately Deferred" to unqualified, since this was the one remaining scope limit named there). Manuscript rebuilt; `tests/integration/test_manuscript_v2_consistency.py` (6/6) still passes unchanged. |
| 8 (continued) — Fairness gap p-value bug found and fixed | **DONE (2026-08-14/15)** | Found during manuscript review, at explicit user request to fix it: every row of `gap_summary.csv`/`gap_summary_expanded.csv` reported the identical p-value (0.006645 unadjusted / 0.046512 Holm-adjusted for a 7-scheme family) regardless of the actual sensitivity-gap magnitude — a tiny 0.09pp gap and a 43pp gap scored identically. Root cause: `scripts/run_fairness_analysis{,_expanded}.py` fed `bootstrap_gap_directly`'s CI bootstrap distribution into `bootstrap_p_value`, which tests whether a statistic's bootstrap distribution straddles zero — correct for a *signed* statistic, but the gap statistic is `max(sensitivity) − min(sensitivity)` across ≥2 groups, non-negative by construction; its bootstrap distribution essentially never crosses zero regardless of the true population gap, so the test was structurally guaranteed to report "significant" every time. `bootstrap_p_value` itself is correct (its own tests hold) — the bug was applying it to a statistic it was never valid for. Fix: `brset_dp_pipeline/statistics/bootstrap.permutation_gap_p_value` (new), a one-sided permutation test — shuffles group labels across *patients* (never rows, so one patient's repeated rows never split across two groups within a replicate, enforced by reusing the same patient-level structure `attach_group_labels`'s `validate="many_to_one"` already guarantees), recomputes the max-min gap under that label-shuffled null, and reports the continuity-corrected proportion of null gaps at least as large as the one observed. Verified on synthetic data that it now correctly separates a near-zero gap (p=0.17, not significant) from a large one (p=0.003, significant) where the old method gave both the identical p-value; 5 new tests in `tests/unit/test_bootstrap.py`, full suite 213/213. Both fairness scripts updated to call the new function and rename the affected columns (`bootstrap_p_value_*` → `permutation_p_value_*`, plus a new `n_perm` column) so the method change is visible in the CSV schema, not silently swapped under the old name. Re-ran both scripts against the real predictions: `outputs/fairness/gap_summary.csv` (14 rows) and `outputs/fairness/gap_summary_expanded.csv`/`subgroup_metrics_summary_expanded.csv` (70/350 rows) regenerated with corrected p-values that now track gap size sensibly (e.g. the non-private sex gap of 0.0009 now scores p=0.97; the non-private diabetes-status gap of 0.3465 now scores p=0.003). Gap point estimates and CIs are byte-identical to before (only the p-value computation was ever wrong) — `manuscript/v2/conclusion.md`'s numeric claims, which cite point estimates and CIs but never p-values, required no changes. `scripts/run_fairness_analysis_expanded.py` also gained the same per-(config, scheme) checkpointing pattern as `run_track2_full.py` (70 combinations; each combination's dominant cost is the pre-existing, unrelated `bootstrap_gap_directly` CI bootstrap, ~0.86s/replicate for the largest scheme — unaffected by this fix, not in scope to optimize here). Manuscript rebuilt; figures regenerated (unaffected, since Figures 5/6 plot point estimates/CIs, not p-values); full suite 213/213; black/ruff/mypy clean. |
| 9 — Independent-audit threshold-policy correction | **DONE (2026-08-16/17)** | Branch `manuscript-threshold-correction`, starting commit `4d78444`. An independent audit found the Phase 8 fairness comparison confounded by threshold policy: non-private Track 1 models were only ever evaluated at the default 0.5 threshold while DP models were also nested-threshold-calibrated. Part A: `brset_dp_pipeline/privacy/nonprivate_nested_threshold.py` (new) mirrors `dpsgd_nested_threshold.py`'s inner-train/inner-validation Youden calibration exactly, but for the non-private comparator (same PyTorch architecture/optimizer as DP, not sklearn, to avoid a different confound); run against real data, both architectures, all 3 seeds, 25 folds, 229.6s, 0 failures. DP threshold recalibration extended from 1 seed to all 3 (1200 additional DP-SGD fits, 80.1 min). Part B: `scripts/run_fairness_corrected.py` reruns the full fairness analysis under two structurally-disjoint, never-mixed threshold policies (fixed 0.5, Youden-calibrated), both DP and non-private, all 7 schemes, 140 checkpointed combinations, ~3h. **Finding: the earlier-reported DP-associated sex sensitivity gap did not survive the fix** (non-private 0.083-0.086 vs. DP 0.064-0.076, overlapping CIs) — it was an artifact of the threshold-policy confound, not a genuine DP effect; the age-band gap remained the one axis with a statistically robust DP-associated increase. Old confounded outputs moved to `outputs/superseded_threshold_mismatch/` (not deleted). Part C: `scripts/compute_track{1,2}_discrimination_calibration.py` compute ROC-AUC/PR-AUC/Brier/calibration from already-saved `y_proba` (no retraining) — confirms Track 2's "SVM alone retained meaningful sensitivity" conflated discrimination with a positive-prediction bias artifact (SVM ROC-AUC 0.495, near chance, despite 0.791 fixed-threshold sensitivity); corrected manuscript language distinguishes threshold-dependent from calibrated findings throughout. Part D: added a Scope Statement (Sec 0) to `privacy_threat_model.md` precisely bounding Track 1's DP guarantee to the training mechanism only, and corrected "no remaining scope limits" language in `README.md`/`00_title_and_status.md` to separate grid-completeness from privacy-guarantee-scope. Part E: verified all 7 image-quality/anatomical feature codings against PhysioNet's authoritative BRSET v1.0.2 project page; found and fixed one undocumented `focus==0` value (2 of 8,524 patients); a narrow with/without comparison found `n_non_dr_diagnoses`'s concurrent-diagnosis concern immaterial to performance (0.0004 ROC-AUC difference), so the primary analysis was not switched and no full-grid rerun was triggered. Part F: built `manuscript/draft_for_human_review/` as the actual submission-track document (6,037-word main text, 5 tables, 6 figures, `.docx`/`.xlsx` deliverables via a new reproducible pandoc toolchain, citation and claim-verification checklists); `manuscript/v2/manuscript_v2.md` retained only as a superseded-for-submission full-detail reference, its `RESULTS_MANIFEST` repointed at the corrected fairness outputs. Part G: 15/15 acceptance criteria from the task brief each proven by a specific test (see `docs/audit/final_manuscript_correction_log.md` for the full table); 248/248 tests passing; black/ruff/secret-scanner clean. No full Track 1 or Track 2 base grid was rerun -- only the threshold-recalibration and fairness layers, which is what the confound actually affected. Full 17-item final report in `docs/audit/final_manuscript_correction_log.md`. |
