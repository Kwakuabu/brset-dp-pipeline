# Final Manuscript Correction Log

Tracks the threshold-policy correction and manuscript-condensation
effort requested against an independent audit of `methodology-v2`.
Branch: `manuscript-threshold-correction`.

## Starting point

- **Base branch:** `methodology-v2`
- **Starting commit:** `4d78444670016bfcfe2bc74c039608ee655e35ca`
  ("feat(phase8): Track 2 full grid, publication figures, conclusion,
  fairness p-value fix")
- **Working tree at start:** clean, up to date with
  `origin/methodology-v2`. No checkpoint commit was required.
- **Sub-branch created:** `manuscript-threshold-correction`, branched
  from the starting commit above.

## Audit findings (Part 1 — before any training job)

### Threshold-policy mismatch: confirmed

`scripts/run_track1_threshold_recalibrated.py` only ever calibrated
thresholds for the **DP** models
(`brset_dp_pipeline/privacy/dpsgd_nested_threshold.
run_outer_cv_dp_with_nested_threshold`). The non-private comparator's
predictions in `data/derived/track1_raw/oof_predictions.csv` were
produced by `dpsgd_runner.run_outer_cv_nonprivate`, which only ever
applies the default 0.5 threshold. There is no artifact anywhere in
the repository containing nested-threshold-calibrated non-private
predictions. Every DP-vs-non-private fairness comparison currently in
`outputs/fairness/gap_summary_expanded.csv` and the manuscript is
therefore confounded by threshold policy exactly as the audit states.

`brset_dp_pipeline/fairness/nested_threshold_runner.
run_outer_cv_with_nested_threshold` already implements genuine nested
(inner-train/inner-val split, Youden threshold selected on inner-val
only, refit on full outer-train, threshold applied to outer-test)
threshold calibration — but it is written for sklearn-style
`model_factory` objects and has never been invoked against real
BRSET data. It cannot be reused as-is for the non-private *Track 1*
comparator, because that comparator
(`dpsgd_runner.train_one_fold_nonprivate`) uses the same PyTorch
architecture/optimiser (`models_torch.build_logistic_model`/
`build_mlp_model`, SGD lr=0.1, matching the DP models exactly "for a
fair with-vs-without-DP comparison per architecture" per its own
docstring) — not sklearn's `LogisticRegression`/`MLPClassifier`. Using
the sklearn runner would silently swap in a different architecture,
reintroducing a *different* comparability problem. A new module
mirroring `dpsgd_nested_threshold.py`'s structure but calling
`train_one_fold_nonprivate` for both the inner and final fits is
required. `select_threshold_for_target_sensitivity` (the
sensitivity-target policy Part A asks for) already exists in
`brset_dp_pipeline/fairness/thresholds.py` and already selects the
highest-specificity threshold among those meeting the target on
validation data only — it does not yet implement the
"target-not-achieved" fallback/flag Part A requires; that needs a
small addition, not new infrastructure.

**Required non-private nested-threshold run is NOT the full Track 1
grid.** Pilot-timed directly against real data (1 fold, logistic and
MLP, inner + final fit each, no DP/Opacus overhead since this is the
non-private comparator): logistic 1.39s/fold, MLP 0.89s/fold → 2
architectures × 25 folds ≈ **57 seconds total** for one threshold
policy. This is new, necessary work (the artifact is genuinely
missing) and is narrow by any reading of instruction #11/#12.

### DP threshold-recalibration noise-seed coverage: confirmed gap

`data/derived/track1_threshold_recalibrated_raw/oof_predictions.csv`
contains only `noise_seed == 1001` (confirmed by direct inspection),
versus the primary Track 1 grid's three seeds (1001/1002/1003). The
original run was documented (script docstring) as ~10.4 minutes for
one seed × both architectures × 4 epsilons × 25 folds. Extending to
seeds 1002 and 1003 is the same job run twice more: **~21 minutes
additional**, well within a narrow/targeted rerun. Preferred option
per instructions.

### Track 2: patient-level probabilities ARE available — no retraining needed for discrimination/calibration metrics

`data/derived/track2_full_raw/oof_predictions.csv` (the full
15,000-combination grid already run) contains a `y_proba` column for
every architecture, including Random Forest and SVM (`probability=
True` was already set on the SVM factory). ROC-AUC, PR-AUC, Brier
score, calibration intercept/slope, expected calibration error,
macro-F1, and balanced accuracy can all be computed directly from
this existing file for every architecture/mechanism/epsilon/replicate
— **no rerun required** for that part of Part C.

Nested threshold calibration for Track 2 is a different matter: it
requires refitting on inner-train/inner-val splits of the
*noise-perturbed* features, which were never saved standalone (only
the resulting fitted-model predictions were). This does require new
training, but only for a documented representative subset, not the
full grid, per instruction's explicit fallback design: tight/mid/loose
epsilon (0.1, 1.0, 10.0) × both mechanisms × all 4 architectures × 25
folds = 24 configs. Based on the already-measured full-grid timing
(SVM ~9-13 min per 125-combination chunk, i.e. worst case ~5-6s per
single fit; other three architectures 1-2.5s/combination), a rough
estimate for 24 configs × 25 folds × 2 fits (inner+final) is
**30-60 minutes**, SVM-dominated. This has not been pilot-timed yet
(unlike the non-private Track 1 case above) — will pilot-time one
config before committing to the full estimate if approved.

### Part E (BRSET feature semantics): no local data dictionary exists

No BRSET data dictionary, codebook, or PDF is present anywhere in
this repository (`find` for data_dictionary/codebook/PDF returned
nothing). `configs/feature_provenance.csv` already flags every
image-quality field (vessels, macula, focus, illumination,
image_field, artifacts, optic_disc) as "provisional... pending BRSET
codebook verification, not silently assumed" — i.e. the prior
remediation already recorded this as unverified rather than guessing.
Verifying authoritatively requires an external source (PhysioNet's
public BRSET project page, which is reachable without credentialed
data access per `docs/governance/data_access_and_ethics.md`, or the
published BRSET paper) — will attempt via WebFetch; if that does not
yield an authoritative primary-source answer, these features will be
moved out of the primary model into a labelled sensitivity analysis
exactly as instructed, not guessed at.

### Fixed-threshold (Analysis 1) requires zero new training

Both non-private and DP predictions at the default 0.5 threshold
already exist in `data/derived/track1_raw/oof_predictions.csv` in
full (3 seeds, 4 epsilons, both architectures, non-private
comparator). Analysis 1 is a pure aggregation/relabelling task against
already-saved data.

## Conclusion: no full-grid rerun needed anywhere

Every correction in Parts A-C is achievable from existing saved
predictions plus two narrow, quantified new training jobs (non-private
nested threshold: ~1 minute; DP nested-threshold seed extension: ~21
minutes) and one narrow job requiring a pilot before final commitment
(Track 2 representative-subset threshold calibration: ~30-60 minutes,
estimate pending a pilot run). None of this touches Track 1's or
Track 2's full prespecified grids.
