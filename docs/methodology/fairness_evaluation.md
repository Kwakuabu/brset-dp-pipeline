# Fairness Evaluation Methodology

Documents the corrected fairness design implemented in
`brset_dp_pipeline/fairness/` (Phase 6), replacing the legacy
per-subgroup-trained-model design
(`docs/audit/current_methodology_audit.md` Sec 3.1, 3.5, 3.6).

## 1. Shared-model precondition

Every fairness metric in this repository is computed from the
predictions of **one model per (outer fold, architecture, privacy
configuration, seed)**, fit on the full training population and
evaluated on the full test population, with demographic attributes
attached **after** prediction (`brset_dp_pipeline/fairness/attach.py`).
No code path in `brset_dp_pipeline/` trains a separate model per
demographic subgroup for a fairness claim.

This precondition is enforced mechanically, not just by policy:

- `brset_dp_pipeline/evaluation/oof_runner.py`,
  `brset_dp_pipeline/privacy/dpsgd_runner.py`, and
  `brset_dp_pipeline/privacy/perturbation_runner.py` all fit exactly
  one model per fold on the full training split and predict on the
  full test split — proven for the shared harness by
  `tests/integration/test_oof_runner.py::
  test_one_model_per_fold_covers_every_subgroup`.
- `attach_group_labels()` only ever merges a label column onto an
  already-produced predictions dataframe; it never calls `.fit()` or
  regenerates a prediction.

Any future per-subgroup-trained-model analysis must be explicitly
labelled a **sensitivity analysis**, not a fairness audit, per the
task instruction behind this remediation program, and must not reuse
the `brset_dp_pipeline.fairness` module namespace.

## 2. Group taxonomy (`brset_dp_pipeline/fairness/taxonomy.py`)

| Scheme | Dimensions | Groups | Protected-attribute scheme? |
|---|---|---|---|
| `sex` | sex | Male, Female | Yes |
| `age_band` | age | `<50`, `50-59`, `60+` | Yes |
| `diabetes_status` | diabetes | Diabetic, NonDiabetic | **No** — clinical stratifier |
| `sex_x_age` | sex × age | up to 6 | Yes |
| `sex_x_diabetes` | sex × diabetes | up to 4 | Yes |
| `age_x_diabetes` | age × diabetes | up to 6 | Yes |
| `sex_x_age_x_diabetes` | sex × age × diabetes | up to 12 | Yes |

Every scheme is an **exhaustive, mutually exclusive** partition by
construction — each is the Cartesian product of exhaustive
single-dimension partitions (`assert_exhaustive_and_mutually_exclusive`
is a hard check, not a description, and is tested for all seven
schemes). This directly fixes the legacy defect (audit Sec 3.5): the
old six-group scheme mixed sex×diabetes with a separate, non-exhaustive
age split (`Age_under_50` / `Age_over_60`) that **silently excluded
ages 50–59**. The `age_band` scheme here uses the same 50/60 thresholds
the legacy code evidently intended, but the gap between them becomes
its own band (`50-59`) instead of being dropped — the minimal change
that makes the partition exhaustive.

`diabetes_status` is treated primarily as a **clinical stratification
variable**, not automatically as a protected attribute (Problem E.3):
its `GroupScheme.is_protected_attribute_scheme` flag is `False`, and
performance differences across diabetes status should be interpreted
as differing task difficulty by clinical subgroup (diabetic patients
have a materially different DR base rate) rather than presumed
discriminatory unfairness.

### Minimum evaluable subgroup rule (prespecified)

`MIN_SUBGROUP_N = 30`, `MIN_CLASS_N = 5` (both outcome classes) —
decided before any subgroup's performance is examined, applied
uniformly via `subgroup_stability()`. A subgroup failing this rule is
**flagged `stable=False` and still reported**, never dropped after
the fact (Problem E.4). `max_min_gap()` restricts the identification of
the best/worst group to `stable=True` rows so a single small, noisy
subgroup cannot drive a headline gap claim, but the full table
(including unstable rows) is always available for inspection.

### Structurally incomparable group systems

The legacy `experiment_e_full.py` compared a max−min gap from a
non-exhaustive 6-group scheme against a max−min gap from an exhaustive
8-group scheme and called the difference "underestimation" (audit Sec
3.5). This repository's taxonomy schemes are each internally exhaustive
and mutually exclusive, so gaps *within* one scheme are valid, but
**gaps must never be compared across different schemes** (e.g.
`sex` vs. `sex_x_age`) as if they measured the same quantity —
finer-grained schemes partition the same population into more, smaller
groups and will mechanically tend to show larger extremes; a larger
fine-grained gap is not evidence of "hidden bias the coarse scheme
missed" without a formally defined, justified comparison. Where a
research question specifically concerns whether intersectional
analysis reveals materially different disparities than single-axis
analysis, state it as a testable, qualified research question (Problem
E.8) — e.g. "does the sex×age gap exceed the sex-only gap by more than
[prespecified margin] more often than would be expected under
[a stated null model]?" — not asserted as a general principle.

## 3. Clinical metric set (`brset_dp_pipeline/fairness/metrics.py`)

`compute_clinical_metrics()` returns, for one group's predictions:
sensitivity/TPR, specificity/TNR, FPR, FNR, PPV, NPV, balanced
accuracy, macro-F1, ROC-AUC (both classes required), PR-AUC (both
classes required), Brier score, calibration intercept/slope
(logistic-regression-on-logit approach), expected calibration error
(`DEFAULT_ECE_BINS = 10`, declared and fixed), prediction-positive
rate, and outcome prevalence. Metrics that are not estimable for a
group (e.g. ROC-AUC for a single-class subgroup) return `NaN` rather
than raising — `tests/unit/test_metrics.py::
test_single_class_subgroup_degrades_gracefully_not_a_crash`.

### Primary endpoints (prespecified, Problem F.1-2)

**Sensitivity disparity and false-negative-rate disparity
(`equal_opportunity_difference`) are the PRIMARY fairness endpoints**
for this screening task, per the explicit instruction that a screening
task should prioritize these unless another choice is justified. A
missed diagnosis (false negative) is the clinically costlier error
class for a DR screening tool; a subgroup with a materially higher
false-negative rate than another is the harm this evaluation is most
concerned with detecting.

### Secondary / descriptive metrics

`demographic_parity_difference()` (difference in
prediction-positive rate) is explicitly labelled **descriptive**
(Problem F.10): differing prevalence across subgroups (e.g. diabetic
vs. non-diabetic patients have materially different true DR rates)
will produce a demographic-parity difference even from a
perfectly-calibrated, non-discriminatory model. It is reported for
completeness, never treated as equivalent to a fairness violation.
`equalized_odds_difference()` (max of TPR gap and FPR gap) is reported
alongside as a secondary summary.

**No performance difference is automatically equated with
discriminatory unfairness** (Problem F.3) — differing disease
prevalence across clinical strata (age, diabetes status) is expected
to produce differing raw performance even for a well-behaved shared
model, and must be discussed as such rather than reported as a bare
number.

## 4. Threshold analysis (Problem F.5-6)

Three prespecified analyses:

1. **Default threshold** (0.5) — `brset_dp_pipeline.fairness.
   thresholds.DEFAULT_THRESHOLD`.
2. **A clinically motivated sensitivity target**, if defensible —
   `select_threshold_for_target_sensitivity()`.
3. **A threshold selected on training/validation data only** —
   `select_threshold_youden()`, invoked exclusively through
   `brset_dp_pipeline/fairness/nested_threshold_runner.py`, which
   performs a genuine inner train/validation split *within* each outer
   training fold (never touching the outer test fold) before selecting
   a threshold, then refits on the full outer-training set and applies
   that threshold to the (never-seen-during-selection) outer test set.

**The outer test fold is never used for threshold selection.** This is
not only a documented policy but a tested invariant:
`tests/integration/test_nested_threshold_runner.py::
test_removing_test_fold_labels_cannot_change_selected_threshold`
corrupts the outer test fold's labels and confirms the selected
threshold is unchanged.

## 5. Patient-level out-of-fold predictions

Every fairness metric in this repository is computed from
patient-level out-of-fold predictions saved by the relevant runner
(`oof_runner`, `dpsgd_runner`, `perturbation_runner`,
`nested_threshold_runner`), never recomputed from an aggregated
summary statistic — this is what makes patient-level/hierarchical
bootstrap (`docs/methodology/statistical_analysis_plan.md`) possible.
