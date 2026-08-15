# Statistical Analysis Plan

Documents the corrected statistical methodology implemented in
`brset_dp_pipeline/statistics/` (Phase 6), replacing the legacy
practice of bootstrapping correlated repeated-CV scores and computing
fairness-gap CIs by subtracting separate CI endpoints
(`docs/audit/current_methodology_audit.md` Sec 3.8).

## 1. Resampling unit: the patient

**The patient is the unit of resampling for every confidence interval
in this repository**, not the CV fold score and not the aggregated
fold mean. `brset_dp_pipeline/statistics/bootstrap.
patient_level_bootstrap()` draws patients with replacement; every
out-of-fold prediction row belonging to a resampled patient (across CV
repeats, DP-noise seeds/replicates) travels together in that resample.
This is what makes it *hierarchical* rather than a naive row-level
bootstrap: patients are the outer resampling unit, and the
repeat/replicate structure nested within a patient's rows is preserved
intact, not treated as additional independent observations. Verified
directly: `tests/unit/test_bootstrap.py::
test_all_rows_for_a_patient_travel_together`.

This corrects the legacy `src/dp/dp_engine_v2.bootstrap_ci`, which
resampled the 25 (`N_REPEATS=5 × N_SPLITS=5`) correlated CV fold
scores as if they were 25 independent observations.

## 2. Direct gap bootstrap, never CI-endpoint subtraction

`brset_dp_pipeline/statistics/bootstrap.bootstrap_gap_directly()`
computes the max−min group-metric gap **within every bootstrap
replicate** and reports the percentile CI of that distribution. This
corrects the exact bug in legacy `experiment_e_full.compute_gap`:
`gap_lo = best.ci_lower - worst.ci_upper` — subtracting the endpoints
of two independently-computed per-group CIs does not produce a valid
CI for their difference (it ignores the covariance between the two
group estimates and is generally too wide). Tested directly:
`tests/unit/test_bootstrap.py::
test_bootstrap_gap_directly_not_via_endpoint_subtraction`.

## 3. Estimand / uncertainty-source reporting (Problem J)

Every major result reported from this pipeline states:

- **Estimand** — e.g. "sensitivity for the Male subgroup at
  target_epsilon=2.0, Track 1, MLP architecture."
- **Unit of analysis** — the patient (one row per patient, Phase 2).
- **Resampling unit** — the patient (Sec 1 above).
- **N patients**, **N folds/repeats**, and **N DP-noise
  seeds/replicates** contributing to the estimate.
- Which uncertainty source(s) the reported interval reflects:
  - **Data-sampling uncertainty** — captured by the patient-level
    bootstrap over the fixed out-of-fold predictions.
  - **Model-training uncertainty** — captured by variation across CV
    repeats (`repeat_idx` in every OOF dataframe).
  - **DP-noise uncertainty** — captured by variation across
    `noise_seed` (Track 1) / `replicate_idx` (Track 2), which are
    retained as columns in the OOF predictions specifically so this
    source of variance is not silently averaged away before analysis.

Figure/table generation (Phase 7) must use bands that correspond
exactly to the resampling method described here — a CI computed one
way must never be plotted as if it came from another.

## 3a. Fairness gap significance: permutation test, not a bootstrap
zero-crossing test

`brset_dp_pipeline/statistics/bootstrap.permutation_gap_p_value()` is
the significance test for the max−min fairness-gap statistic (Sec 2
above computes its point estimate and CI). This is **not** the same
as asking whether the gap's bootstrap distribution straddles zero
(`bootstrap_p_value()`, Sec 5 below) — a max−min gap across ≥2 groups
is non-negative by construction, so its bootstrap (sampling)
distribution essentially never crosses zero regardless of whether the
true population-level gap is large or approximately zero; testing
"does this distribution straddle zero" is therefore structurally
guaranteed to report significance either way, and produces the same
degenerate p-value for every gap magnitude (found during manuscript
review: every row of an early `gap_summary*.csv` reported the
identical p-value; see `docs/audit/remediation_plan.md` Phase 8 for
the full account). `permutation_gap_p_value()` instead builds the
correct null — "would randomly reassigning these same group labels
across these same patients produce a gap this large by chance?" — by
permuting group labels at the **patient** level (never row-level,
since one patient's repeated OOF rows always carry one label) and
recomputing the max−min gap on each permutation. `bootstrap_p_value()`
remains correct and in use for any genuinely signed statistic (one
that can legitimately land on either side of zero); the bug was
applying it to a statistic it was never valid for, not a defect in
that function itself.

## 4. Multiple-comparison correction (Problem H.9-10)

`brset_dp_pipeline/statistics/multiplicity.py` implements Holm
(`holm_correction`) and Benjamini–Hochberg
(`benjamini_hochberg_correction`) correction, each validated against
`statsmodels.stats.multitest.multipletests` as a reference
implementation (`tests/unit/test_multiplicity.py`, exact agreement to
1e-10). Both **adjusted and unadjusted p-values** must be reported
side by side for every family of comparisons (e.g. all
architecture-pair comparisons at one epsilon; all mechanism
comparisons across the epsilon grid) — correction family boundaries
must be decided before running the tests, not chosen post-hoc to
produce a more favourable adjusted result.

## 5. P-values are never reported as exactly 0.0 (Problem H.12)

`brset_dp_pipeline.statistics.multiplicity.safe_p_value()` floors any
p-value at `P_VALUE_FLOOR = 1e-300` (still numerically informative —
far smaller than any realistic sample size could distinguish from
zero — while avoiding the literal, uninterpretable claim "p=0.0"
present in the legacy `save_stat_test`'s unfloored
`round(p_value, 6)`). Applied inside both correction functions and
`tost_equivalence_test()`.

## 6. Equivalence testing, not "failure to reject = invariance" (Problem H.13-14)

The legacy `experiment_e_full.py` labeled a non-significant Friedman
test result `"INVARIANT"` directly in stored output and generated
summary text (audit Sec 3.8). **This repository draws no such
inference anywhere.** Where a claim of "no material difference" or
"stability across configurations" is actually needed, use
`brset_dp_pipeline.statistics.equivalence.tost_equivalence_test()`
— Two One-Sided Tests (TOST) against a **prespecified equivalence
margin** decided before the test is run, on a scientifically meaningful
basis (e.g. "a difference smaller than X percentage points would not
change a clinical recommendation"), never chosen post-hoc to make a
result come out equivalent. A non-significant standard difference test
is not, by itself, evidence of equivalence — `tests/unit/
test_equivalence.py::
test_non_significant_difference_test_is_not_conflated_with_equivalence`
demonstrates the distinction directly: high-variance, small-n data can
fail to show a significant difference while also failing TOST
equivalence at a tight margin.

## 7. Cohen's d on correlated fold scores (Problem H.16)

The legacy `cohens_d()` was computed directly from repeated-CV fold
score lists, which are correlated by construction (shared training
data across folds within a repeat) — this inflates apparent effect
sizes. This repository's statistics module does not provide a
drop-in `cohens_d` on raw fold scores; any effect-size reporting for
architecture/mechanism/epsilon comparisons must be computed from
**patient-level paired differences** (same patients, same folds, same
seeds — Problem H.6) via the bootstrap machinery in Sec 1-2, not from
correlated per-fold means.

## 8. Exploratory vs. confirmatory (Problem H.17)

Any statistical result produced by sweeping many configurations (e.g.
the full `target_epsilons` grid in `configs/privacy_track2.yaml`) is
**exploratory** unless a specific comparison was prespecified before
the sweep was run. Phase 7's manuscript reporting must label each
reported comparison accordingly and must not present a
best-looking-in-hindsight configuration as if it had been the single
prespecified confirmatory comparison.

## 9. Open items carried into Phase 7/8

- The multiplicity-correction *families* (which comparisons are
  grouped together for Holm/BH) must be defined per-analysis when
  Phase 7 assembles the actual manuscript tables — this document
  specifies the mechanism, not yet the specific family boundaries for
  the real-data run.
- Equivalence margins (Sec 6) must be chosen with clinical input before
  Phase 8's real-data analysis; no margin is prespecified here because
  none has been clinically justified yet.
