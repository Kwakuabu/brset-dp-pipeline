## Methods: Statistical Analysis Plan

**Resampling unit: the patient**, not the CV fold score
(`brset_dp_pipeline/statistics/bootstrap.py`). Every out-of-fold
prediction row belonging to a resampled patient — across CV repeats
and DP-noise seeds/replicates — travels together in each bootstrap
draw. Fairness-gap confidence intervals are computed by bootstrapping
the max−min gap statistic *directly within* each replicate
(`bootstrap_gap_directly`), never by subtracting the endpoints of two
separately-bootstrapped per-group intervals.

Every major result reports its estimand, unit of analysis (patient),
resampling unit (patient), patient count, fold/repeat count, and
DP-noise seed/replicate count, and distinguishes data-sampling,
model-training, and DP-noise uncertainty sources — full template in
`docs/methodology/statistical_analysis_plan.md` Sec 3.

**Multiple comparisons:** Holm and Benjamini–Hochberg correction
(`brset_dp_pipeline/statistics/multiplicity.py`, validated to
$10^{-10}$ against `statsmodels` as reference), adjusted and
unadjusted $p$ reported together, correction families defined before
testing. $p$-values are floored at $10^{-300}$ and never reported as
exactly $0.0$.

**No inference of invariance from non-significance.** Where a claim of
"no material difference" is needed, Two One-Sided Tests (TOST) against
a margin decided *before* testing
(`brset_dp_pipeline/statistics/equivalence.py`) replace the legacy
practice of labeling a non-significant Friedman test result
"invariant." Effect sizes for architecture/mechanism/epsilon
comparisons use patient-level paired differences, not Cohen's *d* on
correlated repeated-CV fold scores. Sweep-derived results are labeled
exploratory unless a specific comparison was prespecified before the
sweep was run.
