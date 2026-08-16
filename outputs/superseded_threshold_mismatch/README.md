# SUPERSEDED — THRESHOLD-POLICY-CONFOUNDED FAIRNESS OUTPUTS, DO NOT CITE

The four files in this directory (`gap_summary.csv`,
`gap_summary_expanded.csv`, `subgroup_metrics_summary.csv`,
`subgroup_metrics_summary_expanded.csv`, moved here from
`outputs/fairness/` on 2026-08-16) were produced by
`scripts/run_fairness_analysis.py` and
`scripts/run_fairness_analysis_expanded.py` **before** the
threshold-policy correction documented in
`docs/audit/final_manuscript_correction_log.md`.

**Why these must not be cited or presented as corrected findings:**

Every DP-vs-non-private comparison in these files compares:

- The non-private comparator's predictions at the **default 0.5
  threshold** (the only threshold ever computed for it at the time).
- The DP models' predictions at an **inner-validation-calibrated
  (Youden) threshold** (`scripts/run_track1_threshold_recalibrated.py`
  had already been run for DP only).

This is a threshold-policy confound, not a privacy comparison. Any
statement in earlier versions of the manuscript that DP "increased,"
"introduced," or "decreased" a particular demographic disparity,
based on these files, is not supported — the apparent gap could
equally reflect the threshold-policy mismatch rather than anything
about differential privacy.

**Where the corrected replacements live:** `outputs/fairness_corrected/`
— `fixed_threshold/` (both non-private and DP at the default 0.5
threshold, a genuine like-for-like comparison) and
`youden_calibrated/` (both non-private and DP under the identical
nested Youden threshold-calibration policy, using
`scripts/run_track1_nonprivate_threshold_recalibrated.py` and the
3-seed-extended `scripts/run_track1_threshold_recalibrated.py`). See
`docs/audit/final_manuscript_correction_log.md` for the full
before/after account and `docs/audit/manuscript_value_trace.md` for
the corrected table-to-source-file map.

These files are retained (not deleted) for provenance — to show
exactly what the confounded analysis looked like and why it was
superseded, consistent with this repository's practice of preserving
audit-trail evidence rather than silently erasing it (see
`outputs/legacy_pre_methodology_v2/README.md` for the same pattern
applied to the earlier, pre-`methodology-v2` defects).
