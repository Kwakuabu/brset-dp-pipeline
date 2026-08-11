## Methods: Shared-Model Fairness Evaluation

Every fairness metric is computed from the predictions of **one model
per (outer fold, architecture, privacy configuration, seed)**, fit on
the full training population and evaluated on the full test
population; demographic attributes are attached to those predictions
*after* prediction (`brset_dp_pipeline/fairness/attach.py`), never
used to train a separate per-subgroup model. This precondition is
tested directly, not merely documented:
`tests/integration/test_oof_runner.py::
test_one_model_per_fold_covers_every_subgroup`.

**Taxonomy** (`brset_dp_pipeline/fairness/taxonomy.py`): seven
exhaustive, mutually exclusive schemes — sex, age band (`<50 / 50-59 /
60+`, explicitly not omitting 50–59), diabetes status (a clinical
stratifier, not automatically a protected attribute), and their 2-way
and 3-way intersections. Prespecified minimum-evaluable-subgroup rule
(≥30 patients, ≥5 per outcome class) flags — never drops — unstable
estimates.

**Metrics** (`brset_dp_pipeline/fairness/metrics.py`,
`disparity.py`): the full clinical set — sensitivity, specificity,
FPR, FNR, PPV, NPV, balanced accuracy, macro-F1, ROC-AUC, PR-AUC,
Brier score, calibration intercept/slope, expected calibration error.
**Sensitivity disparity and false-negative-rate disparity
(equal-opportunity difference) are the prespecified primary
endpoints** for this screening task. Demographic-parity difference is
reported but explicitly labeled descriptive — prevalence differences
alone produce it. Gaps are never compared across structurally
different group schemes.

**Threshold analysis** (`brset_dp_pipeline/fairness/thresholds.py`,
`nested_threshold_runner.py`): default (0.5), a clinically motivated
sensitivity target, and a threshold selected via a genuine inner
train/validation split within each outer training fold — the outer
test fold is never used for selection, verified by corrupting test-
fold labels and confirming the selected threshold is unchanged.
