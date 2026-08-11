## Research Question

Rewritten from the legacy manuscript's framing, per the requirement to
state the research question before any conclusion is written (a
conclusion cannot be adjusted after the fact to fit a
pre-existing question once real results exist).

**Primary question:** For a diabetic-retinopathy screening classifier
trained on structured, non-image ophthalmological metadata from BRSET,
how does formally-defined patient-level differential privacy (via
DP-SGD, Track 1) affect (a) discrimination and calibration performance
overall, and (b) the distribution of that performance across
prespecified, exhaustive demographic subgroups (sex, age band,
diabetes status, and their intersections), when performance is
measured from a single shared model's predictions rather than from
separately-trained per-subgroup models?

**Secondary question:** How does utility degrade under calibrated
input-perturbation robustness (Track 2, a distinct and weaker-guarantee
mechanism than Track 1 — see `docs/methodology/privacy_threat_model.md`
Sec 11) across the same architectures, and how does this compare to
Track 1's utility profile at comparable nominal privacy budgets — with
the explicit caveat that Track 1 and Track 2 privacy guarantees are not
commensurable and this comparison is a utility comparison only, never a
privacy comparison.

**Explicitly out of scope / not claimed:**

- This is **not** a study of retinal image classification. No fundus
  image pixel data is used as a model input anywhere in this pipeline
  — only structured metadata (demographics, comorbidities, and
  image-quality/anatomical grading fields recorded alongside each
  image). See `configs/feature_provenance.csv`.
- This is **not** a clinical deployment study. No claim is made about
  performance in a live clinical workflow.
- No epsilon value is recommended as an operating point by this
  research question or by any code in `brset_dp_pipeline/privacy/` —
  see `docs/methodology/privacy_threat_model.md` Sec 7. Any eventual
  operating-point discussion must state its selection criterion
  explicitly and note that the appropriate epsilon is context-dependent.
- Whether intersectional subgroup analysis reveals materially larger
  disparities than single-axis analysis is treated as an open,
  testable question for this dataset (see
  `docs/methodology/fairness_evaluation.md` Sec 2), not asserted as a
  general principle.
