## Methods: Feature Provenance and Leakage Prevention

Every column ever considered as a DR-prediction feature is registered
in a machine-readable provenance table
(`configs/feature_provenance.csv`, loaded by
`brset_dp_pipeline/data/feature_provenance.py`) with its source
column, transformation, time-of-availability, clinical-availability-
at-prediction-time flag, leakage assessment, inclusion status, and
reason. `DR_SDRG`, `DR_ICDR`, `diabetic_retinopathy`, and the legacy
`n_diagnoses` (which summed `diabetic_retinopathy` alongside 12 other
diagnosis codes while the prediction target is derived from `DR_ICDR`)
are all registered `EXCLUDED`; `n_non_dr_diagnoses` is the declared,
leakage-free replacement.

`assert_no_leakage()` is called on every feature matrix immediately
before model fitting in every runner
(`brset_dp_pipeline/evaluation/oof_runner.py`,
`brset_dp_pipeline/privacy/dpsgd_runner.py`,
`brset_dp_pipeline/privacy/perturbation_runner.py`,
`brset_dp_pipeline/fairness/nested_threshold_runner.py`) and raises
`LeakageError` if any forbidden column is present — this is a build-
time guarantee, not a documentation claim.

Three feature sets are exposed for sensitivity analysis
(`brset_dp_pipeline/data/feature_provenance.get_feature_set`):
`demographic_clinical_history`, `image_quality_anatomical`, and
`combined_leakage_free` (the union, used as the primary set). This
pipeline classifies **structured ophthalmological metadata** — it is
not, and must never be described as, a retinal image classifier; no
fundus image pixel data enters any feature matrix.
