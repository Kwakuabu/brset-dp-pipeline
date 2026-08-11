## Methods: Patient-Level Unit of Analysis

The primary analytical table is one row per patient
(`brset_dp_pipeline/data/patient_table.build_patient_level_table`),
keyed by `patient_group_id` — a salted HMAC-SHA256 hash of the raw
`patient_id`, retained through the modelling layer for grouping and
fold assignment only, never as a model feature (enforced by
`brset_dp_pipeline/data/feature_provenance.assert_no_leakage`).

Aggregation rules, each declared and justified (never decided
silently), full detail in `docs/methodology/patient_unit_definition.md`:

- **Target** (`DR_binary_patient`): positive if diabetic retinopathy
  (`DR_ICDR > 0`) is present in either eligible eye (any-positive
  aggregation).
- **Demographics / clinical history** (sex, diabetes status, age,
  comorbidity flags): verified single consistent value per patient
  (mode of eye-level values); disagreement across a patient's rows is
  counted and logged, not silently resolved.
- **Image-quality/anatomical fields** (vessels, macula, focus,
  illumination, image field, artifacts, optic disc): mean across the
  patient's eligible eyes. Open limitation: the semantic direction of
  BRSET's raw 1/2 codes for these fields is not independently verified
  against an authoritative data dictionary in this repository.
- **`n_non_dr_diagnoses`**: per-code any-eye-positive, summed across
  the 12 non-DR diagnosis codes (`diabetic_retinopathy` excluded from
  every step, not merely subtracted afterward). Documented limitation:
  these codes are established via the same clinical grading session as
  the DR target, so they are concurrent- rather than prior-diagnosis
  information.

A hard, tested invariant (`brset_dp_pipeline/evaluation/
patient_overlap.py`) aborts if any patient appears in both the
training and test portion of any fold.
