# Patient Unit Definition

This document specifies the unit of analysis, the patient grouping
identifier, and the aggregation rules used to build the primary
one-row-per-patient analytical table. It exists so that no aggregation
decision in `brset_dp_pipeline/data/patient_table.py` is made silently
— per audit item B (`docs/audit/remediation_plan.md`), every rule here
is declared, justified, and covered by a test in
`tests/unit/test_patient_table_aggregation.py`.

## 1. Why a patient-level table

Raw BRSET is one row per eye image: `data/labels_brset.csv` has
`patient_id` distinct from `image_id`. Measured directly from the
locally available raw file (2026-08-11, not yet independently validated
against BRSET's official release metadata — see
`docs/governance/data_access_and_ethics.md`):

- 16,266 image rows
- 8,524 unique patients
- mean 1.91 images/patient, median 2, max 4

I.e. the majority of patients contribute **two** rows (left + right
eye). Any evaluation that splits at the image level rather than the
patient level risks the same patient appearing in both a training and
a test fold — this is the leakage documented in
`docs/audit/current_methodology_audit.md` Sec 3.2, and it is not a
hypothetical edge case for this dataset.

The formal-DP track (Phase 4) additionally requires one row per patient
so that record-level differential privacy corresponds to patient-level
differential privacy — the task's stated privacy unit.

## 2. Patient grouping identifier: `patient_group_id`

- Computed by `brset_dp_pipeline/data/patient_group_id.py`:
  `HMAC-SHA256(secret_salt, patient_id)`, truncated to 16 hex
  characters.
- **Non-reversibility depends on the salt staying secret.** BRSET's
  `patient_id` is a small integer (~1–8,500 in the current dataset); an
  *unsalted* hash of a value from a space that small is reversible by
  brute force regardless of hash function, which is a real weakness in
  the legacy `EncryptionManager.hash_identifier` (`src/security/
  security.py`, plain unsalted `sha256[:16]`) that this module
  deliberately does not reuse. A salt must be supplied via the
  `BRSET_PATIENT_GROUP_ID_SALT` environment variable in any real-data
  run; the in-code fallback salt is for tests/synthetic fixtures only
  and is explicitly named as such.
- **Retained through the modelling layer** (`src/transform/
  transformer.py` Step 7, as of this phase) but **used only for
  grouping, deduplication, fold assignment, and privacy-unit
  definition.** `brset_dp_pipeline/data/feature_provenance.py`
  registers it as `GROUPING_ONLY` in `configs/feature_provenance.csv`,
  and `assert_no_leakage()` raises `LeakageError` if it (or any other
  forbidden column) is found in a feature matrix.

## 3. Aggregation rules

Every rule below is registered per-feature in
`configs/feature_provenance.csv` (columns `transformation`,
`feature_set`, `reason`) and implemented in
`brset_dp_pipeline/data/patient_table.py`.

### 3.1 Target: `DR_binary_patient`

**Rule: positive if diabetic retinopathy (`DR_ICDR > 0`) is present in
either eligible eye — any-positive aggregation across the patient's
eye-level rows.**

Justification: a screening pipeline whose purpose is to flag a patient
for referral is clinically concerned with "does this patient have DR in
at least one eye," not with a per-eye score. Any-positive is the
standard choice for a patient-level screening target derived from
paired-organ data.

### 3.2 Demographics and clinical-history features

`patient_sex_binary`, `diabetes_int`, `patient_age_scaled`,
`has_hypertension`, `has_hypothyroidism`, `has_hypercholesterolemia`,
`insuline_binary`, `camera_binary`.

**Rule: verify a single consistent value per patient (mode of the
non-null eye-level values); count and log patients where the eye-level
rows disagree, rather than silently picking one.**

Justification: these are patient-level facts (sex, diabetes status,
comorbidity history, equipment used in the visit) that should be
identical across a patient's rows because they are recorded once per
patient/visit, not once per eye. Disagreement across a patient's rows
indicates a data quality issue, not a genuine per-eye difference, so it
is logged (`PatientTableBuildLog.inconsistent_fields`,
`n_patients_inconsistent_demographics`) rather than resolved by an
unstated rule. `camera_binary` is included in this consistency-checked
group rather than the image-quality group because camera choice is a
visit-level equipment property, not an eye-level anatomical/quality
assessment.

### 3.3 Image-quality / anatomical eye-level indicators

`vessels`, `macula`, `focus`, `illumination` (source column
`Illuminaton` — BRSET's own spelling, not a transcription error in this
pipeline), `image_field`, `artifacts`, `optic_disc_int`.

**Rule: mean across the patient's eligible eyes.**

Justification and an explicit limitation: BRSET encodes these as small
integer codes (`vessels`/`macula`/`illumination`/`image_field`/
`artifacts` ∈ {1,2}; `focus` ∈ {0,1,2}) whose semantic direction (e.g.
does `1` mean "adequate" or "inadequate"?) is **not independently
verified against an authoritative BRSET data dictionary in this
repository.** Rather than guess a direction and silently pick
"any-positive" (which requires knowing which code value is the
"positive"/concerning one), mean aggregation is used because it
requires no assumption about direction and is fully reversible to the
per-eye values. This is flagged here as a documented open item: before
any real-data result using these features is presented as a clinical
finding, the raw code semantics should be confirmed against BRSET's
official documentation, and this rule revisited if a direction-aware
aggregation (e.g. any-positive) turns out to be more clinically
appropriate.

### 3.4 `n_non_dr_diagnoses`

**Rule: for each of the 12 non-DR diagnosis codes in
`src.transform.transformer.DIAG_COLS` (i.e. `DIAG_COLS` minus
`diabetic_retinopathy`), compute any-eye-positive per code, then sum
the 12 resulting per-code indicators.**

Justification: this is the declared, leakage-free replacement for the
legacy `n_diagnoses` feature (audit Sec 3.3), which included
`diabetic_retinopathy` in its sum while `DR_binary` — the prediction
target — is derived from `DR_ICDR`. `diabetic_retinopathy` is excluded
from every step of this computation, not just summed and subtracted
afterward, so it cannot leak back in via rounding or partial
correlation.

**Documented limitation, not silently overridden:** the other 12
diagnosis codes are established via the *same clinical grading session*
as `DR_ICDR`/`DR_SDRG`, i.e. they are concurrent-diagnosis information
from the same visit, not prior clinical history in the way
`has_hypertension` is. This is registered explicitly in
`configs/feature_provenance.csv` (`leakage_assessment` =
"LOW-MODERATE") and must be disclosed wherever `n_non_dr_diagnoses` is
used as a feature. It is included in the primary feature set per the
explicit remediation instruction for this item, not because the
concurrency caveat has been resolved.

### 3.5 Excluded: `exam_eye`

**Rule: excluded entirely from the patient-level table.**

Justification: left/right-eye indicator has no single meaningful value
once a patient's eyes are pooled into one row ("encode only if
meaningful after patient aggregation").

### 3.6 Excluded: `DR_SDRG`, `DR_ICDR`, `diabetic_retinopathy`, legacy `n_diagnoses`

**Rule: never enter any feature matrix, at any aggregation level.**

Justification: `DR_ICDR` defines the target itself; `DR_SDRG` is an
alternate DR severity scale (the same construct as the target);
`diabetic_retinopathy` is a direct DR diagnosis flag; legacy
`n_diagnoses` summed `diabetic_retinopathy` alongside other diagnoses.
All four are registered `EXCLUDED`/target-column in
`configs/feature_provenance.csv` and covered by the automated leakage
test (`tests/unit/test_feature_provenance_leakage.py`), which fails the
build if any of them is found in a feature matrix.

## 4. Feature-set sensitivity analyses (Problem C.6)

Three separate, clearly labelled feature sets are exposed by
`brset_dp_pipeline/data/feature_provenance.get_feature_set()`:

- `demographic_clinical_history` — age, comorbidity, and diagnosis-count
  features (Sec 3.2, 3.4 above).
- `image_quality_anatomical` — fundus image quality/anatomical fields
  (Sec 3.3 above).
- `combined_leakage_free` — the union of both (the primary feature set
  used for the main modelling results).

These are sensitivity analyses of *what the model is trained on*, and
must not be conflated with the fairness sensitivity analysis in
`docs/audit/remediation_plan.md` item A (per-subgroup training), which
is a different axis entirely.

## 5. Open items carried forward

- BRSET raw-code semantic verification for image-quality fields (Sec
  3.3) — not yet done; flagged, not silently assumed.
- `n_non_dr_diagnoses` concurrency caveat (Sec 3.4) — included per
  instruction, caveat must travel with every use of the feature.
- The patient-level table itself is not yet wired into a fold-
  generation / model-training pipeline — that is Phase 3.
