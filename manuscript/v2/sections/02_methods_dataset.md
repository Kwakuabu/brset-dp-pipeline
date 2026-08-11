## Methods: Dataset and Access

BRSET (A Brazilian Multilabel Ophthalmological Dataset), version
1.0.2, obtained via PhysioNet under the PhysioNet Credentialed Health
Data License 1.5.0 / Data Use Agreement 1.5.0. Credentialed access
(PhysioNet credentialing, CITI training, signed DUA) is required —
this dataset is **not** openly public. Original ethics approval: São
Paulo Federal University (UNIFESP) institutional review board, CAAE
33842220.7.0000.5505; individual consent was waived by that IRB and
images were anonymized prior to release. Full details, citation, and
verification date: `docs/governance/data_access_and_ethics.md`.

Raw structure: one row per eye image, `patient_id` distinct from
`image_id`. Measured directly from the locally available raw file
(not yet independently cross-validated against BRSET's official
release metadata): 16,266 image rows, 8,524 unique patients, mean 1.91
images/patient (median 2, max 4) — see `docs/methodology/
patient_unit_definition.md` Sec 1.
