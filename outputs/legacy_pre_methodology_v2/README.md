# LEGACY OUTPUTS — SUPERSEDED METHOD, DO NOT CITE

Everything under this directory (`tables/`, `figures/`, `experiment_e/`,
`experiment_e_full/`, `publication/`, `aci_submission_final/`) was produced
by the pre-`methodology-v2` pipeline (`src/dp/dp_engine_v2.py`,
`experiment_e_full.py`, `experiment_e.py`, `generate_figures_tables.py`,
`generate_publication_outputs.py`, `build_manuscript*.py`) that existed on
the `experiment-e-full-parity` branch as of commit `fd0268b`.

**These results must not be presented, cited, or reused as corrected
findings.** They were generated under a methodology with confirmed,
documented defects — see `docs/audit/current_methodology_audit.md` and
`docs/audit/remediation_plan.md` for the full list. In summary:

- Fairness ("Experiment E") trained a **separate model per demographic
  subgroup**, which is not a valid audit of a shared deployed model.
- No patient-level grouping key survived into the modelling layer, so
  patient-level leakage between train/test folds was never checked or
  ruled out (BRSET has multiple images per patient).
- `n_diagnoses`, a model feature, is partly derived from the
  `diabetic_retinopathy` diagnosis flag while predicting diabetic
  retinopathy — target leakage.
- The "differential privacy" applied here is feature-level noise
  injection with `sensitivity=1.0` hardcoded (no bound derivation), a
  **reused random seed across every feature** (verified bug, not
  independent noise), non-private preprocessing, and ordinary
  `scikit-learn` estimators trained afterward — not formal DP-SGD, no
  privacy accountant, no achieved-epsilon tracking. It does not
  establish a defensible end-to-end DP guarantee.
- The RDP/zCDP conversion functions state `ρ = ε²/2` "for Laplace" as
  if this were a validated, sourced conversion; it is not derived or
  cited anywhere in the code.
- Statistical tests (Friedman "invariance", bootstrap CIs, Cohen's d)
  were computed over repeated/overlapping cross-validation scores
  treated as independent observations.

Corrected results, once produced under `methodology-v2`, will be written
to `outputs/` (not this directory) with full provenance (run ID, git
commit, dataset fingerprint, patient count, fold, seed, achieved
epsilon/delta) attached to every row. Manuscript builders under
`manuscript/v2/` are configured to read only from the corrected output
path and must never read from `outputs/legacy_pre_methodology_v2/`.

This directory is retained for traceability and reproducibility of the
historical (flawed) analysis only. Nothing here is deleted.
