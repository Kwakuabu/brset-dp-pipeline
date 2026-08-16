# BRSET Differential Privacy Pipeline

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20%E2%80%94%20initial%20real--data%20pass%20complete-orange)](docs/audit/remediation_plan.md)

A privacy-preserving machine learning research pipeline for structured
ophthalmological metadata, built on the BRSET dataset. This repository
is mid-remediation: an initial implementation was audited, found to
have several confirmed methodological defects, and is being
systematically corrected on the `methodology-v2` branch. **Read this
section before anything else in this README.**

## Project status (read this first)

| | |
|---|---|
| **Corrected methodology** | Implemented and validated against synthetic fixtures. See `docs/audit/remediation_plan.md` for the phase-by-phase status of every fix. |
| **Real-data results** | **A multi-part Phase 8 real-data run has completed** (2026-08-12 through 2026-08-16, authorised by explicit instruction): Track 1's full prespecified grid (both architectures, all epsilons, all seeds) at both the default threshold and an identical nested-Youden-calibrated threshold applied to BOTH the DP and non-private comparator (an independent-audit correction — see `docs/audit/final_manuscript_correction_log.md`); a corrected fairness analysis using only like-for-like threshold comparisons; Track 2's full prespecified grid (all four architectures, both mechanisms, all 15 epsilons, 5 replicates, 25 folds — 15,000 combinations, 0 failures) plus threshold-independent discrimination/calibration metrics. Experimental grid coverage is complete on both privacy tracks; this is separate from, and does not extend, the *privacy* guarantee's scope — see `docs/methodology/privacy_threat_model.md` Sec 0 for exactly what is and is not covered by Track 1's formal DP guarantee. Real, not fabricated. See `docs/audit/remediation_plan.md` Phase 8, `docs/audit/final_validation_report.md`, `docs/audit/final_manuscript_correction_log.md`, and `docs/audit/manuscript_value_trace.md`. Any number in this repository's *legacy* files was produced by the pre-remediation methodology and must never be cited. |
| **Legacy pipeline** | The original ETL + DP experiments (`src/`, `experiment_e*.py`, `build_manuscript*.py`, `generate_*.py`) are frozen, marked LEGACY in-file, and preserved for provenance only — see `docs/audit/current_methodology_audit.md`. |

Three distinct things live in this repository. Do not confuse them:

1. **Primary formal-DP experiment ("Track 1")** — `brset_dp_pipeline/privacy/dpsgd_runner.py`. DP-SGD via [Opacus](https://opacus.ai/), a formal per-patient differential privacy guarantee with an achieved-epsilon accountant. This is the methodology the manuscript's title refers to.
2. **Secondary robustness analysis ("Track 2")** — `brset_dp_pipeline/privacy/perturbation_runner.py`. "Calibrated input-perturbation robustness" — noise-perturbed features fed to ordinary classifiers. **This is not a formal DP guarantee** and must never be described as one; see `docs/methodology/privacy_threat_model.md` Sec 11.
3. **Legacy pipeline** — the original ETL + DP prototype. Frozen, LEGACY-banner-marked in every affected file, kept for audit traceability only.

## Scientific question

For a diabetic-retinopathy screening classifier trained on structured
(non-image) BRSET metadata, how does formal patient-level differential
privacy affect discrimination/calibration performance and its
distribution across prespecified demographic subgroups, evaluated from
one shared model's predictions rather than per-subgroup-trained
models? Full statement, including what is explicitly out of scope:
`manuscript/v2/sections/01_research_question.md`.

## Dataset access

BRSET (v1.0.2) requires **credentialed access** via PhysioNet — it is
not openly public. PhysioNet credentialing, CITI "Data or Specimens
Only Research" training, and a signed Data Use Agreement (PhysioNet
Credentialed Health Data License 1.5.0) are required before download:
<https://physionet.org/content/brazilian-ophthalmological/>

Full access requirements, citation, and ethics provenance (verified
directly against the PhysioNet listing, not assumed):
`docs/governance/data_access_and_ethics.md`.

## Privacy unit and threat model

**Privacy unit: one patient.** The primary analytical table is one row
per patient (`brset_dp_pipeline/data/patient_table.py`); neighbouring
datasets are defined as differing by exactly one patient's row. Full
threat model — accountant, delta policy, bounds, multi-seed semantics,
and documented open limitations (no model-release composition
accounting implemented, `secure_mode=False`) — in
`docs/methodology/privacy_threat_model.md`.

## Installation

Supported Python: 3.11 (developed and tested on 3.11.9).

```bash
git clone https://github.com/Kwakuabu/brset-dp-pipeline.git
cd brset-dp-pipeline

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt          # base pipeline
pip install -r requirements-dev.txt      # test tooling
pip install -r requirements-privacy.txt  # Track 1 only (torch + opacus)
```

## Synthetic smoke test (no BRSET data required)

The entire corrected methodology — patient-level aggregation, leakage
guards, fold generation, Track 1 DP-SGD, Track 2 perturbation
robustness, fairness metrics, and statistics — is validated against
synthetic fixtures and requires no credentialed data access:

```bash
pytest tests/ -v
```

Run only the fast unit tests (skips DP-SGD/perturbation training,
which take a few seconds each):

```bash
pytest tests/unit/ -v
```

## Real-data preparation

1. Obtain `labels_brset.csv` via credentialed PhysioNet access (see
   above) and place it at `data/labels_brset.csv` (git-ignored).
2. Set an encryption/hashing salt (never commit this value):
   ```bash
   export BRSET_PATIENT_GROUP_ID_SALT="your-secret-salt"
   ```
3. **Do not present any output of this step as a final corrected
   finding** — as of the initial Phase 8 pass (2026-08-12), real
   results exist for a deliberately narrower-than-final scope; see
   `docs/audit/remediation_plan.md` Phase 8 and `docs/audit/
   final_validation_report.md` for exactly what has and has not run.

## Running the corrected pipeline

There is no single unified CLI entry point yet
(`brset_dp_pipeline/cli/` is scaffolded, not implemented). The actual,
tested scripts used for the Phase 8 real-data run:

```bash
python3 scripts/build_real_patient_table.py     # patient-level table + fingerprint
python3 scripts/run_track1_full.py              # Track 1, full prespecified grid
python3 scripts/run_track2_reduced.py           # Track 2, reduced grid (secondary cross-check)
python3 scripts/run_track2_full.py               # Track 2, full prespecified grid (primary result)
python3 scripts/run_fairness_analysis.py        # shared-model fairness analysis
python3 manuscript/v2/build_manuscript_v2.py    # rebuild the manuscript from the results
```

Raw per-patient predictions land under `data/derived/` (git-ignored);
only aggregate, patient-free summaries land under `outputs/{dataset,
track1_formal_dp,track2_perturbation_robustness,fairness}/`, which are
safe to commit. To compose the pipeline directly instead of using
these scripts:

```python
from brset_dp_pipeline.data.patient_table import build_patient_level_table
from brset_dp_pipeline.data.feature_provenance import get_primary_feature_columns, assert_no_leakage
from brset_dp_pipeline.evaluation.folds import generate_patient_folds
from brset_dp_pipeline.privacy.dpsgd_runner import run_outer_cv_dp
from brset_dp_pipeline.privacy.models_torch import build_logistic_model

# patient_df: eye-level dataframe with patient_group_id, DR_ICDR, DIAG_COLS,
# and the transformer.py-derived columns (see docs/methodology/patient_unit_definition.md)
patient_df, build_log = build_patient_level_table(eye_level_df)

feature_cols = get_primary_feature_columns()
folds = generate_patient_folds(patient_df["patient_group_id"], patient_df["DR_binary_patient"],
                                n_splits=5, n_repeats=5, random_seed=42)

oof_df, privacy_df, failures = run_outer_cv_dp(
    patient_df, feature_cols, "DR_binary_patient", "patient_group_id",
    folds, build_logistic_model, "logistic", config_id="run_001",
    target_epsilons=[1.0, 2.0, 4.0, 8.0], epochs=10, batch_size=32,
    max_grad_norm=1.0, noise_seeds=[1001, 1002, 1003],
)
```

See `tests/integration/` for the equivalent Track 2 and fairness/
threshold compositions, and `configs/*.yaml` for the prespecified
hyperparameter grids.

## Output structure

```
outputs/
├── legacy_pre_methodology_v2/   # frozen, superseded results — DO NOT CITE (see its README)
└── (corrected outputs land here once produced — none exist yet)

manuscript/
├── v2/                          # corrected manuscript source (generated, PENDING results)
├── *.docx                       # historical manuscripts — superseded, DO NOT CITE
```

Every corrected run persists its resolved config, environment
provenance, versioned fold assignment, and out-of-fold predictions
together under one run directory (`brset_dp_pipeline/evaluation/
run_io.py`).

## Reproducibility

- Deterministic run IDs (config + git commit hash —
  `brset_dp_pipeline/config/run_config.py`).
- Versioned, persisted patient-level fold assignments, reused
  identically across every architecture/privacy configuration in a
  run — never regenerated per config.
- Every seed (fold generation, DP noise, perturbation replicates) is
  recorded, never implicit.
- Package versions, platform, and git commit captured per run
  (`brset_dp_pipeline/evaluation/provenance.py`).

## Manuscript

`manuscript/v2/manuscript_v2.md`, generated by
`manuscript/v2/build_manuscript_v2.py`:

```bash
python3 manuscript/v2/build_manuscript_v2.py
```

Methods sections are populated now (patient-level unit of analysis,
feature provenance, formal privacy definition, fairness evaluation,
statistical plan). **Results shows real Phase 8 output**, 14 tables
covering Track 1's full grid (default and threshold-calibrated),
Track 2's full prespecified grid (primary result) and reduced grid
(secondary cross-check), and fairness across both architectures and
the full epsilon grid (see `docs/audit/remediation_plan.md` Phase 8
and `docs/audit/manuscript_value_trace.md`); **Conclusion still
renders "PENDING CORRECTED ANALYSIS"** by design — the builder never
auto-generates interpretive claims from numbers; that synthesis is a
human authorship task informed by, not generated from, these tables.
The builder never reads from `outputs/legacy_pre_methodology_v2/` and
contains no hard-coded numeric results (enforced by
`tests/integration/test_manuscript_v2_consistency.py`).

## Limitations

Full list: `manuscript/v2/sections/10_limitations.md` and
`docs/audit/remediation_plan.md`. Headline items: image-quality field
code semantics are not independently verified against an authoritative
BRSET data dictionary; Track 1 does not implement model-release
composition accounting; Track 2 provides no complete formal local-DP
proof; see the linked documents for the complete, current list (this
section is intentionally not duplicated here in full, to avoid drift).

## Citation

*Pending publication.* This work has not been submitted or published.
Do not cite this repository as a peer-reviewed source.

## Licence

MIT License — code only, no data included. BRSET data is governed by
its own PhysioNet Data Use Agreement (see Dataset access, above), not
by this repository's licence. See `LICENSE`.

## Further reading

- `docs/audit/current_methodology_audit.md` — every confirmed defect in the original implementation, with file/line citations.
- `docs/audit/remediation_plan.md` — phase-by-phase remediation status (single source of truth for "is X actually fixed").
- `docs/methodology/patient_unit_definition.md`, `privacy_threat_model.md`, `fairness_evaluation.md`, `statistical_analysis_plan.md`.
- `docs/governance/data_access_and_ethics.md`.
- `outputs/legacy_pre_methodology_v2/README.md` — why the legacy results must not be cited.
