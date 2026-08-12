## Reproducibility

Every run persists its resolved configuration, environment provenance
(package versions, platform, git commit — `brset_dp_pipeline/
evaluation/provenance.py`), a deterministic run ID (hash of
configuration + git commit — `brset_dp_pipeline/config/
run_config.py`), the exact patient-level outer fold assignment
(versioned JSON — `brset_dp_pipeline/evaluation/folds.py`), and every
out-of-fold prediction, together under one run directory
(`brset_dp_pipeline/evaluation/run_io.py`). The same outer folds are
reused, unmodified, across every architecture/privacy-configuration
combination in a run — verified directly
(`tests/integration/test_oof_runner.py::
test_same_folds_reused_across_two_architectures_give_same_test_sets`).

Commands for environment setup, the synthetic smoke test, and the unit
test suite are given in `README.md`. The full test suite (`pytest
tests/`) passes using synthetic fixtures only — no BRSET data is
required to validate the methodology described in this manuscript;
run `pytest tests/ -v` for the current pass count rather than trusting
a number typed here, which could go stale as tests are added.

**Real-data run commands** (credentialed BRSET access required, see
"Dataset access" — `docs/governance/data_access_and_ethics.md`):

```bash
export BRSET_PATIENT_GROUP_ID_SALT="<your-secret-salt>"   # never commit this
python3 scripts/build_real_patient_table.py     # patient-level table + fingerprint
python3 scripts/run_track1_full.py              # Track 1, full prespecified grid
python3 scripts/run_track2_reduced.py           # Track 2, documented reduced grid
python3 scripts/run_fairness_analysis.py        # shared-model fairness analysis
python3 manuscript/v2/build_manuscript_v2.py    # rebuild this document from the results
```

Raw per-patient predictions are written under `data/derived/`
(git-ignored); only aggregate, patient-free summary statistics are
written under `outputs/{dataset,track1_formal_dp,
track2_perturbation_robustness,fairness}/` and are safe to commit.
`docs/audit/remediation_plan.md` Phase 8 and `docs/audit/
final_validation_report.md` record exactly what was run, when, and
what remains outstanding.
