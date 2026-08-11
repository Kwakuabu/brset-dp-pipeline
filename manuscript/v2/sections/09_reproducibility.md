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
