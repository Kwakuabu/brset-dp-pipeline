## Methods: Calibrated Input-Perturbation Robustness (Track 2)

A secondary, structurally distinct sensitivity analysis, **not** a
formal DP-SGD guarantee (`brset_dp_pipeline/privacy/
perturbation_runner.py`, `perturbation.py`). Called "calibrated
input-perturbation robustness" throughout this manuscript, per the
task instruction behind this remediation program: no complete formal
local-DP proof is supplied, so the more assertive label is not used.
**Track 2 results are never combined with a Track 1 privacy
conclusion.**

Four architectures (Logistic Regression, Random Forest, SVM, MLP).
Every feature is bounded-scaled (same fixed bounds as Track 1), then
independently-seeded Laplace or `GaussianAnalytic` noise is added to
the *training* fold only (`derive_child_seed()` gives every
`(fold, architecture, epsilon, mechanism, feature, replicate)`
combination its own seed — no two features ever share a noise draw,
correcting the confirmed legacy same-seed-per-feature bug). Epsilon
and delta are both split evenly across features under basic
composition, and the released vector's composed totals are recorded
per row — the legacy mechanism split only epsilon and silently applied
the full delta to every per-feature Gaussian mechanism.

Full scope statement — including why basic (not RDP) composition is
used, and why "input perturbation + post-processing" is only a
*plausible*, not a proven, local-DP argument here — in
`docs/methodology/privacy_threat_model.md` Sec 11.
