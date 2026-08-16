# Privacy Threat Model (Track 1 — Formal DP-SGD)

This document defines the formal differential privacy guarantee
implemented by `brset_dp_pipeline/privacy/dpsgd_runner.py`
("Track 1"), as required by audit item D
(`docs/audit/remediation_plan.md`). It exists so no privacy claim in
this repository or a downstream manuscript rests on an implicit or
undocumented assumption.

## 0. Scope statement (read this first)

**The DP-SGD training mechanism for the probabilistic scoring model
satisfies patient-level differential privacy under the stated
neighbouring-dataset definition (Sec 2) and Opacus accountant (Sec 5).
Data-dependent threshold selection (Sec 8), model/configuration
selection (Sec 8), and evaluation-result publication (this repository's
output tables, figures, and manuscript) are outside that formal
guarantee unless separately accounted for.**

This is the canonical scope statement for this repository. Every other
document (README, manuscript, limitations sections) that describes
Track 1's privacy guarantee should either quote this sentence or link
here rather than restate a shorter, potentially lossy paraphrase.
Concretely, this means:

- The trained scoring model's *parameters*, as produced by
  `dpsgd_runner.train_one_fold_dp`, carry the reported
  `achieved_epsilon` guarantee for the patients in its training fold.
- The **Youden/sensitivity-target threshold** selected on
  inner-validation data (Sec 8 below,
  `brset_dp_pipeline/privacy/dpsgd_nested_threshold.py`) is itself a
  data-dependent statistic. It is not covered by the model's reported
  epsilon and must not be described as releasable "under" that
  epsilon.
- **Which architecture, epsilon, or seed is presented as the headline
  result** is a selection made by inspecting evaluation output; that
  selection process is not itself epsilon-accounted.
- **The tables and figures in this repository's outputs and manuscript
  are ordinary (non-private) summary statistics of DP-trained models'
  predictions.** Publishing them is not itself a differentially
  private release mechanism — no claim in this repository should be
  read as suggesting the published evaluation artifacts carry a
  formal privacy guarantee of their own.

## 1. What Track 1 is, and is not

Track 1 is DP-SGD training via [Opacus](https://opacus.ai/)
(`torch==2.11.0`, `opacus==1.5.4` — pinned in
`requirements-privacy.txt`) for two architectures: a linear model
(`build_logistic_model`) and a one-hidden-layer MLP
(`build_mlp_model`), both in
`brset_dp_pipeline/privacy/models_torch.py`.

It is **not** the legacy feature-noise-injection approach in
`src/dp/dp_engine_v2.py` (frozen legacy — see
`docs/audit/current_methodology_audit.md` Sec 3.4), which fits a
non-private scaler, adds calibrated noise to standardized-but-unbounded
features with a documented per-feature seed-reuse bug, and then trains
an ordinary (non-private) `scikit-learn` estimator. That approach is
preserved as **Track 2** (Phase 5), relabeled "calibrated input-
perturbation robustness," and its results must never be described as
DP-trained or combined with any Track 1 privacy conclusion.

## 2. Privacy unit and neighbouring-datasets definition

**Privacy unit: one patient.**

**Neighbouring datasets:** two patient-level datasets $D$, $D'$ are
neighbours if $D'$ is obtained from $D$ by adding or removing exactly
one patient's row (the standard "add/remove" neighbouring relation,
which is what Opacus's Poisson-subsampling privacy amplification
assumes). Track 1 does **not** use the "replace one record" variant.

This is a *patient*-level guarantee, not merely an *image*-level one,
specifically because the primary analytical table
(`brset_dp_pipeline/data/patient_table.py`, Phase 2) is one row per
patient. Opacus's standard per-training-example DP-SGD guarantee is a
per-*row* guarantee; because each row is one patient, per-row and
per-patient coincide here by construction. This equivalence is the
entire reason Phase 2 built a patient-level table before this module
existed — running DP-SGD on the eye-level (multi-row-per-patient)
table would give a per-*image* guarantee, which is **not** equivalent
to and is weaker than a per-patient guarantee for any patient
contributing more than one image.

## 3. Feature bounds

Every input to Track 1 is min-max scaled to `[0, 1]` using **fixed,
training-fold-independent** bounds declared in
`configs/feature_bounds.yaml` and applied by
`brset_dp_pipeline/privacy/bounds.py` (`bounded_scale_train_test`).
This is deliberately *not* `evaluation/preprocessing.py`'s
`StandardScaler`, which fits on the training fold's own statistics —
acceptable for Track 2 / non-private baselines, but private-data-
dependent preprocessing whose privacy cost is not accounted for, which
Problem D explicitly prohibits for Track 1 ("Avoid private data-
dependent preprocessing unless its privacy cost is accounted for").

Every bound is derived from the feature's **definitional** range (how
it is constructed in `src/transform/transformer.py` /
`brset_dp_pipeline/data/patient_table.py`), not from any fold's
observed min/max — e.g. `patient_age_scaled` is bounded `[0,1]` because
it is *constructed* as `age.clip(0,100)/100`, and `n_non_dr_diagnoses`
is bounded `[0,12]` because it is a sum of exactly 12 binary
indicators. See `configs/feature_bounds.yaml` for the full table and
its stated open limitation (image-quality field code semantics not
independently verified — same caveat as
`docs/methodology/patient_unit_definition.md` Sec 3.3).

## 4. Delta policy

**Rule:** $\delta = \dfrac{1}{10N}$, where $N$ is the number of
patients in that fold's training split
(`brset_dp_pipeline.privacy.dpsgd_runner.compute_delta`).

This satisfies "$\delta < 1/N$" by construction for any $N>0$
(informally, a common guideline for DP-SGD is $\delta \ll 1/N$ so that
the guarantee is not vacuous — see e.g. Dwork & Roth, *The Algorithmic
Foundations of Differential Privacy*, on choosing $\delta$ negligible
in $N$). Because $N$ varies by fold (patient count differs slightly
per outer split), $\delta$ is **computed and stored per fold**, not
fixed once for the whole run — every `PrivacyRunRecord` row carries its
own `delta` value.

## 5. Mechanism, clipping, and accountant

- **Mechanism:** DP-SGD (Abadi et al. 2016) via Opacus's
  `PrivacyEngine.make_private_with_epsilon`.
- **Per-sample gradient clipping:** `max_grad_norm` (config:
  `configs/privacy_track1.yaml`, default `1.0`), applied by Opacus to
  every per-sample gradient before noise addition.
- **Noise:** Gaussian, calibrated by Opacus's own search procedure to
  hit the requested `target_epsilon` at the given `target_delta`,
  `epochs`, and Poisson sampling rate (`batch_size / n_train`). The
  resulting `noise_multiplier` is recorded per run.
- **Accountant:** Opacus's RDP accountant (`PrivacyEngine(accountant=
  "rdp")`). **No manual RDP/zCDP re-derivation happens anywhere in
  Track 1** — contrast the frozen-legacy `src/dp/dp_engine_v2.py`
  (`pure_dp_to_rdp`, `epsilon_to_zcdp`), whose unsourced conversions
  (audit item I) are not reused here at all. `achieved_epsilon` is
  read directly from `privacy_engine.get_epsilon(delta)` **after**
  training completes, not assumed to equal `target_epsilon`.
- **Sampling:** Opacus's `DPDataLoader` performs Poisson subsampling
  internally once wrapped by `make_private_with_epsilon`; the
  `sampling_rate` actually used is read back from the wrapped loader
  (`train_loader.sample_rate`) and stored, not recomputed by hand.

## 6. Multiple noise seeds

`configs/privacy_track1.yaml` specifies `noise_seeds: [1001, 1002,
1003]`. These seed both the DataLoader's shuffling and (via
`torch.manual_seed`) the model's weight initialization and Opacus's
internal noise draws. **They characterize *utility* variability under
a fixed formal guarantee, not the guarantee itself**: for a given
`(target_epsilon, epochs, batch_size, n_train)` configuration,
`achieved_epsilon` and `noise_multiplier` are deterministic functions
of those hyperparameters in Opacus's accountant and are therefore
identical across noise seeds — only the trained model's weights, and
hence its predictions, vary. This is stated explicitly here so it is
never mistaken for "three different privacy guarantees."

## 7. No epsilon is "recommended" by this module

Track 1 sweeps a fixed grid of target epsilons
(`configs/privacy_track1.yaml`) and records results for all of them.
**No function in `brset_dp_pipeline/privacy/` selects or recommends an
operating-point epsilon.** Any such recommendation belongs to Phase
6/7 (fairness/statistics and reporting), must be based on a
prespecified utility/fairness criterion decided *before* looking at
results, and must be accompanied by an explicit statement that the
appropriate epsilon is context-dependent — not "ε=2.0 is commonly
used," which is the overclaim documented in
`docs/audit/current_methodology_audit.md` and explicitly named as
prohibited in the task instructions behind this remediation program.

## 8. Model release and composition — not currently implemented

**No trained Track 1 model weights are exported or released as
artifacts anywhere in this repository.** Only out-of-fold predictions
and privacy metadata records (`PrivacyRunRecord`: target/achieved
epsilon, delta, noise multiplier, clipping norm, sampling rate,
epochs, steps, accountant, seed) are persisted.

If model weights were ever released (e.g. published for external
inference), three additional privacy considerations would need
explicit accounting that **this repository does not currently
perform**:

1. **Composition across released models.** If multiple models (e.g.
   different architectures, epsilons, or noise seeds) were released
   together, the total privacy loss to a patient present in the
   training data of more than one released model composes across them
   (basic or advanced composition, or a joint accountant run across
   all released mechanisms) and would exceed any single model's
   reported `achieved_epsilon`. Not computed here.
2. **Model/config selection.** Choosing a "best" configuration (e.g.
   the epsilon or seed with the best held-out F1) based on evaluation
   results derived from private data is itself a data-dependent
   disclosure step. If that selection process itself needs a privacy
   guarantee (e.g. because the selection criterion could be probed
   repeatedly), it would need its own accounting (e.g. via the
   sparse vector technique or a report-noisy-max mechanism). Not
   implemented here — model/config selection in this repository is for
   internal evaluation and reporting only, not for released decision
   mechanisms.
3. **Data-dependent threshold selection.** The Youden and
   sensitivity-target thresholds selected by
   `brset_dp_pipeline/privacy/dpsgd_nested_threshold.py` are computed
   from an inner-train-only model's scores on inner-validation data —
   itself private data. If a calibrated threshold were released
   alongside a model (e.g. as a recommended operating point), its own
   privacy cost is not accounted for by that model's reported
   `achieved_epsilon` and would need separate treatment. **A
   calibrated threshold reported in this repository's outputs must
   never be described as covered by, or releasable "under," the
   associated model's epsilon.** This is an extension of item 2
   (model/config selection), not a separate mechanism, but is called
   out explicitly because threshold selection is easy to overlook as
   "just evaluation" rather than a data-dependent disclosure step.

All three are documented as **open limitations**, per the task
instruction to stop and document rather than silently assume a release
plan that does not exist.

## 9. Known implementation limitation: `secure_mode`

Opacus's `PrivacyEngine` defaults to `secure_mode=False`, which uses
standard (non-cryptographic) PyTorch RNG for noise generation — Opacus
itself warns this is "perfectly fine for experimentation ... but
remember to turn it on ... before production." Track 1 as implemented
here uses the default (`secure_mode=False`) throughout, consistent
with its stated scope (research/manuscript evaluation, not a deployed
system). This is flagged explicitly rather than silently accepted; any
future production use of this code must revisit this setting.

## 10. Summary of stored fields per run

Every `PrivacyRunRecord` (see `brset_dp_pipeline/privacy/
dpsgd_runner.py`) stores: `config_id`, `fold_id`, `architecture`,
`noise_seed`, `target_epsilon`, `achieved_epsilon`, `delta`,
`noise_multiplier`, `max_grad_norm`, `sampling_rate`, `epochs`,
`n_steps`, `accountant`, `n_train`, `n_test`.

## 11. Track 2 — Calibrated Input-Perturbation Robustness

**Track 2 is not Track 1, and its results must never be combined with
a Track 1 privacy conclusion.** It is implemented in
`brset_dp_pipeline/privacy/perturbation.py` and
`perturbation_runner.py`, and is the corrected, relabeled successor to
the legacy `src/dp/dp_engine_v2.inject_dp_noise` (frozen legacy — audit
Sec 3.4). Throughout this repository it is called **"calibrated
input-perturbation robustness,"** never "DP-trained model," per the
task instruction: *"Rename it throughout as 'calibrated
input-perturbation robustness' unless a complete formal local-DP proof
is supplied."* **No such proof is supplied here.**

### 11.1 What was actually fixed vs. what remains unresolved

Three concrete defects in the legacy mechanism are fixed:

1. **Sensitivity.** The legacy code assigned `sensitivity=1.0` to
   features standardized by a non-privately-fit `StandardScaler`
   (unbounded, arbitrary variance) — an unjustified assumption; the
   *true* sensitivity of an unbounded standardized feature is
   undefined/unbounded, so the claimed guarantee was false. Track 2
   scales every feature to `[0,1]` using the **same fixed,
   training-fold-independent bounds as Track 1**
   (`configs/feature_bounds.yaml`, `brset_dp_pipeline/privacy/
   bounds.py`), so `sensitivity=1.0` is now the actual declared range
   a single record can move a feature value, not a default applied to
   data with no declared range.
2. **RNG seed reuse.** The legacy code reconstructed each feature's
   noise mechanism with the *same* fixed `random_state` inside a
   per-feature loop — a confirmed bug (`tests/unit/
   test_phase1_known_issues.py::
   test_inject_dp_noise_reuses_seed_across_features`). Track 2 derives
   an independent seed per `(fold, architecture, target_epsilon,
   mechanism, feature, replicate)` via `derive_child_seed()` (a
   deterministic hash of the master seed and that exact key tuple —
   see `perturbation.py`), so no two features ever share a noise draw.
3. **Composition.** The legacy code correctly split epsilon across
   features under basic composition (`per_feature_epsilon = epsilon /
   n_features`) but passed the **full** `delta` to *every one* of the
   `n_features` independent Gaussian mechanisms — the effective
   composed delta for the released feature vector was therefore
   `n_features × delta`, never reported. Track 2 also splits `delta`
   evenly (`per_feature_delta = delta / n_features`), so under basic
   composition the released vector's total `(epsilon, delta)` equals
   the requested `(target_epsilon, target_delta)` by construction, and
   both the per-feature and composed totals are recorded in every
   `perturbation_records` row.

**Numerical safety note:** the Gaussian mechanism uses diffprivlib's
`GaussianAnalytic` (exact analytic calibration, valid for any
`epsilon > 0`), not the classic `Gaussian` mechanism, which raises for
`epsilon > 1` — a real, encountered constraint once epsilon is split
across few features, not a hypothetical edge case (`configs/
privacy_track2.yaml`'s epsilon grid triggers it with fewer than ~10
features at the higher end).

**What is *not* claimed:** basic composition is used, not the tighter
RDP/moments-accountant-style composition Track 1 gets from Opacus.
Noise is added to the **training fold's features only** (mirroring the
legacy design); the test fold is evaluated on clean, bounded-but-
unperturbed features so utility is reported honestly. Because only the
training release is perturbed, and standard DP post-processing
immunity means any computation on already-DP data remains under the
same guarantee, there is a *plausible* argument that the trained
classifier's predictions remain protected under the training release's
`(target_epsilon, target_delta)` — but **this is not a complete,
reviewed formal local-DP proof**, and per the task instruction this
repository does not claim one. Track 2 is presented purely as a
**noise-robustness sensitivity analysis**: it asks "how much does
utility degrade as calibrated per-feature noise increases," not "what
is the formal privacy guarantee of the released model."

### 11.2 Multiple noise seeds / replicates

`n_replicates` independent replicates are run per
`(fold, architecture, target_epsilon, mechanism)` — each replicate uses
a distinct set of per-feature seeds (via `replicate_idx` in the
`derive_child_seed` key), producing independent noise draws and hence
independent trained models. These replicates exist to **quantify
utility variability under perturbation**, analogous to Track 1's
multiple noise seeds (Sec 6) but for a structurally different
mechanism (input perturbation + ordinary training, vs. DP-SGD).

### 11.3 Labeling requirements enforced in code

Every output row from `run_outer_cv_perturbation` carries
`privacy_track = "track2_perturbation_robustness"` (a Python constant,
`PRIVACY_TRACK_LABEL`, not a free-text string chosen per call site) so
downstream reporting (Phase 6/7) can mechanically distinguish Track 1
and Track 2 rows and refuse to combine them into one privacy claim.
