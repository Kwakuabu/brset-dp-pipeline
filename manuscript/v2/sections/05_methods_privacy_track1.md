## Methods: Formal Privacy Definition and Accountant (Track 1)

**Privacy unit: one patient.** **Neighbouring datasets:** two datasets
differ by the addition/removal of exactly one patient's row (add/
remove neighbouring relation) — the standard relation assumed by
Poisson-subsampling DP-SGD amplification. Because the primary
analytical table is one row per patient, Opacus's per-example DP-SGD
guarantee coincides with a per-patient guarantee (full statement:
`docs/methodology/privacy_threat_model.md` Sec 2).

**Mechanism:** DP-SGD (Abadi et al. 2016) via
[Opacus](https://opacus.ai/) (`opacus==1.5.4`, `torch==2.11.0`, pinned
in `requirements-privacy.txt`), two architectures
(`brset_dp_pipeline/privacy/models_torch.py`): a linear model and a
one-hidden-layer MLP. Per-sample gradient clipping (`max_grad_norm`),
Gaussian noise, Opacus's RDP accountant (`PrivacyEngine(accountant=
"rdp")`). **No manual RDP/zCDP re-derivation occurs anywhere in this
track** — achieved epsilon is read from
`privacy_engine.get_epsilon(delta)` *after* training, never assumed
equal to the target.

**Bounds:** every input is min-max scaled to `[0,1]` using fixed,
training-fold-independent bounds derived from each feature's
definitional construction (`configs/feature_bounds.yaml`), not
StandardScaler statistics fit on the training fold.

**Delta policy:** $\delta = 1/(10N)$ per fold ($N$ = that fold's
training-patient count), satisfying $\delta < 1/N$ by construction and
recorded per fold, not fixed once globally.

**Multiple noise seeds:** `configs/privacy_track1.yaml` specifies
independent seeds per fold/architecture/epsilon, characterizing
*utility* variability under a fixed formal guarantee — achieved
epsilon is a deterministic function of the mechanism's hyperparameters
and is identical across seeds for one configuration (verified:
`tests/integration/test_dpsgd_runner.py::
test_achieved_epsilon_identical_across_noise_seeds_same_config`).

**No epsilon is recommended by any code in this track.** Model
release/composition accounting is not implemented (no trained model
weights are exported as artifacts) — full statement of this open
limitation in `docs/methodology/privacy_threat_model.md` Sec 8.
