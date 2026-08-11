# Current Methodology Audit

**Audited state:** branch `experiment-e-full-parity`, commit `fd0268b`
(the commit `methodology-v2` was branched from).
**Audit date:** 2026-08-11.
**Method:** direct reading of the implementation files listed below —
no claim in this document is inferred from README/manuscript prose
alone; each is traced to a specific file and line range.

This document describes what the current pipeline *does*, not what its
comments or manuscript text claim it does. Where the two disagree, that
disagreement is itself recorded as a finding.

---

## 1. Repository / branch structure

| Branch | Head commit | Content |
|---|---|---|
| `main` | `0ee93ff` | Original secure ETL pipeline (extract → transform → load), no ML/DP experiments |
| `experiment-e-full-parity` | `fd0268b` | ETL pipeline + DP experiments A–E + manuscript builders (the audited state) |
| `methodology-v2` | branched from `fd0268b` | This remediation effort |

## 2. Data flow, as implemented

```
data/labels_brset.csv  (raw, patient_id present, one row per eye/image)
        │  src/extract/extractor.py
        ▼
databases/brset_source.db        (patient_id → patient_id_hash via EncryptionManager.hash_identifier)
        │  src/transform/transformer.py
        ▼
databases/brset_transformed.db   (patient_id_hash DROPPED at "Step 7", see §3.2)
        │  src/analytics/analytics.py, src/load/loader.py
        ▼
databases/brset_analytics.db  →  table `brset_analytics`
        │  src/dp/dp_engine_v2.py  (Experiments A–D)
        │  experiment_e.py, experiment_e_full.py  (Experiment E)
        ▼
databases/brset_analytics.db  →  tables experiment_{A,B,C,D}_v3, experiment_{E,C}_full_v4, ...
        │  generate_figures_tables.py, generate_publication_outputs.py
        ▼
outputs/tables/*.csv, outputs/figures/*.png
        │  build_manuscript.py, build_manuscript_bmc.py
        ▼
manuscript*.docx
```

SQLite (`brset_analytics.db`) is the **only** source of truth for most
result tables; several are never exported to CSV at all before being
read by manuscript builders.

## 3. Confirmed methodological issues

Each finding below cites the file and line range read to confirm it.

### 3.1 Fairness evaluation trains a separate model per subgroup (Problem A)

`experiment_e_full.py:199-237`:
- `build_groups(df, group_defs)` filters the full dataframe into one
  sub-dataframe per demographic group (8-way intersectional and 6-way
  single-dimension).
- `precompute_folds(X, y, ...)` and `evaluate_model_on_folds(...)` are
  then called **per group**, each fitting an independent
  `RepeatedStratifiedKFold` split and independent model instances
  (`run_sweep`, called once per `g_name` at line 302).

Consequence: reported "fairness gaps" compare the performance of *N
different models*, each trained on a demographically restricted,
smaller sample, not the performance of one deployed model across
demographic slices. This is a sensitivity analysis of "how well does a
model trained only on this subgroup perform," not a fairness audit.
The manuscript text (`build_manuscript.py`) presents this as measuring
fairness of a shared model — that framing is not supported by the code.

### 3.2 Patient-level grouping key is destroyed before modelling (Problem B)

- `src/extract/extractor.py:116`: `patient_id_hash =
  self.enc.hash_identifier(row["patient_id"])` — a one-way hash is
  correctly computed at extraction.
- `src/transform/transformer.py:132-138`: at "Step 7", `drop = [c for
  c in ["patient_id_hash", "nationality", "patient_age_enc", ...]]`
  then `df_clean = df.drop(columns=drop, ...)`. The hash is deleted
  before the row reaches `brset_transformed`/`brset_analytics`.
- `data/labels_brset.csv` header confirms `patient_id` exists in the
  raw data as a distinct column from `image_id`, i.e. BRSET is
  multi-image-per-patient and grouping is a real requirement, not
  hypothetical.

Consequence: no code path in the repository can currently determine
whether two rows belong to the same patient. `RepeatedStratifiedKFold`
in both `dp_engine_v2.evaluate_with_dp` and
`experiment_e_full.precompute_folds` splits at the row (image) level.
If any patient contributes more than one image, patient-level leakage
between train and test folds is possible and is currently
**unmeasured and unguarded** — there is no check, log, or test for it
anywhere in the codebase (`tests/` is empty).

### 3.3 Target leakage via `n_diagnoses` (Problem C)

- `src/transform/transformer.py:13-14`: `DIAG_COLS` includes
  `"diabetic_retinopathy"` as its first element.
- `src/transform/transformer.py:122-123`:
  `df["n_diagnoses"] = df[DIAG_COLS].sum(axis=1)` computed
  **immediately before** `df["DR_binary"] = (df["DR_ICDR"]>0).astype(int)`
  — `n_diagnoses` therefore includes a diabetic-retinopathy diagnosis
  indicator as one of its addends.
- `src/dp/dp_engine_v2.py:72-85` `FEATURE_COLS` includes `"n_diagnoses"`
  and the module docstring (lines 6-10) documents that `DR_SDRG` was
  *already* removed for exactly this reason ("both measure diabetic
  retinopathy severity ... label leakage") — the same class of leakage
  was identified once and only partially fixed. `n_diagnoses` was not
  audited against the same standard.

Consequence: the primary target-prediction models for `DR_binary` are
trained on a feature that is partly a direct function of a DR
diagnosis flag. Reported utility (F1/AUC) for DR prediction is
inflated by an unknown, unquantified amount.

### 3.4 No formal end-to-end differential privacy (Problem D)

`src/dp/dp_engine_v2.py`:
- `evaluate_with_dp` (lines 304-391): fits `StandardScaler` on
  `X_train` **non-privately** (line 338), then calls `inject_dp_noise`
  on the standardized (but not bounded/clipped) training features, then
  trains an ordinary `scikit-learn` estimator (`LogisticRegression`,
  `RandomForestClassifier`, `SVC`, `MLPClassifier`) with no
  privacy-aware optimizer.
- `inject_dp_noise` (lines 194-223): `sensitivity: float = 1.0` is a
  hardcoded default with no derivation from declared, bounded input
  ranges; it is applied uniformly to every standardized feature
  regardless of that feature's actual range.
- **Confirmed RNG bug**: inside the `for j in range(n_features)` loop
  (lines 205-221), each iteration constructs a **new**
  `Laplace(...random_state=RANDOM_SEED)` /
  `Gaussian(...random_state=RANDOM_SEED)` mechanism object using the
  *same* fixed `RANDOM_SEED` constant every time. This reseeds the
  per-feature RNG identically on every iteration rather than drawing
  from one continuing stream — verified by direct code inspection, not
  merely alleged by the task brief. Per-feature noise draws are not
  independent in the way the surrounding code assumes.
- The full Gaussian `delta` (`DELTA = 1e-5`, line 65) is passed
  unchanged to every one of the `n_features` independent per-feature
  Gaussian mechanisms (line 214-219), with no composition accounting
  across features — the *effective* `(ε, δ)` guarantee for the full
  feature vector is not the nominal `(ε, δ)` reported.
- No accountant, no clipping of per-sample gradients, no notion of
  "achieved epsilon" distinct from "requested epsilon" exists anywhere
  in the codebase.

Consequence: what the code and manuscript both call "differentially
private training" is calibrated additive noise on standardized,
unbounded features, applied once before ordinary (non-private) model
fitting, with a documented per-feature seed-reuse bug and an
undocumented, unaccounted composition across features. It does not
meet the standard definition of DP-SGD / formal DP model training, and
per §3.7 its own internal privacy-accounting code is not validated
against reference values.

### 3.5 Fairness definitions overlap and are non-exhaustive (Problem E)

`experiment_e_full.py:74-93` and `src/dp/dp_engine_v2.py:88-95`
(`SUBGROUPS`):
- The 6-group scheme (`Male_NonDiabetic`, `Male_Diabetic`,
  `Female_NonDiabetic`, `Female_Diabetic`, `Age_under_50`,
  `Age_over_60`) mixes two different partitions (sex×diabetes, and a
  separate age split) into one flat list. It is not one exhaustive,
  mutually exclusive taxonomy — a patient can appear in three of the
  six "groups" simultaneously (e.g. a 65-year-old diabetic male is in
  `Male_Diabetic` and `Age_over_60`, and is invisible to the
  `Age_under_50` vs `Age_over_60`-only implicit middle band).
- Ages 50–59 are excluded from the age split entirely
  (`< 0.50` vs `>= 0.60` on `patient_age_scaled`, line 92-93 /
  94 respectively) — a silent gap, not a documented exclusion.
- The 8-group scheme (`GROUP_DEFS_8`, lines 74-83) is a proper
  exhaustive partition (sex × diabetes × age-under/over-50), but it is
  then directly compared against the non-exhaustive 6-group scheme via
  a max−min gap "underestimation" metric (`experiment_e_full.py:418-429,
  621-644`) — comparing gaps from two structurally different,
  non-nested group systems and characterizing the difference as one
  system "underestimating" the other.

### 3.6 Fairness metric is Macro-F1 gap only (Problem F)

`experiment_e_full.py:240-268` (`evaluate_model_on_folds`) computes
only `macro_f1`, `balanced_accuracy`, and `roc_auc` per fold, then
`compute_gap` (lines 418-429) reduces this to a single max−min
Macro-F1 gap. No sensitivity/TPR, specificity/TNR, FPR, FNR, PPV, NPV,
PR-AUC, calibration, Brier score, or demographic-parity/equal-odds
metrics are computed anywhere in the fairness code. For a screening
task, false-negative-rate disparity — arguably the primary clinical
harm — is never measured.

### 3.7 RDP/zCDP accounting is unvalidated (Problem I)

`src/dp/dp_engine_v2.py:227-255`:
- `epsilon_to_zcdp`: `"ρ = ε² / 2 (for Laplace mechanism)"` is stated
  as fact in the docstring with no citation, no stated theorem, and no
  stated direction of the reduction (i.e. whether this is an upper
  bound, exact equivalence, or approximation under some regime).
- `pure_dp_to_rdp`: formula given as "approximate," with a second
  "more precise" formula given in a comment but not actually
  implemented — the code implements only the first, approximate
  version.
- No unit test exists anywhere validating either function against a
  published reference value.
- These conversions are computed from the *nominal per-feature* pure-ε
  used in `inject_dp_noise`, which (§3.4) is not the effective
  end-to-end privacy guarantee of the pipeline — so even a correct RDP
  conversion would be converting the wrong starting quantity.

### 3.8 Statistical analysis over non-independent samples (Problem H)

`src/dp/dp_engine_v2.py`:
- `bootstrap_ci` (lines 282-290) resamples the list of **25 CV fold
  scores** (`N_REPEATS=5 × N_SPLITS=5`, line 66-67) as if they were 25
  independent observations. Repeated/overlapping k-fold scores are
  correlated by construction (shared training data across folds within
  a repeat), so percentile bootstrap CIs computed this way understate
  true uncertainty.
- `cohens_d` (lines 294-300) is computed directly from these same
  correlated fold-score lists (used in `experiment_b_v2`,
  `save_stat_test`), inflating apparent effect sizes.
- `experiment_e_full.py:418-429` `compute_gap`: the fairness-gap CI is
  built by **subtracting the endpoints of two independently-bootstrapped
  CIs** (`gap_lo = best.ci_lower - worst.ci_upper`,
  `gap_hi = best.ci_upper - worst.ci_lower`) rather than
  bootstrapping the gap statistic directly — this does not produce a
  valid CI for the difference.
- `friedmanchisquare` (`experiment_e_full.py:485`) is used to test
  "gap invariance across ε," and a non-significant result (`p >= ALPHA`)
  is directly labeled `"invariant"` in the stored `invariant` column
  (line 503) and in generated summary text (line 690:
  `"INVARIANT" if r.invariant == 1 ...`). Failure to reject is treated
  as proof of invariance.
- No multiple-comparison correction (Holm/BH) is applied anywhere,
  despite dozens of Wilcoxon/Friedman/t-tests being run per
  model×mechanism×ε combination (`experiment_b_v2`,
  `build_comparison_and_stats`).
- `save_stat_test` (`dp_engine_v2.py:423-430`) does
  `round(p_value, 6)` with no floor — a sufficiently small p-value
  would print/store as `0.0`.

### 3.9 Cross-validation / evaluation design gaps (Problem G)

- No fold assignment is persisted to a versioned file independent of
  the DB; folds are regenerated from `RANDOM_SEED` on every run inside
  each script, so "the same outer folds across architectures/epsilons"
  is an assumption, not a verified/logged invariant.
- `warnings.filterwarnings("ignore")` is called at module scope in
  both `dp_engine_v2.py:54` and `experiment_e_full.py:48`, globally
  suppressing all warnings, including ones that could reveal silent
  fitting failures.
- `evaluate_model_on_folds` (`experiment_e_full.py:240-257`) wraps
  each fold's fit/predict in a bare `except Exception: continue`,
  silently dropping failed folds from the mean without logging what
  failed or how many folds were dropped.
- Package versions, platform, and hardware are not recorded with any
  result row.

### 3.10 Hardcoded paths and configuration (Repository engineering)

- `experiment_e_full.py:50`: `BASE = Path("/Users/sil/Documents/brset_pipeline")`
  — a machine-specific absolute path, hardcoded.
- `requirements.txt`: all dependencies pinned with `>=` only (no exact
  lock file); no `pytest`, no `opacus`, no linting/type-checking
  tooling declared anywhere in the repo.
- `tests/` directory exists but contained zero files prior to this
  audit.

### 3.11 Manuscript builders contain hard-coded results

`build_manuscript.py`, `build_manuscript_bmc.py`,
`generate_publication_outputs.py`, `generate_figures_tables.py`:
static-string grep for the pattern `0.XXXX` (4 decimal digits) found
10–12 matches per file **inside literal Python strings** (e.g.
`build_manuscript.py:400-402`: `"...the Multilayer Perceptron achieved
the highest macro F1 (0.7522, 95% CI [0.7410, 0.7630])..."` typed
directly into the manuscript text, not interpolated from a loaded
result file at the point of use for that sentence). This means some
manuscript numbers can silently drift out of sync with the underlying
result tables with no automated check to catch it.

## 4. What is *not* found to be broken

For completeness / calibration of this audit: `experiment_e_full.py`'s
own DB-integrity guard (`verify_v3_untouched`, lines 155-178, called
pre- and post-run) correctly verifies that legacy `_v3` tables are not
mutated by the new `_v4` sweep — this pattern (namespaced tables,
pre/post row-count verification) is sound engineering practice and is
worth preserving conceptually in the corrected pipeline's provenance
logging, even though the experiment logic it protects (§3.1) is
invalid.

`patient_id_hash` computation itself (`extractor.py:116`, using a
one-way hash) is appropriate as a de-identification step — the defect
is that it is discarded downstream (§3.2), not that it was computed
incorrectly.

## 5. Scope note

This audit covers the files read directly for this document
(`experiment_e_full.py`, `src/dp/dp_engine_v2.py`,
`src/transform/transformer.py`, `src/extract/extractor.py`,
`requirements.txt`, manuscript builders, raw data header). It does not
yet cover `src/analytics/analytics.py`, `src/checkpoint/`,
`src/drift/`, `src/security/`, `src/validation/`, `dashboard.py`,
`pipeline.py`, or `src/dp/dp_engine.py` (the pre-v2 engine) in the same
line-level depth; these will be reviewed as needed in later phases if
they intersect the corrected pipeline.
