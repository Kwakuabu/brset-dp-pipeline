# Manuscript Value Trace

Maps every table in `manuscript/v2/manuscript_v2.md`'s Results section
back to the exact source CSV it was loaded from, per `docs/audit/
final_validation_report.md` Sec 7. This is a human-readable
complement to the automated guarantee already enforced by
`tests/integration/test_manuscript_v2_consistency.py::
test_present_results_are_loaded_and_every_number_traces_to_the_csv`,
which proves the *mechanism* (the builder only ever echoes numbers
present in a loaded CSV, never computes or invents them) using a
fabricated fixture. This document instead confirms the mechanism
against the *actual* files currently in `outputs/`.

## How to verify this yourself

Every row below can be checked with:

```bash
python3 manuscript/v2/build_manuscript_v2.py   # regenerate manuscript_v2.md
diff <(csvtool ... ) ...                        # or just open the CSV directly
```

More simply: every number appearing under a `### <Table Name>` heading
in `manuscript_v2.md`'s Results section is a verbatim cell from the
CSV listed below for that heading — `render_results_section()`
(`manuscript/v2/build_manuscript_v2.py`) does nothing but
`pandas.DataFrame.to_markdown()` on the loaded CSV; it performs no
computation, rounding, filtering, or lookup beyond what's already in
the file.

## Table-to-source map

| Manuscript heading | Source file | Produced by | What it contains |
|---|---|---|---|
| Dataset Characteristics | `outputs/dataset/table1_characteristics.csv` | `scripts/build_real_patient_table.py` | Cohort size, complete-case filter counts, DR prevalence, inconsistent-demographics count — all aggregate. |
| Track1 Summary | `outputs/track1_formal_dp/summary.csv` | `scripts/run_track1_full.py` | Default-threshold (0.5) accuracy/sensitivity/specificity/ROC-AUC per (architecture, target_epsilon, noise_seed), full prespecified grid. |
| Track1 Nonprivate Summary | `outputs/track1_formal_dp/nonprivate_summary.csv` | `scripts/run_track1_full.py` | Same metrics for the non-private comparator, same folds. |
| Track1 Achieved Epsilon Summary | `outputs/track1_formal_dp/achieved_epsilon_summary.csv` | `scripts/run_track1_full.py` | Mean/std/min/max achieved epsilon per (architecture, target_epsilon), read from Opacus's accountant, never assumed equal to target. |
| Track1 Threshold Recalibrated Summary | `outputs/track1_formal_dp/threshold_recalibrated_summary.csv` | `scripts/run_track1_threshold_recalibrated.py` | Accuracy/sensitivity/specificity under BOTH the default threshold and the inner-validation-calibrated (Youden) threshold, per (architecture, target_epsilon) — the table that shows sensitivity recovering from ~0.0 to ~0.81-0.85 once calibrated. |
| Track1 Threshold Recalibrated Thresholds | `outputs/track1_formal_dp/threshold_recalibrated_thresholds.csv` | `scripts/run_track1_threshold_recalibrated.py` | Mean/std/min/max of the actual selected threshold value per config, across the 25 folds. |
| Track2 Summary | `outputs/track2_perturbation_robustness/summary.csv` | `scripts/run_track2_reduced.py` | Accuracy/sensitivity/specificity per (architecture, mechanism, target_epsilon), reduced grid (4 architectures x 2 mechanisms x 6 epsilons x 3 replicates x 5 folds). Retained as a secondary, smaller-scope cross-check now that the full grid below exists — no longer the primary Track 2 result. |
| Track2 Composition Summary | `outputs/track2_perturbation_robustness/composition_summary.csv` | `scripts/run_track2_reduced.py` | Composed epsilon/delta/sensitivity for the reduced-grid configurations above (basic composition, both split across features — see `docs/methodology/privacy_threat_model.md` Sec 11). |
| Track2 Full Summary | `outputs/track2_perturbation_robustness/full/summary.csv` | `scripts/run_track2_full.py` | Accuracy/sensitivity/specificity per (architecture, mechanism, target_epsilon), full prespecified grid from `configs/privacy_track2.yaml` (4 architectures x 2 mechanisms x 15 epsilons x 5 replicates x 25 folds = 15,000 combinations, 0 failures). This is now the primary Track 2 result. Run in 120 checkpointed (architecture, mechanism, epsilon) chunks across several sessions between 2026-08-13 and 2026-08-14 after this execution environment was observed to kill long-running background processes at roughly the 30-40 minute mark; per-chunk seeds are content-keyed (`derive_child_seed` in `brset_dp_pipeline/privacy/perturbation.py`), so resuming across sessions is bit-for-bit equivalent to one uninterrupted run. |
| Track2 Full Composition Summary | `outputs/track2_perturbation_robustness/full/composition_summary.csv` | `scripts/run_track2_full.py` | Composed epsilon/delta/sensitivity for every full-grid configuration above. |
| Fairness Summary | `outputs/fairness/subgroup_metrics_summary.csv` | `scripts/run_fairness_analysis.py` | Full clinical metric set per subgroup, per scheme, for the initial (logistic-only, one-epsilon) fairness pass. |
| Fairness Gap Summary | `outputs/fairness/gap_summary.csv` | `scripts/run_fairness_analysis.py` | Equal-opportunity/demographic-parity/equalized-odds gaps, bootstrap CIs, and Holm-corrected p-values for the same initial pass. |
| Fairness Summary Expanded | `outputs/fairness/subgroup_metrics_summary_expanded.csv` | `scripts/run_fairness_analysis_expanded.py` | Same clinical metric set, expanded to both architectures and the full epsilon grid, using threshold-calibrated predictions for every DP configuration. |
| Fairness Gap Summary Expanded | `outputs/fairness/gap_summary_expanded.csv` | `scripts/run_fairness_analysis_expanded.py` | Same gap/CI/p-value statistics as the initial pass's gap summary, for the expanded configuration set. |

## Provenance chain for each file

Every file above traces to real BRSET data through exactly one path:

```
data/labels_brset.csv (raw, credentialed access)
  -> scripts/build_real_patient_table.py
     -> data/derived/real_patient_table.parquet (git-ignored, per-patient)
        -> scripts/run_track1_full.py            -> outputs/track1_formal_dp/{summary,nonprivate_summary,achieved_epsilon_summary}.csv
        -> scripts/run_track1_threshold_recalibrated.py -> outputs/track1_formal_dp/threshold_recalibrated_{summary,thresholds}.csv
        -> scripts/run_track2_reduced.py          -> outputs/track2_perturbation_robustness/{summary,composition_summary}.csv
        -> scripts/run_track2_full.py             -> outputs/track2_perturbation_robustness/full/{summary,composition_summary}.csv
        -> scripts/run_fairness_analysis.py       -> outputs/fairness/{subgroup_metrics_summary,gap_summary}.csv
        -> scripts/run_fairness_analysis_expanded.py -> outputs/fairness/{subgroup_metrics_summary,gap_summary}_expanded.csv
```

No file in this chain reads from `outputs/legacy_pre_methodology_v2/`
— `load_corrected_results()` raises `ValueError` if pointed there
(tested: `test_builder_refuses_to_read_legacy_output_path`).

## What this document does NOT cover

- **Raw per-patient predictions** (`data/derived/*/oof_predictions.csv`)
  are git-ignored and not distributed with this repository — the
  aggregate CSVs above are the full extent of what a reader outside
  this local environment can inspect. Anyone with credentialed BRSET
  access and this repository's code can regenerate the raw predictions
  exactly (`README.md` "Running the corrected pipeline").
- **Interpretive claims.** This document traces *numbers*, not
  *conclusions*. `manuscript/v2/build_manuscript_v2.py`'s Conclusion
  section deliberately does not synthesize interpretive prose from
  these numbers (`render_conclusion_section()`) — that remains a human
  authorship task, informed by but not generated from this trace.
