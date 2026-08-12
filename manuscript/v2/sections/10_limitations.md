## Limitations

Carried forward verbatim from `docs/audit/remediation_plan.md` open
items — not resolved by this document, only disclosed:

1. **Phase 8 results are an initial, narrow pass, not an exhaustive
   final analysis.** Track 1's full prespecified grid ran (both
   architectures, all epsilons, all seeds), and Track 2 ran a
   documented, reduced grid (compute-cost driven). The fairness
   analysis so far covers only the logistic architecture at two
   illustrative configurations, one noise seed, and a reduced
   bootstrap count. Extending fairness to the MLP architecture, more
   epsilon values, and Track 2, and running Track 2's full
   prespecified grid, remain to be done.
1a. **Default-threshold sensitivity collapses under DP-SGD in this
   class-imbalanced setting (~7.5% DR prevalence), a real and
   important observed finding, not a pipeline defect.** At the
   standard 0.5 classification threshold, Track 1's DP-SGD models show
   sensitivity ≈0 across essentially every tested epsilon (1.0-8.0),
   for both architectures, while ROC-AUC remains ≈0.85-0.90 —
   indicating the underlying probability ranking is retained but the
   default threshold makes the model non-functional as a screening
   tool. The non-private baseline is not immune either: sensitivity is
   also ≈0 for large low-prevalence subgroups (e.g. the NonDiabetic
   stratum, `outputs/fairness/subgroup_metrics_summary.csv`). This is
   precisely the scenario `brset_dp_pipeline/fairness/
   nested_threshold_runner.py` (Phase 6) was built to address; a
   threshold-recalibrated re-analysis is needed before drawing any
   sensitivity-disparity conclusion under DP-SGD specifically, and is
   not yet done for the Track 1 PyTorch models (the nested-threshold
   runner currently targets the sklearn-style `predict_proba`
   interface used by Track 2 and the non-private comparator).
2. **Missing-value handling: complete-case analysis.** An earlier
   ad-hoc smoke check incorrectly reported ~34% of patients missing a
   primary feature value; that was traced to a bug in the check script
   itself (it skipped `transformer.py`'s existing age-imputation step),
   not a real pipeline gap — the properly replicated pipeline shows 0
   missing values across all 14 primary features for all 8,524
   patients (`scripts/build_real_patient_table.py`). Complete-case
   filtering is still applied as a documented, disclosed default in
   case future feature additions introduce missingness.
3. **Image-quality field semantics are unverified.** The direction of
   BRSET's raw 1/2 codes for vessels/macula/focus/illumination/image
   field/artifacts/optic disc has not been independently checked
   against an authoritative BRSET data dictionary.
4. **`n_non_dr_diagnoses` concurrency caveat.** These 12 diagnosis
   codes are established via the same clinical grading session as the
   DR target, so they are concurrent- rather than prior-diagnosis
   information, despite containing no DR signal themselves.
5. **Track 1 does not implement model-release composition
   accounting.** No trained model weights are exported; if release
   were ever planned, composition across released models and any
   privacy cost of model/configuration selection would need explicit
   accounting not currently implemented.
6. **Track 1 uses `secure_mode=False`** (Opacus's non-cryptographic
   RNG), appropriate for research evaluation but not for a production
   deployment.
7. **Track 2 provides no complete formal local-DP proof** — it is
   presented as a noise-robustness sensitivity analysis, not a formal
   privacy guarantee, and uses basic (not RDP) composition.
8. **BRSET's full legal DUA text was not read clause-by-clause** as
   part of this remediation — only the PhysioNet listing's summary
   metadata was verified (`docs/governance/data_access_and_ethics.md`).
9. **Whether this analysis requires separate institutional review is
   not determined here** — see `docs/governance/
   data_access_and_ethics.md` Sec 4.
