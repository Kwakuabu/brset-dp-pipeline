## Limitations

Carried forward verbatim from `docs/audit/remediation_plan.md` open
items — not resolved by this document, only disclosed:

1. **Track 2's full prespecified grid has not been run** (~6.5h,
   SVM-dominated) — a deliberate, documented choice rather than an
   oversight; the reduced grid actually run (`scripts/
   run_track2_reduced.py`) stands as the secondary track's result.
   Track 1 and the fairness analysis, by contrast, now cover both
   architectures and the full epsilon grid (item 1a below).
1a. **Default-threshold sensitivity collapses under DP-SGD in this
   class-imbalanced setting (~7.5% DR prevalence) — a real finding,
   since resolved by threshold recalibration, not left unaddressed.**
   At the standard 0.5 classification threshold, Track 1's DP-SGD
   models showed sensitivity ≈0 across essentially every tested
   epsilon, for both architectures, while ROC-AUC remained ≈0.85-0.90.
   `brset_dp_pipeline/privacy/dpsgd_nested_threshold.py` extends
   Phase 6's inner-train/inner-validation threshold-calibration
   discipline to the Track 1 DP-SGD models specifically (proven
   test-fold-independent the same way the sklearn version was);
   re-running Track 1 with a calibrated threshold recovers sensitivity
   to 0.81-0.85 across every epsilon, both architectures (`outputs/
   track1_formal_dp/threshold_recalibrated_summary.csv`), confirming
   the collapse was a threshold artifact, not a failure of the
   DP-SGD models to learn a useful discriminator. The expanded
   fairness analysis (`outputs/fairness/gap_summary_expanded.csv`)
   uses these calibrated predictions throughout.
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
   accounting not currently implemented. **This extends explicitly to
   the calibrated threshold itself (item 1a):** the threshold is a
   data-dependent statistic derived from a DP-trained inner model's
   scores, and if released alongside a model its own privacy cost is
   not accounted for here.
5a. **DP's effect on subgroup fairness gaps is heterogeneous and
   non-monotonic across demographic axes for this task/model/
   mechanism — not a single directional finding.** Relative to the
   non-private baseline, the sex sensitivity gap *increases* under DP
   (~0.001 → ~0.07-0.09, stable across epsilon, both architectures)
   while the diabetes-status gap *decreases substantially* (~0.33-0.35
   → ~0.02-0.07); age_band increases moderately; the three-way
   intersection gap stays large throughout (`outputs/fairness/
   gap_summary_expanded.csv`). This should not be summarized as either
   "DP worsens fairness" or "DP improves fairness" without specifying
   which axis.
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
