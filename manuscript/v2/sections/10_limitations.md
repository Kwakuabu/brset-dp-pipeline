## Limitations

Carried forward verbatim from `docs/audit/remediation_plan.md` open
items — not resolved by this document, only disclosed:

1. **No real-data results exist yet.** Every methodological component
   described above is validated against synthetic fixtures only.
   Phase 8 (real-data run) is gated behind explicit authorisation.
2. **Missing-value handling is undefined.** A real-data smoke check
   found that approximately 34% of patients (8,524 → 5,649) have at
   least one missing value among the 14 primary features (most likely
   `optic_disc_int` after `'bv'`-to-NaN recoding); `patient_table.py`
   performs no imputation. Phase 8 needs an explicit, documented
   strategy before this proportion of patients can be included or
   excluded.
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
