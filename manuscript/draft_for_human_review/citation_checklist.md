# Citation Checklist

Every `[CITATION NEEDED: ...]` marker in `manuscript_draft.md`, with a
suggested source type and search terms. **No reference has been
fabricated or auto-completed.** The human author must find, verify,
and add each real source before submission, then fill in the
Verification status column and populate `manuscript_draft.md`'s
References section (Sec 8) in the target journal's citation style.

| ID | Location (manuscript_draft.md) | Claim requiring support | Suggested source type | Possible search terms | Existing repository reference may support it? | Verification status |
|---|---|---|---|---|---|---|
| C1 | Abstract, Background; Introduction ¶1 | Privacy risks specific to retinal-imaging or ophthalmological ML datasets | Peer-reviewed privacy/security-in-health-ML review or primary study | "retinal image privacy machine learning"; "ophthalmology dataset re-identification risk"; "medical imaging membership inference" | No | PENDING |
| C2 | Abstract, Background; Introduction ¶3 | Foundational definition of differential privacy | Foundational DP text/paper | "Dwork differential privacy"; "Dwork Roth algorithmic foundations of differential privacy" | No | PENDING |
| C3 | Introduction ¶1 | Global burden / preventable-blindness statistics for diabetic retinopathy | Epidemiological report or review (e.g. IDF, WHO, IAPB) | "diabetic retinopathy global prevalence"; "IDF Diabetes Atlas retinopathy"; "preventable blindness diabetic retinopathy WHO" | No | PENDING |
| C4 | Introduction ¶1 | Representative prior work applying machine learning to DR screening (image-based or structured) | Peer-reviewed ML-for-DR-screening study or review | "diabetic retinopathy deep learning screening"; "automated DR grading machine learning review" | No | PENDING |
| C5 | Introduction ¶2 | Membership-inference / model-inversion risk in clinical or health ML models | Security/ML methods paper | "membership inference attack clinical model"; "model inversion health machine learning" | No | PENDING |
| C6 | Introduction ¶2; Abstract | Foundational DP-SGD mechanism (gradient clipping + noise injection) | Foundational DP-SGD paper | "Abadi deep learning with differential privacy"; "DP-SGD gradient clipping noise" | No | PENDING |
| C7 | Introduction ¶3; Discussion 4.5 | Evidence that DP-SGD training affects demographic subgroups unequally (disparate impact) | Peer-reviewed fairness/DP paper | "differential privacy disparate impact"; "DP-SGD fairness subgroup accuracy"; "unequal effects differentially private training" | No | PENDING |
| C8 | Introduction ¶4 | General reference on classifier calibration and decision thresholds under class imbalance | Methods/statistics reference | "classifier calibration imbalanced data"; "Steyerberg clinical prediction models calibration"; "decision threshold selection imbalanced classification" | No | PENDING |
| C9 | Introduction ¶5 | Intersectional fairness auditing in clinical or general machine learning | Fairness-in-ML paper | "intersectional fairness audit machine learning"; "Buolamwini Gebru gender shades"; "intersectional bias clinical prediction model" | No | PENDING |
| C10 | Methods 2.1 | BRSET dataset citation | Primary dataset paper (already identified, not yet formally verified for this checklist) | N/A — see next column | **Yes** — `docs/governance/data_access_and_ethics.md` and `README.md` already cite: Nakayama LF, Restrepo D, Matos J, Ribeiro LZ, Malerbi FK, Celi LA, Regatieri CS. "BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos." PLOS Digital Health. 2024. A WebFetch of the PhysioNet BRSET project page (2026-08-15/16, during this correction pass) additionally surfaced a candidate DOI, `10.1371/journal.pdig.0000454`, stated on that page as the paper's DOI — recorded here as a lead, **not independently cross-checked against the publisher (PLOS) or CrossRef**, so treat as unverified until the human author confirms it directly. | PENDING (author/venue/year plausible from existing repo reference; DOI is a fetched lead requiring independent confirmation; volume/issue/page range still unconfirmed) |
| C11 | Discussion 4.5 | Prior work reporting DP-SGD utility cost on clinical or health-adjacent tabular/structured data | Peer-reviewed DP-ML applied study | "differential privacy utility cost clinical tabular data"; "DP-SGD healthcare structured data accuracy" | No | PENDING |
| C12 | Discussion 4.5 | Prior work on DP's disparate impact across demographic subgroups (for cautious comparison with this study's finding) | Peer-reviewed fairness/DP paper | Same as C7 — likely the same source(s) can support both | No (see C7) | PENDING |

## Notes for the human author

- C7 and C12 likely draw on the same underlying literature — resolve
  together, cite consistently in both locations.
- C10 (BRSET) is the only entry with partial existing support in this
  repository. Confirm the full citation (volume, issue, page range,
  DOI) directly from the publisher or PhysioNet before use — do not
  carry forward only the title/author/year without checking.
- None of C1–C9, C11–C12 have been searched, retrieved, or verified by
  this process. Every one is a genuine gap, not a formality.
- After adding real references, re-run the claim-verification pass in
  `claim_verification_checklist.md` to confirm no citation was
  attached to a claim it does not actually support.
