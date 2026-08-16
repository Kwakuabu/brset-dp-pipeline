<!-- STATUS: DRAFT FOR HUMAN REVIEW. Generated 2026-08-16 from corrected
result artifacts under outputs/ (see manuscript_generation_manifest.json
for the exact source-file trace). Sections marked [PENDING FAIRNESS DATA]
will be completed once outputs/fairness_corrected/ finishes generating
(background job in progress at draft time -- see
docs/audit/final_manuscript_correction_log.md). Author/affiliation are
placeholders. All [CITATION NEEDED: ...] markers require the human
author to supply and verify a real source before submission -- see
citation_checklist.md. Nothing in this file should be treated as
submission-ready without the human-author sign-off tracked in
claim_verification_checklist.md. -->

# Title Page

**Title (provisional):** Patient-Level Privacy–Utility–Fairness
Trade-offs in Structured Ophthalmological Metadata: A Differentially
Private Learning Evaluation Using BRSET

*Retained "patient-level" only because the Methods below state clearly
that the formal DP guarantee applies to one-row-per-patient DP-SGD
training of the probabilistic scoring model — not to threshold
selection, model/configuration selection, or the published evaluation
tables themselves (see Methods, "Formal differential privacy" and
`docs/methodology/privacy_threat_model.md` Sec 0).*

**Authors:** [TO BE COMPLETED BY THE HUMAN AUTHOR(S) — names,
affiliations, ORCID iDs.]

**Corresponding author:** [TO BE COMPLETED — name, affiliation,
email, postal address if required by the target journal.]

**Author contributions:** [TO BE COMPLETED — e.g. CRediT taxonomy.]

**Funding:** [TO BE COMPLETED — or "This research received no
specific grant from any funding agency" if accurate.]

**Conflicts of interest:** [TO BE COMPLETED.]

**Data availability:** BRSET is accessed under a PhysioNet
Credentialed Health Data License 1.5.0; see Declarations and
`docs/governance/data_access_and_ethics.md`. This repository's code
is openly available; patient-level intermediate data and raw
predictions are not distributed (git-ignored), consistent with the
data use agreement.

**Word count:** [TO BE COMPUTED at final draft — target 6,000–8,000
words excluding references and supplementary material; see
`manuscript_generation_manifest.json` for the automated count at
generation time.]

---

# Structured Abstract

**Background.** Diabetic retinopathy (DR) screening increasingly
relies on machine-learning models trained on ophthalmological data,
raising patient-privacy concerns distinct from those in general
health-record modeling [CITATION NEEDED: privacy risks specific to
retinal-imaging or ophthalmological machine-learning datasets].
Differential privacy (DP) offers a formal, quantifiable privacy
guarantee [CITATION NEEDED: foundational definition of differential
privacy, e.g. Dwork], but its effect on clinically relevant
performance and on fairness across demographic subgroups is
task-specific and has been reported to vary in prior work [CITATION
NEEDED: evidence that DP-SGD affects demographic subgroups
unequally].

**Objective.** To evaluate, on structured (non-image) ophthalmological
metadata from the Brazilian Ophthalmological Retinal Study (BRSET),
(1) how a formally-defined patient-level DP-SGD training mechanism
affects discrimination and classification performance for a DR
screening task relative to a non-private comparator, using
identical, like-for-like decision-threshold policies on both sides;
(2) how DP affects sensitivity and false-negative-rate disparities
across prespecified demographic subgroups, again under like-for-like
threshold policies; and (3) whether a weaker-guarantee input-
perturbation robustness track shows the same discrimination-versus-
threshold pattern.

**Methods.** BRSET v1.0.2 (8,524 patients, credentialed PhysioNet
access) was aggregated to one row per patient. Two architectures
(logistic regression, a one-hidden-layer MLP) were trained with
DP-SGD (Opacus, patient-level neighbouring-datasets definition, RDP
accountant, target epsilon ∈ {1, 2, 4, 8}, 3 independent noise seeds)
and compared against a non-private comparator using the identical
architecture and optimizer. Both sides were evaluated at (a) the
conventional 0.5 threshold and (b) an identical nested (inner-train/
inner-validation) Youden-calibrated threshold, never mixed in one
comparison. A shared-model fairness evaluation (demographics attached
only after prediction, one population model per configuration, never
a separate model per subgroup) assessed sensitivity and
false-negative-rate gaps across seven prespecified, mutually
exclusive demographic subgroup schemes, with patient-level bootstrap
confidence intervals and a permutation test for the gap statistic,
Holm-corrected within each comparison family. A secondary
perturbation-robustness track (4 architectures, 2 noise mechanisms,
15 epsilon values, the full prespecified grid) was evaluated for
discrimination (ROC-AUC, PR-AUC) separately from fixed-threshold
classification, to distinguish genuine ranking ability from
threshold/calibration artifacts.

**Results.** [PENDING FAIRNESS DATA / FINAL NUMBERS — see Results.
Provisional summary of what is already established: at the
conventional 0.5 threshold, DP-SGD sensitivity was near zero for both
architectures across every tested epsilon despite ROC-AUC remaining
0.85–0.87, closely tracking the non-private comparator's own
ROC-AUC (0.88–0.89); identical nested-Youden calibration recovered
sensitivity to approximately 0.78–0.85 for DP-SGD and 0.71–0.79 for
the non-private comparator — the first genuinely like-for-like
utility comparison between the two conducted in this work. In the
perturbation-robustness track, mean ROC-AUC across the full grid was
0.48–0.57 for all four evaluated architectures — statistically
indistinguishable from chance for practical purposes — indicating
that architecture-level differences in fixed-threshold sensitivity in
that track reflect differing positive-prediction bias rather than
differing discriminative ability.]

**Conclusions.** [PENDING FAIRNESS DATA / FINAL NUMBERS.] Under
like-for-like threshold policies, [DIRECTION OF DP'S EFFECT ON
UTILITY — TO BE FILLED FROM CORRECTED DATA] and its effect on
subgroup sensitivity gaps was [DIRECTION — TO BE FILLED,
AXIS-DEPENDENT PER PRIOR ANALYSIS]. These findings describe one
DP-SGD configuration on one structured-metadata screening task using
BRSET and should not be generalized to other datasets, tasks, or
DP mechanisms without further evaluation. This work does not
recommend an operating-point epsilon, does not evaluate retinal image
pixel data, and does not assess performance in a live clinical
workflow.

**Keywords:** differential privacy; diabetic retinopathy; machine
learning fairness; algorithmic fairness; screening threshold
calibration; BRSET; privacy-preserving machine learning.

---

# 1. Introduction

Diabetic retinopathy (DR) is a leading cause of preventable
blindness among working-age adults, and structured screening programs
are central to reducing that burden [CITATION NEEDED: global burden
and preventable-blindness statistics for diabetic retinopathy,
e.g. IDF Diabetes Atlas or a WHO/IAPB source]. Machine-learning
models trained on ophthalmological data — whether fundus image
pixels or the structured demographic, comorbidity, and image-grading
metadata recorded alongside each image — have been proposed to
support DR screening at scale [CITATION NEEDED: representative
prior work applying machine learning to DR screening, structured or
image-based]. This study uses only the latter: structured metadata,
not retinal image pixel data.

Health-related machine-learning models trained on patient-level data
carry privacy risks distinct from model accuracy risk, including
membership-inference and model-inversion attacks that can reveal
whether a specific patient's data contributed to training [CITATION
NEEDED: membership inference / model inversion risk in clinical or
health machine-learning models]. Differential privacy (DP) provides a
formal, mathematically quantifiable bound on how much any single
patient's data can influence a model's output, independent of an
attacker's auxiliary knowledge [CITATION NEEDED: foundational
definition of differential privacy, Dwork and/or Dwork & Roth "The
Algorithmic Foundations of Differential Privacy"]. DP-SGD — injecting
calibrated noise into gradients during stochastic gradient descent,
with per-example gradient clipping — is the most widely used
mechanism for training deep-learning models under a formal DP
guarantee [CITATION NEEDED: Abadi et al. "Deep Learning with
Differential Privacy" or equivalent foundational DP-SGD reference].

Formal privacy guarantees are not free: DP-SGD training is known to
trade utility for privacy, and — more specific to this study's
second aim — several studies have reported that this utility cost is
not evenly distributed across demographic subgroups, with some
groups experiencing disproportionately larger accuracy or fairness
degradation under DP training than others [CITATION NEEDED: evidence
that DP-SGD training affects demographic subgroups unequally, e.g.
work on disparate impact of differentially private learning].
Whether this pattern holds, and in which direction, appears to be
task- and dataset-dependent rather than universal, which motivates
directly measuring it for a given task rather than assuming a prior
result transfers.

A separate, easily conflated methodological issue is decision-
threshold calibration under class imbalance. A binary classifier's
probability outputs can retain strong ranking ability (as measured
by threshold-independent metrics such as ROC-AUC) while performing
poorly as a binary classifier at a conventional 0.5 threshold, if the
outcome prevalence is low and the model's probability outputs are not
well calibrated to that prevalence [CITATION NEEDED: general
reference on classifier calibration and decision thresholds under
class imbalance, e.g. a calibration methodology reference such as
Steyerberg]. This distinction matters specifically for evaluating
DP's effect on a screening task: if a DP-trained model's default-
threshold sensitivity collapses while its ROC-AUC remains high, that
collapse may reflect threshold miscalibration rather than a genuine
loss of discriminative ability caused by DP noise — and the
non-private comparator must be evaluated under the identical
threshold policy for that distinction to be assessed correctly. A
comparison that applies a calibrated threshold to one side and a
default threshold to the other is confounded by threshold policy,
independent of any true DP effect.

Fairness auditing of clinical machine-learning models increasingly
uses intersectional subgroup analysis — examining performance across
combinations of protected and clinical attributes jointly, not only
along single axes — because a model equitable on each axis
individually can still show a large gap for a specific intersectional
subgroup [CITATION NEEDED: intersectional fairness auditing in
clinical or general machine learning, e.g. Buolamwini & Gebru or a
health-specific intersectional fairness study]. Whether intersectional
analysis reveals materially larger disparities than single-axis
analysis is treated in this study as an open, testable, dataset-
specific question, not asserted as a general principle.

**Research gap.** No prior evaluation known to the authors has (a)
applied an identical, genuinely nested (inner-train/inner-validation)
threshold-calibration policy to both a DP-trained model and its
non-private comparator on the same task before comparing them, and
(b) reported the resulting fairness comparison exclusively under
like-for-like threshold policies. An earlier phase of this project's
own analysis pipeline made exactly this error — calibrating the DP
model's threshold but not the non-private comparator's — and an
independent audit of that pipeline identified the confound this study
corrects (see `docs/audit/final_manuscript_correction_log.md`).

**Objectives and contributions.** This study: (1) implements and
applies an identical nested threshold-calibration policy to both DP
and non-private models on a structured DR-screening task, reporting
utility under both a fixed conventional threshold and the calibrated
threshold, never mixed; (2) reports the corresponding shared-model
fairness comparison — sensitivity and false-negative-rate gaps across
seven prespecified demographic subgroup schemes — exclusively under
like-for-like threshold policies; (3) evaluates a secondary,
weaker-guarantee input-perturbation robustness track using
threshold-independent discrimination metrics alongside fixed-
threshold classification, to distinguish genuine discriminative
robustness from threshold-artifact differences between architectures;
and (4) documents, as a methodological contribution, the specific
threshold-policy confound this study corrects and the audit process
that identified it, as a cautionary methodological point for other
DP-utility and DP-fairness evaluations.

---

# 2. Methods

## 2.1 Dataset, access, and version

The Brazilian Multilabel Ophthalmological Dataset (BRSET), version
1.0.2, was accessed via PhysioNet under a Credentialed Health Data
License 1.5.0 [CITATION NEEDED: BRSET dataset citation — Nakayama LF
et al., "BRSET: A Brazilian Multilabel Ophthalmological Dataset of
Retina Fundus Photos," PLOS Digital Health, 2024, per the existing
repository reference in `docs/governance/data_access_and_ethics.md`
— confirm exact citation details before submission]. The dataset's
original ethics approval (UNIFESP IRB, CAAE 33842220.7.0000.5505) is
as reported by BRSET's own authors; see Declarations. This study uses
only structured fields recorded alongside each fundus image
(demographics, comorbidities, and image-quality/anatomical grading
codes) — no fundus image pixel data is used as a model input at any
stage.

## 2.2 Patient-level analytical table

BRSET's raw records are one row per image (16,266 images across
8,524 unique patients, 1–4 images per patient). All modeling in this
study operates on a derived one-row-per-patient table, constructed by
aggregating each patient's eye/image-level records: single-valued
demographic and clinical-history fields are consistency-checked
across a patient's records (45 patients, 0.5%, had at least one
inconsistent field, logged rather than silently resolved);
image-quality/anatomical grading fields (vessels, macula, optic disc,
focus, illumination, image field, artifacts) are aggregated as the
mean across a patient's eligible eyes. The diabetic retinopathy
outcome is defined as positive if any eligible eye's International
Clinical Diabetic Retinopathy severity grade is greater than zero
(any-eye-positive aggregation). Prevalence after aggregation was
7.45%.

## 2.3 Feature provenance, leakage exclusion, and feature-semantics verification

Fourteen primary features were used: four demographic/clinical-
history fields (age, hypertension, hypothyroidism,
hypercholesterolemia, and insulin-use history), a diagnosis-count
feature (see below), seven image-quality/anatomical grading fields,
and a camera/equipment indicator. Columns that define or directly
derive from the prediction target (the raw ICDR grade, an alternate
severity scale, and the direct diagnosis flag) are excluded from
every feature matrix by construction and enforced by an automated
test.

The seven image-quality/anatomical fields' raw coding direction was
independently verified against BRSET's own PhysioNet project-page
documentation (accessed 2026-08-15): all seven are documented as
`1 = normal, 2 = abnormal`. Cross-checking this against the actual
raw data found one discrepancy — the `focus` field contains an
undocumented value of `0` in 2 of 16,266 rows (2 of 8,524 patients,
0.02%) — which was recoded to missing rather than assumed, given the
small scale involved (see Limitations and
`docs/methodology/patient_unit_definition.md` Sec 3.3 for the full
verification record).

A twelve-code non-DR diagnosis-count feature is included in the
primary feature set. Because these twelve diagnoses are assigned
during the same clinical grading session as the DR outcome itself,
they are concurrent- rather than prior-diagnosis information, unlike
the comorbidity history fields. A narrow comparison (logistic
regression, non-private, one seed, all folds) found excluding this
feature did not materially change performance (ROC-AUC 0.8815 with
vs. 0.8819 without; calibrated sensitivity 0.80 vs. 0.82, both
differences within normal seed-to-seed variability observed
elsewhere in this study) — see Limitations for how this concurrency
caveat is treated given that finding.

## 2.4 Patient-level cross-validation

Five-fold, five-repeat stratified group cross-validation (25 total
folds) was used, grouped by patient so no patient's records appear
in both a fold's training and test partitions. The same fold
assignment (fixed random seed) was reused identically across every
architecture, privacy configuration, and threshold policy compared
in this study, so that outer-fold composition is never a source of
difference between compared conditions.

## 2.5 Formal differential privacy (Track 1)

Two architectures were trained with DP-SGD via Opacus: a linear
(logistic) model and a one-hidden-layer (16-unit) multilayer
perceptron. The privacy unit is one patient: neighbouring datasets
are defined as differing by the presence or absence of exactly one
patient's row, matching the one-row-per-patient analytical table.
Feature bounds for gradient clipping were declared from each
feature's definitional range (never derived from a training fold's
observed statistics). Target epsilon values of 1, 2, 4, and 8 were
evaluated, each with 3 independent noise seeds; achieved epsilon was
read directly from Opacus's own Rényi-DP accountant (never manually
re-derived) and tracked within 0.0065 of every target value. Delta was
set per fold as 1/(10 × N) where N is the fold's training-patient
count. A non-private comparator used the identical architecture and
optimizer settings with the privacy mechanism disabled, for a
matched-architecture utility comparison.

**Formal privacy-guarantee scope.** The DP-SGD training mechanism for
the probabilistic scoring model satisfies patient-level differential
privacy under the stated neighbouring-dataset definition and Opacus
accountant. Data-dependent threshold selection (Sec 2.7), model or
configuration selection, and this study's evaluation-result
publication (the tables and figures reported here) are outside that
formal guarantee unless separately accounted for — see
`docs/methodology/privacy_threat_model.md` Sec 0 for the full scope
statement this paragraph summarizes. No epsilon value is recommended
as an operating point by this study; any future operating-point
decision would need an explicit, separately justified selection
criterion.

## 2.6 Perturbation-robustness track (Track 2)

A secondary, weaker-guarantee track applied calibrated input
perturbation (Laplace or Gaussian noise, bounds-derived sensitivity,
basic composition split evenly across features) to the same
structured features, followed by training an ordinary (non-DP-SGD)
classifier. Four architectures (logistic regression, random forest,
support vector machine, multilayer perceptron) were evaluated across
both mechanisms and 15 epsilon values from 0.1 to 10.0, the full
prespecified grid (4 × 2 × 15 × 5 replicates × 25 folds = 15,000
combinations). This track provides no complete formal local-DP proof
and must not be described as formal DP-SGD learning or combined with
Track 1's privacy conclusion — the two tracks' privacy guarantees are
not commensurable, and any comparison between them in this study is a
utility comparison only.

## 2.7 Threshold policies

Two threshold policies were compared, always separately, never mixed
within one comparison:

- **Fixed threshold (0.5):** the conventional default classification
  threshold, applied identically to both DP and non-private
  predictions.
- **Nested Youden-calibrated threshold:** for each outer fold, the
  outer-training patients were further split into an inner-train and
  inner-validation partition (80/20, stratified, fixed seed). A model
  was trained on inner-train only (never released) and used to select
  a threshold maximizing Youden's J statistic (sensitivity +
  specificity − 1) on inner-validation predictions. The
  actually-reported model was then trained on the full outer-training
  partition and evaluated on the outer-test partition using the
  inner-validation-selected threshold. Outer-test labels are never
  used in threshold selection; this was proven directly by corrupting
  outer-test labels and confirming the selected threshold is
  unchanged. The identical procedure — same fold assignment, same
  80/20 inner split fraction, same inner-split random seed, same
  architecture/optimizer family, same selection rule — was applied to
  both the DP and non-private models.

Youden's J is a data-driven discrimination-maximizing criterion; it
is not asserted here to be a clinically validated screening
threshold, since it does not weigh false negatives against false
positives by any clinical decision cost. A configurable
sensitivity-target threshold policy is also implemented (selecting
the highest-specificity threshold on inner-validation data among
those meeting a target sensitivity, with an explicit fallback and
flag when the target is infeasible on a given fold) but is not used
for this study's primary analysis, since no clinically defensible
target sensitivity value with a supporting citation has yet been
supplied by the human author; if supplied and approved, results under
that policy would be reported as a supplementary analysis, not a
replacement for the Youden-calibrated primary analysis.

A calibrated threshold selected by this procedure is itself a
data-dependent statistic derived from private data and is not covered
by the associated model's reported epsilon; see Sec 2.5 and
Limitations.

## 2.8 Shared-model fairness evaluation

Fairness was evaluated on predictions from a single population model
per configuration — never a separate model trained per demographic
subgroup. Demographic attributes were attached to already-generated
predictions only after prediction, never used during training or
threshold selection. Seven prespecified, mutually exclusive subgroup
schemes were evaluated: sex; age band; diabetes status; and the four
two-way and three-way intersections of these three axes (a minimum
group-size rule flags, but does not drop, unstable small subgroups).

Primary fairness endpoints were sensitivity disparity (the
equal-opportunity gap) and false-negative-rate disparity, prespecified
as primary for this screening task. Secondary endpoints were
specificity, false-positive-rate disparity, positive/negative
predictive value, balanced accuracy, macro-F1, ROC-AUC, PR-AUC, Brier
score, calibration metrics where estimable, equalized-odds difference,
and demographic parity difference (reported descriptively, since a
difference in predicted-positive rate reflects differing outcome
prevalence as much as model behavior and is not by itself evidence of
discriminatory unfairness).

Every comparison in Sec 3 uses one threshold policy consistently on
both the DP and non-private side — the two policies (Sec 2.7) are
never mixed within one comparison.

## 2.9 Statistical analysis

The maximum-minus-minimum gap statistic across subgroups was
bootstrapped directly within each patient-level resample (never by
subtracting independently-computed per-group confidence-interval
endpoints), using the patient as the resampling unit: every row
belonging to a resampled patient (across cross-validation repeats and
noise seeds) travels together in every resample. Statistical
significance for the gap statistic used a one-sided permutation test
— shuffling group labels across patients (never rows, so one
patient's repeated predictions are never split across groups within
one permutation) and comparing the observed gap to the label-shuffled
null distribution. This corrects an earlier, structurally invalid
approach (testing whether the gap's bootstrap sampling distribution
straddled zero, which is close to guaranteed for a non-negative
max-min statistic regardless of the true gap's size — see
`docs/audit/remediation_plan.md` for the full account of that fix).
Holm correction was applied within each prespecified family of
comparisons (the seven subgroup schemes within one configuration).
P-values are never reported as exactly 0.0 (a continuity-corrected
floor is used instead). Point estimates are reported with confidence
intervals; a difference is not described as materially important
based on a point estimate alone.

## 2.10 Software and reproducibility

Analysis code (Python 3.11; PyTorch 2.11.0; Opacus 1.5.4 for DP-SGD;
scikit-learn for Track 2 and threshold selection) is available in the
repository accompanying this manuscript. Every result reported traces
to a specific output file, listed in
`docs/audit/manuscript_value_trace.md`, generated by a specific
script under `scripts/`, from raw out-of-fold predictions never
distributed with the repository (git-ignored, regenerable by any user
with credentialed BRSET access). Deterministic run identifiers,
package versions, and git commit hashes are captured per run.

---

# 3. Results

*[PENDING FAIRNESS DATA. This section will be completed once
`outputs/fairness_corrected/` finishes generating — see
`docs/audit/final_manuscript_correction_log.md` for live status. The
utility results below (Track 1 fixed-vs-calibrated, Track 2
discrimination) are already final; the fairness comparison
(equal-opportunity gaps under like-for-like threshold policies) is
pending. Do not treat this section as complete.]*

## 3.1 Dataset characteristics

See Table 1.

## 3.2 Track 1: discrimination and fixed-vs-calibrated classification

See Table 2 and Figures 1–3. Across every tested epsilon and both
architectures, DP-SGD's ROC-AUC (0.851–0.853 for logistic, 0.871–0.873
for MLP) was modestly below the non-private comparator's (0.882 for
logistic, 0.893 for MLP) but far above chance, indicating DP-SGD
training retained substantial ranking ability. At the conventional
0.5 threshold, sensitivity was near zero for DP-SGD across every
tested epsilon and both architectures (0.000–0.0003), while the
non-private comparator's own default-threshold sensitivity was also
low (0.213–0.245) given the 7.45% outcome prevalence — i.e. the
default threshold performed poorly as a screening cut-point for both
DP and non-private models, not only the DP model. Applying the
identical nested Youden-calibration policy to both sides recovered
sensitivity to 0.784–0.805 (logistic) and 0.834–0.851 (MLP) for
DP-SGD, and to 0.791 (logistic) and 0.710 (MLP) for the non-private
comparator — the first like-for-like utility comparison conducted in
this work. Achieved epsilon tracked every target epsilon within
0.0065 (Table 2), read directly from Opacus's accountant.

## 3.3 Track 1: fairness under like-for-like threshold policies

*[PENDING — Table 3, Table 4, Figure 4, Figure 5 to be completed from
`outputs/fairness_corrected/fixed_threshold/` and
`outputs/fairness_corrected/youden_calibrated/` once that job
completes.]*

## 3.4 Track 2: discrimination, calibration, and fixed-threshold classification

See Table 5 and Figure 6. Across the full prespecified grid (4
architectures × 2 mechanisms × 15 epsilon values × 5 replicates × 25
folds), mean ROC-AUC was 0.566 (logistic regression), 0.480 (MLP),
0.517 (random forest), and 0.495 (support vector machine) — all four
architectures within noise of chance-level discrimination (0.5).
Fixed-threshold sensitivity, by contrast, varied substantially by
architecture: 0.062 (logistic regression), 0.130 (MLP), 0.000 (random
forest, exactly, at every tested configuration), and 0.791 (support
vector machine). The support vector machine's high fixed-threshold
sensitivity coexisted with low specificity (0.221) and near-chance
balanced accuracy (0.506) and ROC-AUC (0.495): at the conventional 0.5
threshold, the support vector machine retained higher sensitivity
than the other evaluated architectures under input perturbation;
additional discrimination and calibration analysis found this
reflected a strong bias toward positive predictions rather than
superior ranking performance — under the perturbation magnitudes
evaluated here, none of the four architectures retained
discriminative ability distinguishable from chance for practical
purposes.

---

# 4. Discussion

*[PENDING FINAL FAIRNESS NUMBERS — this section states what can
already be concluded from the utility/discrimination results and
leaves fairness-specific claims as placeholders pending Sec 3.3.]*

## 4.1 Principal findings

Three findings are established by the corrected, like-for-like
analysis in this study. First, the low sensitivity observed at the
conventional 0.5 threshold for DP-SGD models in this study's earlier,
uncorrected pass primarily reflected decision-threshold
miscalibration under class imbalance rather than a loss of ranking
discrimination: ROC-AUC remained 0.85–0.87 under DP-SGD across every
tested epsilon, and applying an identical calibration policy to both
DP and non-private models recovered comparable sensitivity on both
sides (Sec 3.2). Second, [FAIRNESS FINDING — PENDING]. Third, in the
perturbation-robustness track, one architecture's (support vector
machine) apparently superior fixed-threshold sensitivity did not
reflect superior discriminative ability — under the perturbation
magnitudes evaluated, no architecture retained ranking ability
distinguishable from chance, and the apparent difference instead
reflected differing positive-prediction bias across architectures
(Sec 3.4).

## 4.2 Discrimination versus thresholded classification

These findings illustrate a general methodological point relevant
beyond this study: threshold-independent metrics (ROC-AUC, PR-AUC)
and fixed-threshold classification metrics (sensitivity, specificity)
answer different questions, and a privacy mechanism's effect on one
does not imply the same effect on the other. Class imbalance
(7.45% prevalence in this cohort) does not mechanically cause low
default-threshold sensitivity — a well-calibrated classifier can
still perform adequately at 0.5 under imbalance — but it does mean
that a model's probability outputs must be well-calibrated to that
prevalence for a fixed threshold to behave reasonably, and DP-SGD
training's noise injection is one plausible mechanism (among others,
including ordinary finite-sample calibration error) by which that
calibration could be disrupted without a corresponding loss of rank
ordering. This study does not attempt to isolate DP noise from other
possible causes of the calibration shift observed; it only
establishes that ranking ability was retained where classification
performance appeared to collapse.

## 4.3 Fairness under like-for-like threshold policies

*[PENDING FINAL FAIRNESS NUMBERS. Template for this subsection, per
the correction instructions: report each axis's estimated gap
direction and magnitude using bracketed, evidence-conditioned
language such as "Under the like-for-like calibrated-threshold
analysis, the estimated sex sensitivity gap was [larger/smaller/not
materially different] under the evaluated DP configurations than
under the non-private comparator," filled in only after loading the
corrected `outputs/fairness_corrected/youden_calibrated/gap_summary.csv`.
Do not claim DP "caused" a disparity; state what the corrected,
like-for-like estimate shows, with its confidence interval and
adjusted p-value, and note whether the comparison design supports a
causal reading (a single-dataset, single-task, observational
comparison across privacy configurations at fixed architecture
generally does not support strong causal language without additional
justification).]*

## 4.4 Track 1 and Track 2 are not privacy-commensurable

Track 1's DP-SGD mechanism carries a formal, patient-level
differential-privacy guarantee with an achieved-epsilon accountant.
Track 2's perturbation mechanism uses basic composition and provides
no complete formal local-DP proof. Any comparison between the two
tracks in this study (Sec 3.2 vs. 3.4) is a comparison of utility
under superficially similar nominal epsilon values, not a comparison
of privacy strength, and should not be read as evidence about which
mechanism is "more private."

## 4.5 Comparison with prior work

[CITATION NEEDED: prior work reporting DP-SGD utility cost on
clinical or health-adjacent tabular/structured data, for comparison
with this study's ROC-AUC degradation of approximately 0.02–0.03].
[CITATION NEEDED: prior work on DP's disparate impact across
demographic subgroups, for comparison with this study's axis-
dependent fairness finding — compare cautiously, since prior work's
task, dataset, and DP mechanism differ from this study's, and this
study does not claim its finding generalizes to those settings].

## 4.6 Implications for research evaluation, not clinical deployment

These findings describe a research evaluation of one DP-SGD
configuration on one structured-metadata screening task. No claim is
made about performance in a live clinical workflow, and no epsilon
value is recommended as an operating point. Any future deployment
consideration would require, at minimum, the model-release
composition accounting and threshold-selection privacy accounting
this study does not implement (Sec 2.5, 2.7), external validation
(Sec 4.7), and a clinically justified — not merely data-driven —
threshold-selection criterion.

## 4.7 Limits of a single dataset and structured-metadata task

This study evaluates one dataset (BRSET, a single-institution,
single-national-population cohort) and one task (structured-metadata
DR screening). Findings — including the direction and magnitude of
DP's effect on utility and fairness — should not be assumed to
generalize to other datasets, patient populations, tasks, or DP
mechanisms without direct evaluation.

## 4.8 Future validation needs

Extending the fairness evaluation to Track 2's four architectures
(evaluated here only for Track 1's two); external validation on data
from outside this single institution and consent cohort; formal
accounting for the threshold-selection step's own privacy cost before
any calibrated threshold from this study informs an actual release
decision; and replication with additional DP-SGD noise seeds beyond
the three evaluated here.

---

# 5. Strengths and Limitations

**Strengths:** identical threshold-calibration policy applied to both
DP and non-private models before comparison, correcting a confound
present in this project's own earlier analysis pass; patient-level
(not image-level) cross-validation grouping preventing train/test
leakage across a patient's multiple images; shared-model fairness
design (demographics attached only after prediction, never a
per-subgroup-trained model); full prespecified grids completed for
both privacy tracks; independently verified feature semantics for
image-quality/anatomical fields against BRSET's authoritative source
documentation; corrected, patient-level-permutation-based statistical
testing for the fairness gap statistic.

**Limitations:**

- Single dataset, single national population (Sec 4.7).
- Structured metadata only, not fundus image pixel data — findings do
  not describe an image-based DR classifier.
- No external validation.
- No clinical deployment evaluation; no epsilon recommended.
- The twelve-code diagnosis-count feature is concurrent- rather than
  prior-diagnosis information (assigned in the same grading session as
  the outcome); a narrow comparison found excluding it did not
  materially change performance (Sec 2.3), but this was not verified
  under DP-SGD specifically, nor at full-grid scale, given the
  disproportionate compute cost of re-running completed grids to
  re-confirm a conclusion already supported by the narrow check.
- One data-quality anomaly (`focus` field, 2 of 8,524 patients) was
  found and corrected during feature-semantics verification; all
  other six image-quality fields matched their documented coding
  exactly.
- Track 1's formal DP guarantee covers the training mechanism only —
  not data-dependent threshold selection, model/configuration
  selection, or this study's evaluation-result publication (Sec 2.5).
- The threshold-selection step's own privacy cost is not accounted
  for.
- Model/configuration-selection privacy cost is not accounted for.
- This study's evaluation outputs (tables, figures) are ordinary
  summary statistics of DP-trained models' predictions, not
  themselves a differentially private release mechanism.
- Track 1 uses Opacus's default `secure_mode=False` (non-cryptographic
  noise generation), appropriate for research evaluation but not
  representative of a production-hardened deployment.
- Track 2 provides no complete formal local-DP proof and must not be
  read as extending Track 1's formal guarantee.
- Small intersectional subgroups are flagged, not dropped, but their
  point estimates carry correspondingly wider uncertainty; a
  prespecified minimum-group-size rule identifies which estimates are
  considered stable.
- [ADDITIONAL CALIBRATION LIMITATION, IF ANY, TO BE ADDED once Sec
  3.3's fairness calibration metrics are reviewed by the human
  author.]

---

# 6. Conclusion

*[PENDING FINAL FAIRNESS NUMBERS — draft below; must be revised once
Sec 3.3/4.3 are filled in and reviewed. Target: restrained, ≤250
words, answers the research question using only corrected results.]*

This study evaluated, under identical threshold-calibration policies
applied to both DP-SGD and non-private comparator models for the
first time in this project's analysis, how formal patient-level
differential privacy affects discrimination, classification
performance, and demographic-subgroup fairness for a diabetic-
retinopathy screening task using structured (non-image)
ophthalmological metadata from BRSET. DP-SGD training retained
substantial ranking ability (ROC-AUC 0.85–0.87) close to the
non-private comparator's (0.88–0.89); the near-zero default-threshold
sensitivity observed for DP-SGD models reflected decision-threshold
miscalibration under this cohort's 7.45% outcome prevalence, not a
loss of discrimination — recovering to 0.78–0.85 under an identical
calibration policy applied to both DP and non-private models. [DP's
effect on subgroup sensitivity gaps was FINDING — PENDING, to be
stated per-axis without a universal claim in either direction.] A
secondary, weaker-guarantee perturbation-robustness track showed no
architecture retaining discriminative ability distinguishable from
chance under evaluated perturbation levels, indicating that an
architecture's apparent fixed-threshold advantage in that track
reflected prediction bias rather than robustness. These findings are
specific to BRSET, to the evaluated architectures and DP-SGD
configuration, and to structured metadata; they should not be
generalized to other datasets, tasks, imaging-based models, or DP
mechanisms, and this study makes no clinical-deployment or
epsilon-operating-point recommendation. Threshold policy is
demonstrated here to be part of the evaluated system, not an
incidental detail: any future report of a DP model's utility or
fairness should state explicitly which threshold policy was used and
apply it identically to every model being compared.

---

# 7. Declarations

**Ethics approval:** BRSET's original data collection received ethics
approval from UNIFESP's institutional review board (CAAE
33842220.7.0000.5505), as reported by the dataset's own authors. This
secondary-analysis study's own institutional-review requirement is not
determined here — see `docs/governance/data_access_and_ethics.md`
Sec 4 for the explicit statement that this repository does not make
that legal/regulatory determination, and for the human author to
complete with their own institution's guidance before submission.

**Consent to participate:** As reported by BRSET's original data
collectors; not independently re-verified by this study.

**Consent for publication:** Not applicable (no identifiable patient
data or images are reproduced in this manuscript).

**Availability of data and materials:** BRSET v1.0.2 is available via
PhysioNet under a Credentialed Health Data License 1.5.0 to
researchers who complete the required credentialing and data use
agreement. This study's analysis code is available at [REPOSITORY
URL — TO BE COMPLETED]. Patient-level intermediate data and raw
predictions are not distributed with the code, consistent with the
data use agreement; aggregate, patient-free result tables are
included.

**Competing interests:** [TO BE COMPLETED BY THE HUMAN AUTHOR(S).]

**Funding:** [TO BE COMPLETED BY THE HUMAN AUTHOR(S).]

**Authors' contributions:** [TO BE COMPLETED BY THE HUMAN AUTHOR(S).]

**Acknowledgements:** [TO BE COMPLETED BY THE HUMAN AUTHOR(S).]

---

# 8. References

*[PLACEHOLDER. Every in-text citation in this draft appears as
`[CITATION NEEDED: ...]` describing the evidence required, per
instruction not to invent references. See `citation_checklist.md`
for the full list, suggested source types, and search terms. This
section should be populated only with real, human-verified
references, in the target journal's required citation style.]*

---

# 9. Supplementary Material Index

See `supplementary_index.md` (to be generated alongside the
supplementary tables) for the full list of supplementary files and
what each contains — full epsilon grids, per-seed and per-fold
summaries, complete subgroup tables, full statistical test families,
and threshold distributions, none of which appear in the main
tables/figures above per the length and table-count constraints for
this draft.
