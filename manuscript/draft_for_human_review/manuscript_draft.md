<!-- STATUS: DRAFT FOR HUMAN REVIEW. Generated 2026-08-16 from corrected
result artifacts under outputs/ (see manuscript_generation_manifest.json
for the exact source-file trace). All content, including the fairness
comparison (Sec 3.3/4.3), is filled in as of this version -- Part B's
background fairness job completed and outputs/fairness_corrected/ is
final. Author/affiliation are still placeholders. All
[CITATION NEEDED: ...] markers require the human author to supply and
verify a real source before submission -- see citation_checklist.md.
Nothing in this file should be treated as submission-ready without the
human-author sign-off tracked in claim_verification_checklist.md,
which still has open rows requiring review (see that file's
"Outstanding action" section). -->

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

**Word count:** 6037 (main text, Sections 1-6: Introduction through Conclusion; excludes Title Page, Structured Abstract, Declarations, References, tables, figures, and Supplementary Material Index; computed by scripts/generate_manuscript_manifest.py directly from this file, not hand-counted)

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

**Results.** At the conventional 0.5 threshold, DP-SGD sensitivity was
near zero for both architectures across every tested epsilon despite
ROC-AUC remaining 0.85–0.87, closely tracking the non-private
comparator's own ROC-AUC (0.88–0.89); identical nested-Youden
calibration recovered sensitivity to approximately 0.78–0.85 for
DP-SGD and 0.71–0.79 for the non-private comparator — the first
genuinely like-for-like utility comparison conducted in this work.
Under that identical calibrated-threshold policy, the corrected
fairness comparison found: the sex sensitivity gap was not materially
different between DP and the non-private comparator (non-private
0.083–0.086, DP 0.064–0.076 across epsilons; overlapping 95%
confidence intervals) — reversing an earlier, threshold-confounded
analysis that had reported a substantially larger DP-associated sex
gap; the age-band gap was consistently somewhat larger under DP than
non-private across every tested epsilon and both architectures
(non-private 0.158–0.203, DP 0.171–0.230), the one axis with a
statistically robust gap (Holm-adjusted p=0.023) in every condition
tested; and the diabetes-status gap was small and not statistically
distinguishable from no gap under either condition (non-private
0.012–0.026, DP 0.025–0.061, Holm-adjusted p≥0.25 throughout). The
three-way sex×age×diabetes intersectional gap remained the largest
observed anywhere in this analysis under every condition (0.42–0.54),
with the same best- and worst-performing subgroup identities regardless
of privacy configuration. In the perturbation-robustness track, mean
ROC-AUC across the full grid was 0.48–0.57 for all four evaluated
architectures — indistinguishable from chance for practical purposes —
indicating that architecture-level differences in fixed-threshold
sensitivity in that track reflect differing positive-prediction bias
rather than differing discriminative ability.

**Conclusions.** Under like-for-like threshold policies, DP-SGD
retained utility close to the non-private comparator, and its effect
on subgroup sensitivity gaps was axis-dependent rather than uniform:
no clearly established effect on the sex or diabetes-status gaps once
both sides were properly calibrated, and a modest, consistent increase
in the age-band gap. These findings describe one DP-SGD configuration
on one structured-metadata screening task using BRSET and should not
be generalized to other datasets, tasks, or DP mechanisms without
further evaluation. This work does not recommend an operating-point
epsilon, does not evaluate retinal image pixel data, and does not
assess performance in a live clinical workflow.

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

## 3.1 Dataset characteristics

See Table 1.

**Table 1. Dataset characteristics.** Population: all BRSET v1.0.2
patients with at least one eligible eye-level record; not track- or
threshold-specific.

| Characteristic                                    |      Value |
|:--------------------------------------------------|-----------:|
| Total images (raw CSV)                            | 16266      |
| Unique patients (raw)                             |  8524      |
| Patients after complete-case filter               |  8524      |
| Patients dropped (missing feature values)         |     0      |
| DR positive prevalence (post-filter)              |     0.0745 |
| Patients with inconsistent eye-level demographics |    45      |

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

The Youden-calibrated threshold's sensitivity gain came at a
specificity cost, visible directly in Table 2: specificity fell from
0.996-1.000 at the fixed threshold to 0.754-0.861 under calibration,
for DP and non-private models alike. This is an expected consequence
of moving the operating point along the same ROC curve toward a
higher-sensitivity region, not a change in the underlying model - the
two threshold policies describe different, valid classification
objectives rather than a difference in model quality. PR-AUC, which
is more sensitive than ROC-AUC to performance in a low-prevalence
setting, showed the same modest DP-associated degradation as ROC-AUC
(0.432-0.436 vs. 0.479 for logistic regression; 0.451-0.453 vs. 0.526
for MLP, DP vs. non-private respectively), consistent with DP-SGD's
utility cost being concentrated in discrimination broadly rather than
being an artifact specific to one threshold-independent metric.

**Table 2. Track 1 utility.** Population: 8,524 BRSET patients, 25
patient-level cross-validation folds, predictions pooled across 3
independent noise seeds. Track 1 (formal DP-SGD) and its non-private
comparator, both architectures, both threshold policies (rows
labelled).

| Architecture        | Config      | Achieved epsilon   | Threshold policy   |   ROC-AUC |   PR-AUC |   Brier |   Sensitivity |   Specificity |
|:--------------------|:------------|:-------------------|:-------------------|----------:|---------:|--------:|--------------:|--------------:|
| Logistic Regression | Non-private | --                 | Fixed (0.5)        |     0.882 |    0.479 |   0.051 |         0.213 |         0.997 |
| Logistic Regression | Non-private | --                 | Youden-calibrated  |     0.882 |    0.479 |   0.051 |         0.791 |         0.821 |
| Logistic Regression | eps=1       | 0.9984             | Fixed (0.5)        |     0.851 |    0.432 |   0.063 |         0     |         1     |
| Logistic Regression | eps=1       | 0.9984             | Youden-calibrated  |     0.851 |    0.432 |   0.063 |         0.784 |         0.805 |
| Logistic Regression | eps=2       | 1.9947             | Fixed (0.5)        |     0.852 |    0.434 |   0.063 |         0     |         1     |
| Logistic Regression | eps=2       | 1.9947             | Youden-calibrated  |     0.852 |    0.434 |   0.063 |         0.799 |         0.799 |
| Logistic Regression | eps=4       | 3.9955             | Fixed (0.5)        |     0.853 |    0.435 |   0.063 |         0     |         1     |
| Logistic Regression | eps=4       | 3.9955             | Youden-calibrated  |     0.853 |    0.435 |   0.063 |         0.801 |         0.799 |
| Logistic Regression | eps=8       | 7.9936             | Fixed (0.5)        |     0.853 |    0.436 |   0.063 |         0     |         1     |
| Logistic Regression | eps=8       | 7.9936             | Youden-calibrated  |     0.853 |    0.436 |   0.063 |         0.805 |         0.799 |
| MLP                 | Non-private | --                 | Fixed (0.5)        |     0.893 |    0.526 |   0.049 |         0.232 |         0.996 |
| MLP                 | Non-private | --                 | Youden-calibrated  |     0.893 |    0.526 |   0.049 |         0.71  |         0.861 |
| MLP                 | eps=1       | 0.9984             | Fixed (0.5)        |     0.871 |    0.451 |   0.065 |         0     |         1     |
| MLP                 | eps=1       | 0.9984             | Youden-calibrated  |     0.871 |    0.451 |   0.065 |         0.851 |         0.754 |
| MLP                 | eps=2       | 1.9947             | Fixed (0.5)        |     0.872 |    0.452 |   0.065 |         0     |         1     |
| MLP                 | eps=2       | 1.9947             | Youden-calibrated  |     0.872 |    0.452 |   0.065 |         0.85  |         0.768 |
| MLP                 | eps=4       | 3.9955             | Fixed (0.5)        |     0.872 |    0.453 |   0.065 |         0     |         1     |
| MLP                 | eps=4       | 3.9955             | Youden-calibrated  |     0.872 |    0.453 |   0.065 |         0.84  |         0.781 |
| MLP                 | eps=8       | 7.9936             | Fixed (0.5)        |     0.872 |    0.453 |   0.064 |         0     |         1     |
| MLP                 | eps=8       | 7.9936             | Youden-calibrated  |     0.872 |    0.453 |   0.064 |         0.834 |         0.786 |

![](figures/fig1_track1_discrimination_vs_epsilon.png)

**Figure 1. Track 1 discrimination vs. epsilon.** Population: 8,524
patients, pooled across 3 noise seeds. Track 1 (DP-SGD) and non-private
comparator, both architectures. Threshold-independent metrics
(ROC-AUC, PR-AUC), not threshold-policy-specific. No error bars shown
(point estimates from pooled predictions).

![](figures/fig2_fixed_vs_calibrated_sensitivity.png)

**Figure 2. Fixed vs. calibrated sensitivity.** Population: 8,524
patients, pooled across 3 noise seeds. Track 1, both DP and
non-private, both architectures; bars labelled with the exact
threshold policy. No error bars shown (point estimates from pooled
predictions; per-seed variability is in Table 2's source data,
`outputs/track1_formal_dp/threshold_recalibrated_summary.csv`).

![](figures/fig3_epsilon_accountant_fidelity.png)

**Figure 3. DP accountant fidelity.** Population: 8,524 patients, 25
folds, 3 noise seeds (mean shown). Track 1 (DP-SGD) only — achieved
epsilon is a property of the mechanism, not applicable to the
non-private comparator. No error bars shown (residual of seed-mean
achieved epsilon vs. target; see
`outputs/track1_formal_dp/achieved_epsilon_summary.csv` for per-seed
min/max).

## 3.3 Track 1: fairness under like-for-like threshold policies

See Table 3, Table 4, Figure 4, and Figure 5. All numbers in this
section use the Youden-calibrated threshold on both DP and non-private
predictions, the primary fairness analysis per Sec 2.7; the
fixed-threshold comparison is not reported here because, at the
default threshold, DP sensitivity collapses to near zero for almost
every subgroup (Sec 3.2), making fixed-threshold subgroup gaps
trivially near zero for the wrong reason (a non-functional classifier,
not equalized performance) — see Sec 2.8.

For the **sex** axis, the estimated sensitivity gap was not materially
different between the DP and non-private comparator: 0.083–0.086
(95% CI 0.029–0.139) for the non-private models versus 0.064–0.076
(95% CI 0.019–0.132) across DP epsilons, with substantially
overlapping confidence intervals for both architectures. This directly
reverses an earlier, threshold-confounded analysis pass in this
project that had reported a materially larger DP-associated sex gap —
that finding did not survive correcting the threshold-policy confound
that produced it (see `docs/audit/final_manuscript_correction_log.md`
and `outputs/superseded_threshold_mismatch/README.md`).

For the **age-band** axis, the estimated gap was consistently somewhat
larger under DP than under the non-private comparator, across every
tested epsilon and both architectures: 0.158–0.203 (95% CI
0.096–0.259) non-private versus 0.164–0.230 (95% CI 0.104–0.284) under
DP. This was the only axis with a statistically robust gap
(Holm-adjusted p=0.023) in every single condition tested, non-private
and DP alike, though the DP-versus-non-private difference itself was
not tested directly and confidence intervals for the two conditions
overlap.

For the **diabetes-status** axis, estimated gaps were small under both
conditions and not statistically distinguishable from no gap in
either (non-private 0.012–0.026, Holm-adjusted p=0.52–0.80; DP
0.022–0.061, Holm-adjusted p=0.25–0.48). DP's point estimate was
numerically larger than the non-private comparator's on this axis in
every configuration, but given that neither condition's gap reached
statistical significance and confidence intervals overlap
substantially, this should not be read as an established DP effect.

The **three-way sex×age×diabetes intersectional** gap (Table 4) was
the largest gap observed anywhere in this analysis under every
condition tested (0.42–0.54, both architectures, non-private and DP
alike) and did not move in a consistent direction under DP. The same
subgroup identities were best- and worst-performing regardless of
privacy configuration (best: Male, under-50, diabetic; worst: Male,
60-plus, non-diabetic; Figure 5) — this pattern in the data predates
and is independent of whether DP was applied.

Every subgroup in the three-way intersectional scheme met the
prespecified minimum-group-size stability rule in every configuration
tested (12 of 12 stable groups, Table 4), so the large intersectional
gap is not an artifact of unstable small-sample point estimates; the
two-way and single-axis schemes were similarly stable throughout
(Table 3, "Stable groups" columns). This distinguishes the
intersectional finding from a case where a large apparent gap could
be dismissed as noise contributed by a handful of patients in a thin
subgroup.

**Table 3. Primary corrected fairness comparison.** Population: 8,524
patients, patient-level bootstrap (300 replicates), Youden-calibrated
threshold, both DP and non-private, both architectures. Track 1.

| Axis            | Architecture        | Non-private gap [95% CI]   | DP gap, mean (range) across eps 1-8   |   Non-private Holm-adj. p | DP Holm-adj. p, range   |   Stable groups |
|:----------------|:--------------------|:---------------------------|:--------------------------------------|--------------------------:|:------------------------|----------------:|
| sex             | Logistic Regression | 0.086 [0.035, 0.139]       | 0.073 (0.072-0.076)                   |                    0.0332 | 0.0831-0.1163           |               2 |
| sex             | MLP                 | 0.083 [0.029, 0.132]       | 0.069 (0.064-0.073)                   |                    0.0797 | 0.0399-0.0598           |               2 |
| age_band        | Logistic Regression | 0.203 [0.134, 0.259]       | 0.230 (0.228-0.232)                   |                    0.0233 | 0.0233-0.0233           |               3 |
| age_band        | MLP                 | 0.158 [0.096, 0.221]       | 0.171 (0.164-0.183)                   |                    0.0233 | 0.0233-0.0233           |               3 |
| diabetes_status | Logistic Regression | 0.026 [0.002, 0.084]       | 0.054 (0.050-0.061)                   |                    0.5249 | 0.2458-0.3123           |               2 |
| diabetes_status | MLP                 | 0.012 [0.001, 0.067]       | 0.025 (0.022-0.030)                   |                    0.7973 | 0.3920-0.4751           |               2 |

**Table 4. Intersectional fairness.** Population: 8,524 patients,
same design as Table 3. Track 1, Youden-calibrated threshold, the
prespecified three-way scheme (12 subgroups).

| Architecture        | Scheme                           | Non-private gap [95% CI]   | DP gap, mean (range)   | Best-performing subgroup (non-priv.)   | Worst-performing subgroup (non-priv.)   |   Stable groups / 12 |
|:---------------------|:---------------------------------|:---------------------------|:------------------------|:-----------------------------------------|:-------------------------------------------|----------------------:|
| Logistic Regression | Sex x Age x Diabetes (12 groups) | 0.512 [0.415, 1.000]       | 0.522 (0.500-0.540)    | Male_<50_Diabetic                      | Male_60+_NonDiabetic                    |                   12 |
| MLP                 | Sex x Age x Diabetes (12 groups) | 0.420 [0.323, 0.989]       | 0.490 (0.474-0.500)    | Male_<50_Diabetic                      | Male_60+_NonDiabetic                    |                   12 |

![](figures/fig4_corrected_fairness_gaps.png)

**Figure 4. Corrected fairness gaps.** Population: 8,524 patients.
Track 1, Youden-calibrated threshold (both DP and non-private), both
architectures, three primary axes. Error bars: bootstrap 95%
confidence intervals, patient-level resampling (300 replicates).

![](figures/fig5_intersectional_heatmap_corrected.png)

**Figure 5. Intersectional subgroup sensitivity.** Population: 8,524
patients, sex x age x diabetes scheme (12 subgroups). Track 1,
Youden-calibrated threshold, non-private vs. one illustrative DP
configuration (epsilon=2.0), both architectures. No error bars shown
(point sensitivity estimates per subgroup; see
`outputs/fairness_corrected/youden_calibrated/subgroup_metrics_summary.csv`
for the full metric set per subgroup).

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

Brier scores (Table 5) were lowest for the two architectures with
near-chance fixed-threshold sensitivity — random forest (0.074) and
support vector machine (0.069) — and highest for logistic regression
(0.247), whose fixed-threshold sensitivity was also among the lowest.
A low Brier score alongside near-zero or near-one fixed-threshold
sensitivity is consistent with predicted probabilities clustered near
a single value rather than genuine confidence calibration at this
class balance, and should not be read as evidence of good calibration
independent of the sensitivity/specificity pattern it accompanies.
PR-AUC across all four architectures (0.071-0.123) was low in
absolute terms, consistent with near-chance ROC-AUC at this cohort's
7.45% prevalence, where a completely non-informative classifier's
expected PR-AUC approaches the outcome prevalence itself.

**Table 5. Track 2 discrimination and calibration summary.**
Population: 8,524 patients, 25 folds, 5 replicates per configuration,
averaged across both perturbation mechanisms and all 15 epsilon
values (0.1-10.0). Track 2 (input-perturbation robustness), fixed 0.5
threshold, all four architectures.

| Architecture       |   Mean ROC-AUC |   Mean PR-AUC |   Mean Brier |   Fixed-thresh. sensitivity |   Fixed-thresh. specificity |   Balanced accuracy |
|:-------------------|---------------:|--------------:|-------------:|----------------------------:|----------------------------:|--------------------:|
| LogisticRegression |          0.566 |         0.123 |        0.247 |                       0.062 |                       0.988 |               0.525 |
| MLP                |          0.48  |         0.071 |        0.188 |                       0.13  |                       0.862 |               0.496 |
| RandomForest       |          0.517 |         0.083 |        0.074 |                       0     |                       1     |               0.5   |
| SVM                |          0.495 |         0.079 |        0.069 |                       0.791 |                       0.221 |               0.506 |

![](figures/fig6_track2_discrimination_vs_threshold.png)

**Figure 6. Track 2 discrimination vs. fixed-threshold classification.**
Population: 8,524 patients, averaged across both mechanisms and the
full 15-point epsilon grid, 5 replicates per configuration. Track 2,
fixed 0.5 threshold, all four architectures. No error bars shown
(grid-averaged means; see
`outputs/track2_perturbation_robustness/full/discrimination_calibration_summary.csv`
for per-configuration standard deviations).

---

# 4. Discussion

## 4.1 Principal findings

Three findings are established by the corrected, like-for-like
analysis in this study. First, the low sensitivity observed at the
conventional 0.5 threshold for DP-SGD models in this study's earlier,
uncorrected pass primarily reflected decision-threshold
miscalibration under class imbalance rather than a loss of ranking
discrimination: ROC-AUC remained 0.85–0.87 under DP-SGD across every
tested epsilon, and applying an identical calibration policy to both
DP and non-private models recovered comparable sensitivity on both
sides (Sec 3.2). Second, once the same threshold-policy confound was
removed from the fairness comparison, DP's effect on subgroup
sensitivity gaps was far more muted than an earlier, uncorrected
analysis pass had suggested: no clearly established effect on the sex
or diabetes-status gaps, and a modest, consistent increase confined to
the age-band gap (Sec 3.3) — a materially different, and more
cautious, conclusion than "DP introduces a sex disparity," which is
what the uncorrected comparison had appeared to show. Third, in the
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

This trade-off has a practical implication for how DP-utility studies
should be designed: reporting only a threshold-independent metric
(ROC-AUC) or only fixed-threshold sensitivity each give an incomplete
picture on their own, and neither alone establishes whether an
apparent utility cost is a calibration artifact or a genuine
discrimination loss. PR-AUC, which is more sensitive than ROC-AUC to
performance changes in a low-prevalence setting, is a useful
complementary threshold-independent metric for exactly this reason
(Sec 3.2, 3.4) and is reported alongside ROC-AUC throughout this study
for that reason, not merely for completeness.

## 4.3 Fairness under like-for-like threshold policies

Under the like-for-like calibrated-threshold analysis, the estimated
sex sensitivity gap was not materially different under the evaluated
DP configurations than under the non-private comparator — point
estimates were, if anything, nominally smaller under DP, with
substantially overlapping confidence intervals throughout (Sec 3.3).
This is a materially different conclusion from an earlier,
threshold-confounded pass through this project's own analysis
pipeline, which had reported a larger DP-associated sex gap; that
result did not survive removing the confound (comparing a
default-threshold non-private model against a calibrated-threshold DP
model) that produced it. This project's own experience is offered
here as a direct, concrete illustration of why threshold-policy
confounds in DP-fairness comparisons matter in practice, not only in
principle.

The estimated diabetes-status gap was small under both non-private and
DP conditions and not statistically distinguishable from no gap in
either — DP's point estimate was numerically larger, but given that
neither condition reached statistical significance and confidence
intervals overlap substantially, this should not be read as an
established DP effect on this axis.

The age-band gap was the one axis with a statistically robust,
consistently reproduced pattern: larger under DP than non-private
across every tested epsilon and both architectures, and the only axis
whose gap reached statistical significance in every condition tested.
Even here, causal language ("DP caused a larger age-band gap") is not
supported by this study's design: this is a single-dataset,
single-task, observational comparison across privacy configurations at
fixed architecture, and no manipulation isolates DP noise from other
differences between the DP-SGD and non-private training procedures
(e.g. the presence of gradient clipping) as the specific mechanism
responsible. The finding that should be reported is descriptive: the
estimated age-band gap was larger under the evaluated DP
configurations than under the non-private comparator, consistently
across epsilon and architecture.

The three-way intersectional gap remained the largest observed
anywhere in this analysis under every condition, non-private and DP
alike, with the same best- and worst-performing subgroup identities
regardless of privacy configuration — evidence that this particular
disparity is a property of the underlying data and task, not an
artifact introduced or removed by differential privacy.

Why the age-band gap specifically showed a statistically robust
pattern under both conditions, while the sex and diabetes-status gaps
did not, is not established by this study's design, which was not
built to test a specific mechanistic hypothesis for any one axis.
Plausible, non-exclusive candidate explanations - none tested directly
here - include differing subgroup sample sizes across the three axes,
differing baseline outcome prevalence by age band specifically, and
age-related differences in the structured features available to the
model (e.g. comorbidity counts, which are age-correlated).
Distinguishing among these would require a dedicated analysis (e.g.
subgroup-stratified prevalence and feature-distribution reporting)
that this study does not undertake, and is listed as a future
validation need (Sec 4.8).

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

A direct quantitative comparison with prior work requires matching, at
minimum, the dataset modality (structured metadata vs. fundus image
pixels), the DP mechanism and its accounting method, and the outcome
prevalence, since utility cost and fairness effects are not
necessarily transferable across these dimensions. The comparisons
below are offered subject to that caveat, once the human author
supplies and verifies real sources (`citation_checklist.md`).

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

A complete privacy accounting for an eventual model-release decision
would need to compose, under a single formal framework, at least three
distinct privacy costs currently accounted for separately or not at
all in this study: the training mechanism's own epsilon (Sec 2.5,
fully accounted for here via Opacus's RDP accountant); the
threshold-selection step's privacy cost, since the calibrated
threshold is itself a statistic computed from private inner-validation
data and is not covered by the training mechanism's reported epsilon
(Sec 2.7); and any privacy cost incurred by the architecture- and
epsilon-selection process itself, since choosing among several trained
configurations based on their evaluation performance is a
data-dependent decision that reporting a full grid across
architectures and epsilons does not, by itself, formally account for.
None of these three costs is compared against, or offset by, the
others in this study; each would need its own accounting term in a
composed release-privacy budget, and none should be assumed small
merely because it is not evaluated here.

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
decision; replication with additional DP-SGD noise seeds beyond the
three evaluated here; a sensitivity analysis of the nested
threshold-calibration procedure's own hyperparameters (the 80/20
inner-split fraction and inner-split random seed used identically
across every fold and configuration in this study but not swept);
and, once a clinically justified
target sensitivity is supplied and approved by a human author,
reporting results under the already-implemented sensitivity-target
threshold policy (Sec 2.7) alongside the Youden-calibrated primary
analysis.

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
- The nested threshold-calibration procedure's inner-train/inner-
  validation split fraction (80/20) and inner-split random seed were
  held fixed at one value for every fold and configuration in this
  study, not swept; sensitivity of the calibrated threshold, and of
  downstream fairness gaps, to this choice is not evaluated.
- Patient-level bootstrap confidence intervals used 300 replicates;
  for the smallest intersectional subgroups this yields fewer
  distinct effective resamples than for the full cohort, which widens
  rather than narrows the reported intervals, but very small
  subgroups' interval precision should still be read cautiously.
- Youden's J was the only threshold-selection criterion used for the
  primary analysis; it is a discrimination-maximizing, not a
  clinically cost-weighted, criterion (Sec 2.7), and a clinically
  justified threshold could select a materially different operating
  point and therefore different fairness gap magnitudes.
- [ADDITIONAL CALIBRATION LIMITATION, IF ANY, TO BE ADDED once Sec
  3.3's fairness calibration metrics are reviewed by the human
  author.]

---

# 6. Conclusion

This study evaluated, under identical threshold-calibration policies
applied to both DP-SGD and non-private models, how formal patient-level
differential privacy affects discrimination, classification
performance, and demographic-subgroup fairness for a diabetic-
retinopathy screening task using structured (non-image) BRSET
metadata. DP-SGD retained ranking ability (ROC-AUC 0.85–0.87) close to
the non-private comparator's (0.88–0.89); near-zero default-threshold
sensitivity reflected decision-threshold miscalibration under this
cohort's 7.45% prevalence, not lost discrimination — recovering to
0.78–0.85 once an identical calibration policy was applied to both
sides. DP's effect on subgroup sensitivity gaps was axis-dependent: no
clearly established effect on the sex or diabetes-status gaps once
both sides were compared under the identical calibrated threshold —
reversing an earlier, threshold-confounded finding from this project's
own pipeline — and a modest, consistent increase confined to the
age-band gap. The largest gap observed, the three-way
sex×age×diabetes intersectional gap, was present under both conditions
alike, indicating it reflects the underlying data rather than a
privacy-driven effect. A secondary perturbation-robustness track
showed no architecture retaining discriminative ability
distinguishable from chance, indicating an architecture's apparent
fixed-threshold advantage there reflected prediction bias, not
robustness. These findings are specific to BRSET, the evaluated
architectures, and structured metadata; they should not be generalized
to other datasets, tasks, or DP mechanisms, and this study makes no
clinical-deployment or epsilon recommendation. Threshold policy is
part of the evaluated system: any future report of a DP model's
utility or fairness should state which threshold policy was used and
apply it identically to every model compared.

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

See `supplementary_index.md` and `supplementary_tables.xlsx` for the
full list of supplementary files and what each contains — full
epsilon grids, per-seed and per-fold summaries, complete subgroup
tables, full statistical test families, and threshold distributions,
none of which appear in the main
tables/figures above per the length and table-count constraints for
this draft.
