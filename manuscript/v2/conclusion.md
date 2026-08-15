This work evaluated, on real BRSET data and against the full
prespecified experimental grid for both privacy tracks, how a
formally-defined patient-level differential-privacy guarantee
(Track 1, DP-SGD) and a weaker-guarantee input-perturbation
robustness track (Track 2) affect the discrimination performance and
demographic-subgroup fairness of a diabetic-retinopathy screening
classifier trained on structured, non-image BRSET metadata (8,524
patients, 16,266 images, 7.45% DR prevalence). Every number below
traces to a specific file under `outputs/` (`docs/audit/
manuscript_value_trace.md`); none is asserted without that trace.

**Formal differential privacy left ranking ability largely intact but
made the default classifier unusable as a screening tool, and this
was a threshold artifact, not a learning failure.** Across every
tested epsilon (1, 2, 4, 8) and both architectures, Track 1's DP-SGD
models retained ROC-AUC of 0.85-0.86 (logistic) and 0.87-0.88 (MLP)
across every epsilon tested — a real but modest 0.02-0.03 reduction
from the non-private comparator's 0.88 (logistic) and 0.89-0.90
(MLP), not a collapse in discrimination. At the conventional 0.5
classification threshold, however, sensitivity collapsed to
approximately zero for both architectures at every epsilon tested
(Figure 1). This was not purely a DP-induced failure: the non-private
baseline's own default-threshold sensitivity was already modest
(0.21-0.25), a direct consequence of the dataset's 7.45% DR
prevalence: rather, DP sharply amplified an existing threshold-choice
problem rather than introducing an unrelated one. Recalibrating the
decision threshold via a provably test-fold-independent inner
validation split — never touching outer-test labels — recovered
sensitivity to 0.81-0.85 across every epsilon and both architectures
(Figure 3), exceeding even the non-private model's default-threshold
sensitivity. The practical implication is narrow but load-bearing:
any utility claim about this DP-SGD configuration that reports only
default-threshold sensitivity, or omits the threshold policy
entirely, is not describing the same system as one that reports
threshold-calibrated sensitivity, and the two must not be conflated.

**Track 2's full grid shows the same failure mode is
architecture-dependent, not privacy-track-dependent, and the two
tracks' guarantees remain non-commensurable.** Across the complete
prespecified grid (4 architectures, 2 mechanisms, 15 epsilon values
from 0.1 to 10, 5 replicates, 25 folds, 15,000 combinations, zero
training failures), Random Forest's sensitivity was exactly 0.0 at
every tested configuration; Logistic Regression and MLP mostly
collapsed toward zero, with Logistic Regression recovering partially
only at the loosest tested budgets under the Laplace mechanism
(sensitivity rising to 0.48 at epsilon=10); SVM alone retained
substantial sensitivity throughout the full epsilon range (mean 0.79,
range 0.69-0.90) (Figure 4). This is reported strictly as a utility
comparison. Track 1's formal per-patient DP-SGD guarantee and Track
2's basic-composition noise-perturbation robustness check are not the
same privacy object, are not commensurable at matching nominal
epsilon values, and no claim here should be read as combining them
into a single privacy statement (`docs/methodology/
privacy_threat_model.md` Sec 11).

**Differential privacy's effect on subgroup fairness gaps was
heterogeneous and non-monotonic across demographic axes, and cannot
be summarized as a single directional claim.** Using
threshold-calibrated predictions throughout (Figure 6), relative to
the non-private baseline: the sex sensitivity gap *increased*
substantially under DP, from 0.001-0.002 (non-private) to 0.07-0.09
across every tested epsilon, stable for both architectures — DP
introduced a sex disparity that was negligible before it. The
diabetes-status gap moved in the opposite direction, *decreasing*
from 0.33-0.35 (non-private) to 0.02-0.07 under DP — DP substantially
narrowed a large pre-existing disparity along this axis. The age-band
gap increased moderately, from 0.13-0.15 to 0.17-0.23. The three-way
sex x age x diabetes intersectional gap was the largest gap observed
anywhere in this analysis under every condition tested, non-private
or private alike (0.43-0.54), and did not move consistently in either
direction under DP. Figure 5 shows why at the individual-subgroup
level: threshold-calibrated DP raised sensitivity for most three-way
intersections, including the worst-performing ones under the
non-private baseline, but raised the best-performing intersections
even further — the identity of both the best and worst subgroup
changed between the non-private and private conditions, yet the gap
between them stayed wide either way, which is what produces the
large, DP-insensitive gap visible in Figure 6. Two things follow from
this pattern, neither of them a general claim beyond this dataset,
task, and mechanism combination: first, whether DP helps or harms
fairness for this classifier depends entirely on which demographic
axis is examined — a sex-only audit and a diabetes-status-only audit
would report opposite-signed conclusions about the same models;
second, the intersectional subgroup carried the largest disparity
throughout, consistent with treating intersectional analysis as a
necessary complement to single-axis analysis for this task rather
than a redundant refinement of it (per the open question posed in
the Research Question section, not asserted here as a general
principle).

**What this study does not claim.** This is not an evaluation of
retinal image classification — no fundus image pixel data was used as
a model input anywhere in this pipeline, only structured metadata
recorded alongside each image (`configs/feature_provenance.csv`). It
is not a clinical deployment study, and no claim is made about
performance in a live clinical workflow. No epsilon value is
recommended as an operating point; the threshold-recalibrated
sensitivity figures above describe what was observed at each tested
epsilon, not a suggested choice among them. Track 1's DP accounting
does not cover model-release composition or the privacy cost of the
threshold-selection step itself, both of which would need to be
added before any model or threshold derived from this pipeline could
be released. Track 2 carries no formal local-DP proof and is
presented as a sensitivity analysis, not a privacy guarantee. The
fairness analysis was run on Track 1's two architectures only;
Track 2's four architectures were not fairness-audited, and whether
the same axis-dependent pattern holds for Random Forest and SVM is an
open question this study does not answer.

**What would most directly strengthen these findings.** Extending the
fairness analysis to Track 2's architectures, particularly SVM given
its outlier retention of sensitivity under perturbation, would test
whether the sex/diabetes divergence reported here is specific to
DP-SGD or a broader property of privacy-preserving training on this
task. Independent verification of BRSET's image-quality field
semantics against an authoritative data dictionary, and evaluation on
data from outside the single institution and consent cohort
represented in this release, would both be necessary before any claim
here is treated as generalizing beyond this dataset. Formal accounting
for the threshold-selection step's own privacy cost would be required
before the calibrated-threshold results in Figure 3 could inform an
actual release decision rather than a research evaluation of it.
