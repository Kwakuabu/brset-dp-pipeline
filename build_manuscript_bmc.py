#!/usr/bin/env python3
"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Frozen as of methodology-v2 Phase 7 -- same defects as build_manuscript.py
(hard-coded results, reads from pre-Phase-1 output paths). The
corrected manuscript source is manuscript/v2/.

Builds the BRSET DP/fairness manuscript for BMC Medical Informatics and
Decision Making. No citation numbers or reference list -- claims needing a
source are marked in red for the author to fill in with their own search.
"""
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import shutil, os, re

BASE = "/Users/sil/Documents/brset_pipeline"
FIG = f"{BASE}/outputs/figures"
FIGE = f"{BASE}/outputs/experiment_e_full"
PUBDIR = f"{BASE}/outputs/publication"
FIGDIR = f"{PUBDIR}/figures_separate"
os.makedirs(FIGDIR, exist_ok=True)
OUT = f"{PUBDIR}/manuscript_bmc.docx"

TITLE_TEXT = (
    "Differential Privacy and Algorithmic Fairness Are Decoupled for Linear "
    "Models but Architecture-Dependent Otherwise: A Privacy-Utility-Fairness "
    "Evaluation on the BRSET Ophthalmological Dataset")
AUTHOR_NAME = "Silas Abudu"
AUTHOR_AFFIL = "Wisconsin International University College"
CORRESPONDING_EMAIL = "[CORRESPONDING AUTHOR EMAIL -- please supply]"
CITE_COLOR = RGBColor(0xCC, 0x00, 0x00)

doc = Document()
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(11)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin = sec.bottom_margin = Inches(1)

fig_counter = [0]
table_counter = [0]

def h1(text):
    return doc.add_heading(text, level=1)

def h2(text):
    return doc.add_heading(text, level=2)

CITE_RE = re.compile(r"\[\[CITE\]\](.*?)\[\[/CITE\]\]", re.DOTALL)

def para(text, size=11):
    """Paragraph with [[CITE]]...[[/CITE]] spans rendered in red -- those are
    the spots that need a reference, marked for manual sourcing."""
    p = doc.add_paragraph()
    pos = 0
    for m in CITE_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            r.font.size = Pt(size)
        r = p.add_run(m.group(1))
        r.font.size = Pt(size)
        r.font.color.rgb = CITE_COLOR
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.size = Pt(size)
    return p

def add_figure(path, caption, width_in=6.3):
    fig_counter[0] += 1
    n = fig_counter[0]
    ext = os.path.splitext(path)[1]
    shutil.copyfile(path, f"{FIGDIR}/Figure{n}{ext}")
    doc.add_picture(path, width=Inches(width_in))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Fig. {n} {caption}")
    r.italic = True
    r.font.size = Pt(10)
    return n

def add_table(df, caption):
    table_counter[0] += 1
    n = table_counter[0]
    cap = doc.add_paragraph()
    r = cap.add_run(f"Table {n} {caption}")
    r.bold = True
    r.font.size = Pt(10)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = 'Light Grid Accent 1'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr[i].text = str(col)
        for p in hdr[i].paragraphs:
            for r_ in p.runs:
                r_.bold = True
                r_.font.size = Pt(9)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r_ in p.runs:
                    r_.font.size = Pt(9)
    doc.add_paragraph()
    return n

# ══════════════════════════════════════════════════════════════════════════
# TITLE / AUTHOR / ABSTRACT / KEYWORDS
# ══════════════════════════════════════════════════════════════════════════

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run(TITLE_TEXT)
r.bold = True
r.font.size = Pt(15)

author_p = doc.add_paragraph()
author_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
author_p.add_run(AUTHOR_NAME).font.size = Pt(12)

affil_p = doc.add_paragraph()
affil_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
raf = affil_p.add_run(AUTHOR_AFFIL)
raf.italic = True

corr_p = doc.add_paragraph()
corr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
rc = corr_p.add_run(f"Correspondence: {AUTHOR_NAME}, {AUTHOR_AFFIL}. Email: {CORRESPONDING_EMAIL}")
rc.font.size = Pt(9)
rc.italic = True

doc.add_paragraph()
h2("Abstract")

abstract_parts = [
    ("Background", "Differential privacy is increasingly used to protect patient data in "
     "clinical machine learning, but how it interacts with algorithmic fairness across "
     "demographic subgroups, especially at intersectional levels and across model "
     "architectures, is not well understood. We tested whether an intersectional fairness "
     "analysis reveals disparities that a coarser single-dimension analysis misses, and "
     "whether this holds across model architectures."),
    ("Methods", "Logistic Regression, Random Forest, SVM, and a Multilayer Perceptron were "
     "trained to detect diabetic retinopathy from structured features in the BRSET dataset "
     "(n=14,280). Calibrated Laplace or Gaussian noise was injected into training features "
     "at 15 privacy budgets (epsilon 0.1 to 10.0). Performance used 5x5 repeated stratified "
     "cross-validation with macro F1 as the primary metric and bootstrap 95% confidence "
     "intervals. Fairness was the maximum minus minimum macro F1 gap across six "
     "single-dimension demographic subgroups and eight three-way intersectional subgroups "
     "(sex by diabetes status by age band). Gap invariance across the privacy budget range "
     "was tested with Friedman tests."),
    ("Results", "Logistic Regression's macro F1 stayed essentially flat across the entire "
     "privacy budget range (utility loss under 0.1% at the tightest budget), while the "
     "non-linear models degraded sharply at low budgets, losing up to 61.8% of macro F1 "
     "for SVM. For Logistic Regression, the intersectional fairness gap exceeded the "
     "single-dimension gap by 23 to 30% and stayed stable across all 15 privacy budgets "
     "(Friedman p 0.24 to 0.82). This did not hold for the other models: for Random "
     "Forest, SVM, and the Multilayer Perceptron the fairness gap changed significantly "
     "with the privacy budget (all p<0.0001), and the underestimation from using the "
     "coarser scheme ranged from minus 54% to plus 183%, including cases where the "
     "direction reversed."),
    ("Conclusions", "The apparent decoupling of differential privacy from fairness "
     "structure holds only for linear models. Non-linear architectures show "
     "unpredictable, privacy-budget-dependent fairness effects instead. Intersectional "
     "fairness auditing gives materially different, architecture-dependent conclusions "
     "compared with single-dimension subgroup analysis. Clinical deployments using "
     "differential privacy should audit fairness separately for each model architecture "
     "rather than assuming a finding from one model carries over to another."),
]
for label, text in abstract_parts:
    p = doc.add_paragraph()
    rlab = p.add_run(f"{label}: ")
    rlab.bold = True
    p.add_run(text)

doc.add_paragraph()
p = doc.add_paragraph()
rlab = p.add_run("Keywords: ")
rlab.bold = True
p.add_run("Differential privacy; Algorithmic fairness; Algorithmic bias; Diabetic "
          "retinopathy; Machine learning; Health equity; Intersectionality")

note_p = doc.add_paragraph()
rn = note_p.add_run(
    "Author note: text in red marks a claim that needs a citation and does not yet have "
    "one. Search for and insert an appropriate source at each marked point before "
    "submission; the color is a working marker only and should be removed once every "
    "citation is in place."
)
rn.italic = True
rn.font.size = Pt(9)
rn.font.color.rgb = CITE_COLOR

doc.add_page_break()
print("Title/Author/Abstract/Keywords written.")

# ══════════════════════════════════════════════════════════════════════════
# BACKGROUND
# ══════════════════════════════════════════════════════════════════════════

h1("Background")

para(
    "Screening for diabetic retinopathy using deep learning applied to retinal fundus "
    "photographs [[CITE]]has reached accuracy comparable to trained ophthalmologists in "
    "several validation studies[[/CITE]]. That makes automated screening attractive in "
    "places where specialist eye care is scarce. [[CITE]]The BRSET dataset was released to "
    "support this kind of work: it contains 16,266 retinal images from 8,524 Brazilian "
    "patients along with demographic and clinical metadata[[/CITE]]."
)
para(
    "Retinal images and the clinical metadata attached to them are sensitive health "
    "information. A model trained on a dataset like BRSET and deployed at scale has to "
    "balance clinical usefulness against a real privacy guarantee. [[CITE]]Differential "
    "privacy has become the standard framework for that guarantee. It gives a "
    "mathematical bound on how much any single patient's data can change a model's "
    "output[[/CITE]]. [[CITE]]Formally, a mechanism satisfies differential privacy if its "
    "output distribution changes only slightly when one person's record is added or "
    "removed, with the allowed change controlled by a privacy budget epsilon, and for the "
    "approximate version, a failure probability delta[[/CITE]]. [[CITE]]The Laplace and "
    "Gaussian mechanisms add noise calibrated to a query's sensitivity to achieve pure or "
    "approximate differential privacy respectively[[/CITE]], and [[CITE]]Renyi differential "
    "privacy offers a tighter way of accounting for privacy loss across repeated queries, "
    "with zero concentrated differential privacy as a related relaxation[[/CITE]]. "
    "[[CITE]]In deep learning, DP-SGD achieves this guarantee by clipping the gradient for "
    "each training example and adding calibrated noise before every parameter "
    "update[[/CITE]]. For structured or tabular data, a simpler approach is to add "
    "calibrated noise directly to standardized training features. [[CITE]]We used the "
    "diffprivlib library for this step[[/CITE]]."
)
para(
    "Privacy is not free. Adding calibrated noise during training lowers model "
    "performance, and that cost does not spread evenly across patient groups. "
    "[[CITE]]Earlier work found that DP-SGD lowers accuracy more for underrepresented "
    "classes and demographic groups than for the majority group, and that this gap is "
    "larger under DP than without it[[/CITE]]. That means the cost of privacy is a "
    "fairness question in its own right, not simply an aggregate accuracy number. That "
    "finding came from deep networks trained directly on images and text, so it remains "
    "unclear whether the same pattern holds for simpler models trained on structured "
    "clinical features. Separately from privacy, clinical machine learning already has a "
    "record of subgroup unfairness. [[CITE]]A widely used healthcare risk-prediction "
    "algorithm was found to systematically underestimate the needs of Black patients "
    "because it used healthcare cost as a proxy for health need, a problem that only came "
    "to light once the label itself was examined, rather than the model alone[[/CITE]]. "
    "[[CITE]]Since then several groups have argued that subgroup-level fairness auditing "
    "should be routine in clinical machine learning whether or not privacy mechanisms are "
    "involved[[/CITE]]."
)
para(
    "What is still open is whether this disparate impact of privacy on fairness, shown "
    "mainly on deep neural networks applied to images and text, carries over to other "
    "model families commonly used on structured clinical data, and to subgroup "
    "definitions finer than the single-dimension splits most fairness audits use. Both "
    "questions matter in practice. Clinical teams usually pick between several candidate "
    "model types for a given task, and patients belong to more than one demographic "
    "category at once, so a disparity may only appear once those categories are "
    "combined. As far as we know, neither question has been tested directly before."
)
para(
    "This paper looks at both questions using the structured clinical and demographic "
    "features in BRSET. It makes three contributions. First, a full privacy-utility "
    "comparison across four model types (Logistic Regression, Random Forest, SVM, and a "
    "Multilayer Perceptron), two privacy mechanisms (Laplace and Gaussian), and 15 "
    "privacy budgets. Second, a direct comparison between a coarse six-group fairness "
    "analysis and a three-way, eight-group intersectional analysis under the same privacy "
    "conditions. Third, a test of whether the stability seen in the fairness gap across "
    "privacy budgets is a general property of DP training or specific to the model used to "
    "demonstrate it."
)

# ══════════════════════════════════════════════════════════════════════════
# METHODS
# ══════════════════════════════════════════════════════════════════════════

h1("Methods")

h2("Dataset")
para(
    "We used the BRSET dataset, restricted to records that passed image quality control "
    "(n=14,280). Fifteen structured features were used: seven image-quality and "
    "anatomical indicators (vessels, macula, focus, illumination, image field, artifacts, "
    "optic disc integrity), two acquisition and demographic features (camera type, exam "
    "eye), patient age (min-max scaled), and five comorbidity or derived features "
    "(hypertension, hypothyroidism, hypercholesterolemia, insulin use, and number of "
    "diagnoses). The prediction target (DR_binary) marks presence of any diabetic "
    "retinopathy against none. DR severity grade (DR_SDRG) was left out of the feature "
    "set on purpose, since it is a direct proxy for the target and including it would "
    "cause label leakage. DR prevalence was 6.9%, 16.7% of the cohort was diabetic, and "
    "38.2% was male (Table 1)."
)
para(
    "BRSET was accessed under a PhysioNet credentialed data use agreement. Data were "
    "de-identified and informed consent was obtained by the originating institution "
    "before release. As a secondary analysis of de-identified data, this study did not "
    "need additional institutional ethical approval (see Declarations)."
)

t1 = pd.read_csv(f"{BASE}/outputs/tables/table1_dataset_characteristics.csv")
add_table(t1, "Dataset characteristics, BRSET post quality-control cohort (n=14,280)")

h2("Differential privacy mechanisms")
para(
    "Laplace and Gaussian differential privacy mechanisms [[CITE]](implemented with the "
    "diffprivlib library)[[/CITE]] were applied to standardized training features only. "
    "Test features were never perturbed, which matches a DP-at-training-time threat "
    "model. The total privacy budget epsilon was split evenly across the 15 features "
    "(per-feature epsilon equal to total epsilon divided by 15). The Gaussian mechanism "
    "additionally used delta equal to 1e-5. Fifteen epsilon levels were evaluated (0.1, "
    "0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0), sampled "
    "more densely in the 1.0 to 5.0 range, [[CITE]]which is the range most often used in "
    "applied differential privacy studies[[/CITE]], plus a non-private baseline."
)

h2("Model architectures")
para(
    "Four architectures were evaluated with fixed hyperparameters across all privacy "
    "conditions, so that the effect of privacy noise would not be confounded with "
    "hyperparameter tuning: Logistic Regression (C=1.0, balanced class weights), Random "
    "Forest (100 trees, balanced class weights), SVM (RBF kernel, C=1.0, balanced class "
    "weights, probability estimates through internal 5-fold Platt scaling), and a "
    "Multilayer Perceptron (two hidden layers of 64 and 32 units, early stopping)."
)

h2("Evaluation protocol")
para(
    "Each model, mechanism, and epsilon combination was evaluated with 5x5 repeated "
    "stratified k-fold cross-validation, giving 25 scores per configuration. "
    "[[CITE]]Macro F1 was used as the primary metric rather than accuracy or weighted F1, "
    "since macro F1 is generally considered more appropriate when the positive class is "
    "rare[[/CITE]] (DR prevalence was 6.9% here). Balanced accuracy and ROC-AUC were "
    "reported as secondary metrics that are also robust to class imbalance. "
    "[[CITE]]Ninety-five percent confidence intervals were computed with a 2,000-resample "
    "percentile bootstrap over the 25 cross-validation scores[[/CITE]]. Utility loss was "
    "the percentage drop in macro F1 relative to each model's own non-private baseline."
)

h2("Fairness analysis: single-dimension versus intersectional")
para(
    "Two subgroup schemes were compared under the same privacy conditions. The "
    "single-dimension scheme used six subgroups: male and female crossed with diabetic "
    "and non-diabetic status (four subgroups), plus two independently defined age bands "
    "(under 50, over 60), matching standard single-axis fairness audits. The "
    "intersectional scheme used eight three-way subgroups formed by crossing sex, "
    "diabetes status, and a binary age band (under 50 versus 50 and over), which "
    "exhaustively and disjointly partition the full cohort. For each scheme, the fairness "
    "gap was defined as the maximum minus minimum macro F1 across its subgroups, computed "
    "separately for each of the 4 models by 2 mechanisms by 15 epsilon combinations, plus "
    "baseline. Gap invariance across the epsilon grid was tested with [[CITE]]Friedman's "
    "test, a nonparametric test for differences across repeated-measures "
    "conditions[[/CITE]] (subgroups as blocks, epsilon levels as treatments, alpha equal to "
    "0.05), with a linear regression of gap on epsilon as a secondary check. The "
    "percentage underestimation of the six-group gap relative to the eight-group gap was "
    "computed as the eight-group gap minus the six-group gap, divided by the six-group "
    "gap, times 100."
)

h2("Renyi DP and zCDP accounting")
para(
    "To put the evaluated epsilon values in context under other accounting frameworks, "
    "each pure epsilon value was converted to Renyi DP at orders alpha in {2, 4, 8, 16, "
    "32, 64} and to rho-zCDP [[CITE]]using standard Laplace-mechanism conversion "
    "formulae[[/CITE]]."
)

h2("Statistical testing")
para(
    "Laplace-versus-Gaussian comparisons used paired [[CITE]]Wilcoxon signed-rank "
    "tests[[/CITE]] on the 25 matched cross-validation scores per model and epsilon "
    "combination, with [[CITE]]Cohen's d effect sizes[[/CITE]]. Pairwise model comparisons "
    "at epsilon equal to 1.0 used paired t-tests. All tests used alpha equal to 0.05. All "
    "analyses were implemented in Python [[CITE]](scikit-learn, diffprivlib, "
    "SciPy)[[/CITE]]."
)

doc.save(OUT)
print("checkpoint: Background + Methods saved")

# ══════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════

h1("Results")

h2("Privacy-utility tradeoff across model architectures")
para(
    "At baseline, with no privacy noise applied, the Multilayer Perceptron reached the "
    "highest macro F1 (0.7522, 95% CI 0.7410 to 0.7630), followed by Random Forest (0.6881, "
    "95% CI 0.6827 to 0.6939), Logistic Regression (0.6856, 95% CI 0.6828 to 0.6886), and "
    "SVM (0.6504, 95% CI 0.6426 to 0.6579). Robustness to DP noise diverged sharply by "
    "architecture (Fig. 1). Logistic Regression's macro F1 was essentially unchanged "
    "across the entire epsilon range: even at the smallest tested budget, epsilon equal "
    "to 0.1, utility loss was only 0.01% (F1=0.6857). SVM, in contrast, lost 61.8% of its "
    "macro F1 at epsilon equal to 0.1 (F1=0.2483), and the Multilayer Perceptron lost "
    "35.8% (F1=0.4829). Both non-linear models recovered toward baseline only as epsilon "
    "approached 10 (utility loss of 0.45% for the Multilayer Perceptron and minus 6.66% "
    "for Random Forest, the latter within the noise of the bootstrap confidence interval)."
)
add_figure(f"{FIG}/figure1_privacy_utility_tradeoff.png",
           "Macro F1 versus privacy budget epsilon (Laplace mechanism), by model "
           "architecture, DR_binary target")
para(
    "At epsilon equal to 2.0, a commonly used operating point [[CITE]]in the differential "
    "privacy literature[[/CITE]], Logistic Regression was the best-performing model under "
    "Laplace noise (F1=0.6856, 0.00% utility loss), despite being outperformed by both the "
    "Multilayer Perceptron and Random Forest in the non-private setting (Table 2). Linear "
    "models were disproportionately robust to per-feature DP noise in this structured "
    "setting. A likely reason is that linear decision boundaries are less sensitive to "
    "feature-level perturbation than the higher-order feature interactions used by tree "
    "ensembles, kernel methods, and neural networks."
)

t2 = pd.read_csv('/tmp/table2_condensed.csv')
add_table(t2, "Macro F1, AUC, precision, recall, and utility loss by model and privacy "
              "budget epsilon (Laplace mechanism, DR_binary target)")

para(
    "The utility-privacy area-under-curve analysis (Fig. 2) summarizes the same pattern "
    "across the full epsilon grid and both mechanisms. Logistic Regression's tradeoff "
    "curve is nearly flat, while the non-linear models show a clear knee point below which "
    "utility collapses."
)
add_figure(f"{FIG}/figure6_utility_privacy_auc.png",
           "Utility-privacy tradeoff area-under-curve and recommended (knee-point) "
           "epsilon, by model, target, and mechanism")

h2("Mechanism comparison: Laplace versus Gaussian")
para(
    "Laplace and Gaussian mechanisms produced significantly different macro F1 in 39 of "
    "60 tested model-epsilon combinations (65%, paired Wilcoxon p<0.05). These "
    "differences were concentrated in the non-linear models at low to moderate epsilon. "
    "For example, SVM at epsilon equal to 0.5 showed a difference of plus 0.4719 in macro "
    "F1 favoring Laplace (d=3.17, p<0.001), and the Multilayer Perceptron at epsilon equal "
    "to 0.75 showed a difference of plus 0.1468 (d=3.23, p<0.001), while Logistic "
    "Regression showed almost no mechanism sensitivity at any epsilon (difference under "
    "0.001 at nearly every level; Fig. 3, Table 3). This matches the pattern above: model "
    "architecture, not choice of DP mechanism, is the main driver of DP robustness for "
    "this task."
)
add_figure(f"{FIG}/figure2_mechanism_comparison.png",
           "Macro F1 under Laplace versus Gaussian DP mechanisms, by model architecture "
           "and privacy budget epsilon")

t3 = pd.read_csv('/tmp/table3_condensed.csv')
add_table(t3, "Laplace versus Gaussian mechanism comparison (paired Wilcoxon "
              "signed-rank test, Cohen's d), by model and privacy budget epsilon")

h2("Subgroup and intersectional fairness")

h2("Six-group (single-dimension) fairness")
para(
    "For Logistic Regression under Laplace DP, the single-dimension, six-group fairness "
    "gap (Fig. 4) held steady at 0.317 to 0.318 across every tested epsilon. "
    "Male_Diabetic was consistently the best-performing subgroup (F1 around 0.873) and "
    "Female_NonDiabetic was consistently the worst (F1 around 0.555; Table 4). A Friedman "
    "test confirmed this gap was statistically invariant across the full epsilon grid "
    "(p=0.32 under Laplace, p=0.49 under Gaussian; Table 6)."
)
add_figure(f"{FIG}/figure3_fairness_heatmap.png",
           "Six-group (single-dimension) subgroup fairness heatmap, Logistic Regression, "
           "Laplace mechanism")

t4 = pd.read_csv('/tmp/table4_condensed.csv')
add_table(t4, "Six-group subgroup macro F1, baseline F1, and DP impact, Logistic "
              "Regression, Laplace mechanism, selected privacy budgets")

h2("Eight-group intersectional fairness")
para(
    "Extending the same analysis to the three-way intersectional partition (sex by "
    "diabetes status by age band; Fig. 5) produced a substantially larger gap for "
    "Logistic Regression: 0.391 under Laplace and 0.415 under Gaussian, a 23.0% and 30.5% "
    "increase respectively over the corresponding six-group estimate (Table 5). This "
    "larger gap was also invariant across the full epsilon grid (Friedman p=0.24 Laplace, "
    "p=0.29 Gaussian; Table 6). This replicates and extends the single-mechanism, "
    "single-model finding that motivated this study: a coarse subgroup audit can "
    "materially underestimate the disparity revealed by an intersectional decomposition, "
    "at least for this model."
)
add_figure(f"{FIGE}/intersectional_fairness_heatmap_LogisticRegression_laplace.png",
           "Eight-group (three-way intersectional) subgroup fairness heatmap, Logistic "
           "Regression, Laplace mechanism")

h2("Does this generalize across architectures?")
para(
    "Repeating the same six-group and eight-group analyses for Random Forest, SVM, and "
    "the Multilayer Perceptron shows that neither the gap invariance nor the direction "
    "and size of intersectional underestimation seen for Logistic Regression is a general "
    "property of DP training (Fig. 6). Friedman tests reject invariance for all three "
    "non-linear models at both the six-group and eight-group level, under both "
    "mechanisms (all p<0.0001; Table 6). For these architectures, the fairness gap "
    "changes meaningfully as epsilon changes, rather than staying stable."
)
add_figure(f"{FIGE}/gap_invariance_all_models.png",
           "Eight-group intersectional fairness gap across the full privacy budget grid, "
           "by model architecture and DP mechanism")

t5 = pd.read_csv('/tmp/table5_6v8_comparison.csv')
t5.columns = ['Model','Mechanism','Mean 8-group gap','Mean 6-group gap','Mean underestimation (%)']
for c in ['Mean 8-group gap','Mean 6-group gap']:
    t5[c] = t5[c].round(4)
t5['Mean underestimation (%)'] = t5['Mean underestimation (%)'].round(2)
add_table(t5, "Mean intersectional (8-group) versus single-dimension (6-group) fairness "
              "gap and percentage underestimation, averaged across the full epsilon "
              "grid, by model and mechanism")

t6 = pd.read_csv('/tmp/table6_invariance.csv')
t6.columns = ['Model','Mechanism','6-group Friedman p','8-group Friedman p']
add_table(t6, "Friedman test p-values for fairness-gap invariance across the full "
              "privacy budget grid, six-group and eight-group schemes, by model and "
              "mechanism (p at or above 0.05 indicates invariance)")

para(
    "The size of the intersectional underestimation ranged from near zero (Random "
    "Forest, Laplace: plus 1.0% at epsilon equal to 2.0) to over 100% (Random Forest, "
    "Gaussian: plus 102.9%; Multilayer Perceptron, Gaussian: plus 182.8%), and reversed "
    "sign entirely for SVM under Gaussian noise (minus 54.4% at epsilon equal to 2.0) and "
    "the Multilayer Perceptron under Laplace noise (minus 13.4% at epsilon equal to 2.0). "
    "For some model and mechanism combinations, the eight-group intersectional gap was "
    "actually smaller than the six-group gap. This is not an error in the analysis. For "
    "SVM, the single-dimension age-band split alone (Age_over_60 against Age_under_50) "
    "already captured a very large disparity (macro F1 0.70 against 0.23 under Gaussian "
    "noise at epsilon equal to 2.0), and crossing age with sex and diabetes status "
    "partially averaged out that extreme contrast instead of sharpening it. No single "
    "rule held across all four architectures, neither \"intersectional audits always "
    "reveal larger disparities\" nor \"single-dimension audits are conservative.\""
)

h2("Renyi DP and zCDP accounting")
para(
    "Converting the evaluated pure-epsilon values to Renyi DP and rho-zCDP (Fig. 7) gives "
    "additional context for interpreting the epsilon equal to 1.0 to 2.0 operating range "
    "used above against other composition-based privacy accountants. For example, a pure "
    "epsilon equal to 1.0 corresponds to rho-zCDP equal to 0.5 and a Renyi DP epsilon of "
    "1.11 to 1.30 depending on the Renyi order alpha (Table 7). Model utility, measured as "
    "macro F1, was unaffected by this reparameterization, as expected, since it only "
    "reflects a different accounting of the same underlying noise mechanism."
)
add_figure(f"{FIG}/figure5_renyi_dp.png",
           "Renyi DP epsilon and rho-zCDP as a function of pure DP epsilon, across Renyi "
           "orders alpha")

t7 = pd.read_csv('/tmp/table7_condensed.csv')
add_table(t7, "Pure epsilon to Renyi DP and rho-zCDP conversion, selected epsilon and "
              "Renyi orders (Logistic Regression, Laplace mechanism)")

doc.save(OUT)
print("checkpoint: Results saved")

# ══════════════════════════════════════════════════════════════════════════
# DISCUSSION
# ══════════════════════════════════════════════════════════════════════════

h1("Discussion")

h2("Decoupling of privacy and fairness is a property of the model, not of DP itself")
para(
    "The central finding here is that the apparent decoupling of differential privacy "
    "from fairness structure, meaning stable macro F1 and a stable fairness gap across "
    "the full privacy budget range, holds only for Logistic Regression among the four "
    "architectures tested. For Random Forest, SVM, and the Multilayer Perceptron, both "
    "overall utility and the fairness gap itself varied significantly, and at times "
    "non-monotonically, with epsilon. A plausible explanation is that linear decision "
    "boundaries are comparatively insensitive to per-feature additive noise, since a "
    "linear model's prediction is a weighted sum that is fairly robust to zero-mean "
    "perturbation of individual features. [[CITE]]Non-linear models rely on feature "
    "interactions and thresholds that noise can shift unpredictably, and this kind of "
    "sensitivity to input perturbation has been described for tree-based and kernel "
    "methods elsewhere[[/CITE]], and these shifts do not necessarily affect every "
    "demographic subgroup's feature distribution in the same way."
)

h2("Implications for reporting DP-fairness findings")
para(
    "Because the disparate-impact and gap-invariance findings reported here, and by "
    "extension comparable findings reported elsewhere using a single model architecture, "
    "do not generalize across architectures, any claim that differential privacy does or "
    "does not harm fairness should be treated as conditional on the specific model "
    "tested. Clinical machine learning teams evaluating multiple candidate architectures, "
    "or migrating from one architecture to another during model iteration, cannot assume "
    "that a fairness audit performed under DP for one architecture transfers to another. "
    "Each architecture needs its own privacy-fairness characterization."
)

h2("Intersectionality cuts both ways")
para(
    "A coarser, single-dimension fairness audit can either underestimate the disparity "
    "revealed by a finer intersectional decomposition (Logistic Regression under both "
    "mechanisms; Random Forest and SVM under Laplace), or, contrary to what might be "
    "expected, overestimate it (SVM and the Multilayer Perceptron under Gaussian, at "
    "several epsilon values). This argues against a blanket rule such as always auditing "
    "at the most granular level available, or assuming single-dimension audits are "
    "conservative and therefore safe. Fairness audits should instead be run at multiple "
    "levels of granularity for the specific model actually being deployed, since neither "
    "the direction nor the size of the intersectional effect can be assumed in advance."
)

h2("Limitations")
para(
    "This study has several limitations. All analyses used a single dataset from a single "
    "national population, BRSET from Brazil, so generalizability to other populations, "
    "healthcare systems, or retinal imaging datasets is untested. DP noise was injected "
    "directly into standardized structured features rather than through gradient-level "
    "DP-SGD applied to raw images, so these findings apply specifically to feature-level "
    "DP on structured clinical metadata and should not be assumed to transfer to "
    "image-level DP training of convolutional or foundation models. The smallest "
    "intersectional subgroups (n=272 to 283) limit the statistical power of the most "
    "granular estimates. Only two mechanisms and four model families were tested. "
    "Finally, as a practical rather than scientific limitation, SVM training with "
    "probabilistic output enabled showed highly variable, occasionally very long, "
    "convergence times under heavy DP noise in this implementation, since an unbounded "
    "iteration limit was used. Other groups attempting to reproduce this experimental "
    "grid should plan for this."
)

h2("Future work")
para(
    "Future work should extend this architecture-comparison approach to more model "
    "families and datasets to see how broadly linear-model decoupling holds, and should "
    "look into the mechanistic link between DP noise scale and subgroup-specific feature "
    "distributions. A further direction is fairness-aware DP budget allocation, meaning "
    "assigning different per-subgroup or per-feature privacy budgets, as a possible "
    "mitigation for architectures where uniform noise injection produces unstable "
    "fairness effects."
)

# ══════════════════════════════════════════════════════════════════════════
# CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════

h1("Conclusions")
para(
    "In a structured-feature diabetic retinopathy classification task on the BRSET "
    "dataset, differential privacy and algorithmic fairness were decoupled, meaning "
    "stable utility and a stable fairness gap, only for Logistic Regression. Random "
    "Forest, SVM, and a Multilayer Perceptron all showed privacy-budget-dependent "
    "fairness effects that varied in direction and size. Intersectional, three-way "
    "fairness auditing produced materially different conclusions than a coarser "
    "single-dimension audit, but whether this intersectional analysis revealed a larger "
    "or smaller disparity depended on the model architecture and DP mechanism. Clinical "
    "machine learning deployments that use differential privacy should carry out "
    "architecture-specific fairness audits at multiple levels of subgroup granularity, "
    "rather than assuming findings from one model class, or from a single-dimension "
    "subgroup analysis, generalize to another."
)

# ══════════════════════════════════════════════════════════════════════════
# DECLARATIONS
# ══════════════════════════════════════════════════════════════════════════

h1("Declarations")

h2("Ethics approval and consent to participate")
para(
    "This study is a secondary analysis of the publicly available, de-identified BRSET "
    "dataset, accessed under a PhysioNet credentialed data use agreement. Data "
    "collection, de-identification, and informed consent were handled by the originating "
    "institution before release. No additional institutional ethical approval was needed "
    "for this secondary analysis."
)

h2("Consent for publication")
para("Not applicable. No individual person's identifiable data are presented in this manuscript.")

h2("Availability of data and materials")
para(
    "The BRSET dataset analyzed in this study is available through PhysioNet "
    "(https://physionet.org/content/brazilian-ophthalmological/) under a credentialed "
    "access agreement. Analysis code and result tables are available from the "
    "corresponding author on reasonable request."
)

h2("Competing interests")
para("The author declares no competing interests.")

h2("Funding")
para("[FUNDING STATEMENT -- please confirm: e.g. \"This research received no specific grant "
     "from any funding agency in the public, commercial, or not-for-profit sectors.\"]")

h2("Authors' contributions")
para(f"{AUTHOR_NAME} conceived the study, performed the analysis, and wrote the manuscript.")

h2("Acknowledgements")
para("Not applicable.")

doc.save(OUT)
print("FULL BMC DRAFT COMPLETE (no references section -- citations marked in red for manual sourcing)")

# ── Word counts and citation-marker count ────────────────────────────────────
paras_text = [p.text for p in doc.paragraphs]
abs_start = paras_text.index('Abstract') + 1
abs_end = next(i for i, p in enumerate(paras_text) if p.startswith('Keywords:'))
abstract_wc = len(' '.join(paras_text[abs_start:abs_end]).split())

bg_start = paras_text.index('Background')
concl_idx = paras_text.index('Conclusions')
body_text = ' '.join(t for t in paras_text[bg_start:concl_idx] if not t.startswith('Fig. ') and t != '')
body_wc = len(body_text.split())

n_cite_marks = 0
for p in doc.paragraphs:
    for r in p.runs:
        if r.font.color and r.font.color.rgb == CITE_COLOR and not r.italic:
            n_cite_marks += 1

print(f"Abstract word count: {abstract_wc}")
print(f"Body word count (Background through Conclusions): {body_wc}")
print(f"Figures: {fig_counter[0]}  Tables: {table_counter[0]}")
print(f"Citation-needed marked spans (red runs): {n_cite_marks}")

