#!/usr/bin/env python3
"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Frozen as of methodology-v2 Phase 7. Contains hard-coded numeric
results as literal manuscript prose (see
docs/audit/current_methodology_audit.md Sec 3.11) and reads from
outputs/figures, outputs/experiment_e_full paths that Phase 1
relocated to outputs/legacy_pre_methodology_v2/ (this script will
therefore fail to find its inputs if run as-is, by design -- it must
not be patched to point at the new legacy path and re-run, since its
numbers are already frozen/superseded). The corrected manuscript
source is manuscript/v2/.

Builds the new BRSET DP/fairness manuscript with inline figures/tables.
"""
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import shutil, os

BASE = "/Users/sil/Documents/brset_pipeline"
FIG = f"{BASE}/outputs/figures"
FIGE = f"{BASE}/outputs/experiment_e_full"
PUBDIR = f"{BASE}/outputs/publication"
FIGDIR = f"{PUBDIR}/figures_separate"
os.makedirs(FIGDIR, exist_ok=True)
OUT = f"{PUBDIR}/manuscript_blinded.docx"
TITLEPAGE_OUT = f"{PUBDIR}/title_page.docx"

TITLE_TEXT = (
    "Differential Privacy and Algorithmic Fairness Are Decoupled for Linear "
    "Models but Architecture-Dependent Otherwise: A Privacy-Utility-Fairness "
    "Evaluation on the BRSET Ophthalmological Dataset")
AUTHOR_NAME = "Silas Abudu"
AUTHOR_DEGREE = "[DEGREE(S) -- please confirm, e.g. MSc]"
AUTHOR_AFFIL = "Wisconsin International University College"
CORRESPONDING_CONTACT = "[CORRESPONDING AUTHOR EMAIL -- please supply]"

doc = Document()

# ── Global style ──────────────────────────────────────────────────────────────
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(11)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin = sec.bottom_margin = Inches(1)

fig_counter = [0]
table_counter = [0]

def h1(text):
    p = doc.add_heading(text, level=1)
    return p

def h2(text):
    p = doc.add_heading(text, level=2)
    return p

def para(text, italic=False, bold=False, size=11, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    r.bold = bold
    r.font.size = Pt(size)
    if align:
        p.alignment = align
    return p

def add_figure(path, caption, width_in=6.3):
    # ACI requires figures as standalone files, NOT embedded in the manuscript.
    # Extract/copy the source image to FIGDIR under its new sequential name,
    # and place only the callout + caption text in the document body.
    fig_counter[0] += 1
    n = fig_counter[0]
    ext = os.path.splitext(path)[1]
    dest = f"{FIGDIR}/Figure{n}{ext}"
    shutil.copyfile(path, dest)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"[Figure {n} near here]")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    cap2 = doc.add_paragraph()
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = cap2.add_run(f"Figure {n}. {caption}")
    r2.bold = True
    r2.font.size = Pt(10)
    return n

def add_table(df, caption, small=True):
    table_counter[0] += 1
    n = table_counter[0]
    cap = doc.add_paragraph()
    r = cap.add_run(f"Table {n}. {caption}")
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

def refnum(n):
    return f"[{n}]"

# ══════════════════════════════════════════════════════════════════════════
# TITLE / ABSTRACT / KEYWORDS
# ══════════════════════════════════════════════════════════════════════════

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run(TITLE_TEXT)
r.bold = True
r.font.size = Pt(15)
# NOTE: blinded body -- no author name or affiliation here by design (ACI double-blind review).
# See title_page.docx for identified authorship.

doc.add_paragraph()
h2("Abstract")

abstract_parts = [
    ("Background", "Differential privacy (DP) is increasingly used to protect patient data in "
     "clinical machine learning, but how it interacts with algorithmic fairness across "
     "demographic subgroups—especially at intersectional levels and across model "
     "architectures—is not well characterized."),
    ("Objectives", "To evaluate the privacy-utility-fairness trade-off of DP-trained diabetic "
     "retinopathy (DR) classifiers across four architectures, two DP mechanisms, and 15 "
     "privacy budgets, and to test whether an intersectional fairness analysis reveals "
     "disparities a coarser single-dimension analysis misses, and whether this generalizes "
     "across architectures."),
    ("Methods", "Logistic Regression, Random Forest, SVM, and a Multilayer Perceptron were "
     "trained to detect DR from structured BRSET features (n=14,280). Calibrated Laplace or "
     "Gaussian DP noise was injected into training features at 15 budgets (ε=0.1-10.0). "
     "Performance used 5×5 repeated stratified cross-validation (macro F1, bootstrap 95% "
     "CIs). Fairness was the max-minus-min macro-F1 gap across (a) six single-dimension "
     "subgroups and (b) eight intersectional subgroups (sex × diabetes × age band); gap "
     "invariance across ε was tested with Friedman tests."),
    ("Results", "Logistic Regression's macro F1 stayed flat across the ε range (utility loss "
     "≤0.1% at ε=0.1), while non-linear models degraded sharply at low ε (up to 61.8% loss "
     "for SVM). For Logistic Regression, the intersectional gap exceeded the single-dimension "
     "gap by 23-30% and was invariant across all 15 ε (Friedman p=0.24-0.82). This did not "
     "generalize: for Random Forest, SVM, and MLP, the gap varied significantly with ε (all "
     "p<0.0001), and the underestimation ranged from -54% to +183%, including sign reversals."),
    ("Conclusions", "Decoupling of DP from fairness structure holds only for linear models; "
     "non-linear architectures show unpredictable, privacy-budget-dependent fairness effects. "
     "Intersectional auditing yields materially different, architecture-dependent conclusions "
     "versus single-dimension analysis. Clinical DP deployments should audit fairness per "
     "model architecture rather than generalizing from one model class."),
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
p.add_run("Algorithmic Bias; Differential Privacy; Diabetic Retinopathy; Machine Learning; "
           "Healthcare Disparities")

doc.add_page_break()

print(f"Title/Abstract/Keywords written.")

# ══════════════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════════════

h1("1. Introduction")

para(
    "Deep learning-based screening for diabetic retinopathy (DR) from retinal fundus "
    "photographs has demonstrated specialist-level performance and is increasingly proposed "
    "as a scalable screening tool in settings with limited ophthalmology capacity [1]. "
    "Realizing this potential depends on the availability of large, demographically diverse, "
    "clinically annotated datasets; the BRSET dataset, comprising 16,266 retinal images from "
    "8,524 Brazilian patients with paired demographic and clinical metadata, was released to "
    "support exactly this kind of research [2]."
)
para(
    "Because retinal images and their associated clinical metadata are sensitive personal "
    "health information, any model trained on datasets like BRSET and deployed at scale must "
    "reconcile clinical utility with formal privacy guarantees. Differential privacy (DP) has "
    "become the dominant framework for such guarantees, offering a mathematically precise "
    "bound on how much any single patient's data can influence a model's output [3]. "
    "Practical DP training is now well supported by mechanisms such as DP-SGD [4] and open "
    "libraries such as diffprivlib [5], making DP-trained clinical classifiers increasingly "
    "feasible to deploy."
)
para(
    "However, DP's privacy guarantee is not free: injecting calibrated noise into training "
    "reduces model utility, and—critically—this utility cost is not necessarily distributed "
    "equally across patient subgroups. Bagdasaryan et al. showed that DP-SGD "
    "disproportionately degrades accuracy for underrepresented classes and subgroups in "
    "vision and language tasks, and that this disparity is larger under DP than without it "
    "[6]. Separately, and independent of DP, clinical machine learning has its own "
    "well-documented history of subgroup unfairness: Obermeyer et al. found that a widely "
    "deployed healthcare risk-prediction algorithm systematically underestimated the needs of "
    "Black patients because of a flawed cost-based proxy label [7], and subsequent work has "
    "argued for routine subgroup-level fairness auditing as a precondition for clinical "
    "deployment [8]."
)
para(
    "What remains unresolved is whether DP's disparate impact on fairness—demonstrated "
    "primarily on deep neural networks applied to images and text—generalizes to (a) other, "
    "non-neural model architectures commonly used on structured clinical/tabular data, and "
    "(b) finer-grained, intersectional subgroup definitions rather than the single-dimension "
    "splits typically used in fairness audits. Both questions matter in practice: clinical "
    "teams frequently choose among several candidate architectures for a given task, and "
    "patients belong simultaneously to multiple demographic categories whose intersection may "
    "carry disparities invisible to a single-dimension audit."
)
para(
    "This paper addresses both questions using the BRSET dataset's structured clinical and "
    "demographic features. We make three contributions: (1) a full privacy-utility "
    "characterization spanning four model architectures (Logistic Regression, Random Forest, "
    "SVM, and a Multilayer Perceptron), two canonical DP mechanisms (Laplace and Gaussian), "
    "and 15 privacy budgets; (2) a direct comparison of a coarse, single-dimension, six-group "
    "fairness analysis against a three-way intersectional, eight-group analysis under "
    "identical DP conditions, testing whether the finer decomposition reveals disparities the "
    "coarser one misses; and (3) critically, a test of whether any observed stability "
    "(\"gap invariance\") of the fairness gap across privacy budgets—a property with direct "
    "implications for how safely DP can be tuned post hoc without re-auditing fairness—is a "
    "general property of DP training, or an artifact specific to the model architecture used "
    "to demonstrate it."
)

# ══════════════════════════════════════════════════════════════════════════
# 2. RELATED WORK
# ══════════════════════════════════════════════════════════════════════════

h1("2. Related Work")

para(
    "Differential privacy provides a formal guarantee that a mechanism's output distribution "
    "changes negligibly with the addition or removal of any single individual's data, "
    "parameterized by a privacy budget ε (and, for approximate DP, a failure probability δ) "
    "[3]. The Laplace and Gaussian mechanisms calibrate additive noise to a query's "
    "sensitivity to achieve pure or approximate DP, respectively; Rényi DP (RDP) offers a "
    "tighter, more composable accounting framework built on Rényi divergence, with "
    "zero-concentrated DP (zCDP) as a closely related relaxation [9]. In deep learning, DP-SGD "
    "achieves DP by clipping per-example gradients and adding calibrated noise before each "
    "parameter update [4]; for structured/tabular data, an analogous approach is to inject "
    "calibrated noise directly into standardized training features, as implemented in "
    "open-source libraries such as diffprivlib [5], which we use here."
)
para(
    "A growing body of work shows that DP's accuracy cost is not uniform across subgroups. "
    "Bagdasaryan et al. demonstrated that DP-SGD-trained models lose disproportionately more "
    "accuracy on underrepresented classes and demographic subgroups than non-private models, "
    "across image classification and sentiment analysis tasks [6]. This established that "
    "\"privacy cost\" is itself a fairness-relevant quantity, not just an aggregate utility "
    "loss—but the finding was demonstrated on deep neural networks trained directly on raw "
    "images or text, leaving open whether the same disparate impact holds for classical "
    "architectures trained on structured, pre-engineered clinical features."
)
para(
    "Independent of DP, fairness auditing is already recognized as necessary for clinical "
    "machine learning. Obermeyer et al.'s analysis of a commercial healthcare risk-prediction "
    "algorithm found substantial racial bias driven by a cost-based proxy label, correctable "
    "only once the underlying label choice—not just the model—was reconsidered [7]. Rajkomar "
    "et al. subsequently outlined principles for auditing fairness in clinical ML pipelines, "
    "emphasizing subgroup-level evaluation as standard practice regardless of whether privacy "
    "mechanisms are involved [8]."
)
para(
    "Diabetic retinopathy screening is a natural setting to study these questions jointly: "
    "Gulshan et al. established that deep learning can detect referable DR from fundus "
    "photographs at a level comparable to ophthalmologists [1], and the BRSET dataset extends "
    "this line of work with a Brazilian, demographically annotated cohort that supports "
    "subgroup-level auditing beyond the largely US/UK-centric datasets used in prior DR-AI "
    "fairness work [2]."
)
para(
    "To our knowledge, no prior work has directly tested whether DP's fairness impact—or its "
    "apparent absence—generalizes across model architectures trained on the same task and "
    "data, nor whether a coarse, single-dimension subgroup audit systematically under- or "
    "over-estimates the disparity revealed by a finer, intersectional decomposition. We "
    "address both gaps directly."
)

doc.save(OUT)
print("checkpoint 2 saved (Intro + Related Work)")

# ══════════════════════════════════════════════════════════════════════════
# 3. MATERIALS AND METHODS
# ══════════════════════════════════════════════════════════════════════════

h1("3. Materials and Methods")

h2("3.1 Dataset")
para(
    "We used the BRSET dataset [2], restricted to records passing image quality control "
    "(n=14,280). Fifteen structured features were used: seven image-quality/anatomical "
    "indicators (vessels, macula, focus, illumination, image field, artifacts, optic disc "
    "integrity), two acquisition/demographic features (camera type, exam eye), patient age "
    "(min-max scaled), and five comorbidity/derived features (hypertension, hypothyroidism, "
    "hypercholesterolemia, insulin use, and number of diagnoses). The prediction target "
    "(DR_binary) indicates presence of any diabetic retinopathy versus none; DR severity "
    "grade (DR_SDRG) was deliberately excluded from the feature set as a direct proxy for the "
    "target that would otherwise cause label leakage. DR prevalence was 6.9%; 16.7% of the "
    "cohort was diabetic and 38.2% male (Table 1)."
)
para(
    "Ethical considerations: BRSET was accessed under a PhysioNet credentialed data use "
    "agreement. Data were de-identified and informed consent was obtained by the originating "
    "institution prior to release; as a secondary analysis of de-identified data, this study "
    "did not require additional institutional ethical approval."
)

t1 = pd.read_csv(f"{BASE}/outputs/tables/table1_dataset_characteristics.csv")
add_table(t1, "Dataset characteristics, BRSET post quality-control cohort (n=14,280).")

h2("3.2 Differential Privacy Mechanisms")
para(
    "Laplace and Gaussian DP mechanisms (diffprivlib [5]) were applied to standardized "
    "training features only; test features were never perturbed, consistent with a "
    "DP-at-training-time threat model. The total privacy budget ε was split evenly across "
    "the 15 features (per-feature ε = ε_total / 15); the Gaussian mechanism additionally used "
    "δ=1e-5. Fifteen ε levels were evaluated (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, "
    "2.5, 3.0, 4.0, 5.0, 7.5, 10.0), densely sampled in the clinically relevant 1.0-5.0 range, "
    "plus a non-private baseline."
)

h2("3.3 Model Architectures")
para(
    "Four architectures were evaluated with fixed hyperparameters across all DP conditions, "
    "to isolate the effect of privacy noise from confounding hyperparameter tuning: Logistic "
    "Regression (C=1.0, balanced class weights), Random Forest (100 trees, balanced class "
    "weights), SVM (RBF kernel, C=1.0, balanced class weights, probability estimates via "
    "internal 5-fold Platt scaling), and a Multilayer Perceptron (two hidden layers of 64 and "
    "32 units, early stopping)."
)

h2("3.4 Evaluation Protocol")
para(
    "Each (model, mechanism, ε) configuration was evaluated with 5×5 repeated stratified "
    "k-fold cross-validation (25 scores per configuration). Macro F1 was the primary metric, "
    "chosen over accuracy or weighted F1 given 6.9% DR prevalence; balanced accuracy and "
    "ROC-AUC were reported as secondary imbalance-robust metrics. Ninety-five percent "
    "confidence intervals used a 2,000-resample percentile bootstrap over the 25 CV scores. "
    "Utility loss was computed as the percentage macro F1 reduction relative to each model's "
    "own non-private baseline."
)

h2("3.5 Fairness Analysis: Single-Dimension vs. Intersectional")
para(
    "Two subgroup schemes were compared under identical DP conditions. The single-dimension "
    "scheme used six subgroups: male/female crossed with diabetic/non-diabetic status "
    "(four subgroups), plus two independently defined age bands (under 50, over 60), matching "
    "standard single-axis fairness audits. The intersectional scheme used eight three-way "
    "subgroups formed by crossing sex, diabetes status, and a binary age band (under 50 vs. "
    "50 and over), which exhaustively and disjointly partition the full cohort. For each "
    "scheme, the fairness gap was defined as the maximum-minus-minimum macro F1 across its "
    "subgroups, computed separately for each of the 4 models × 2 mechanisms × 15 ε "
    "combinations, plus baseline. Gap invariance across the ε grid was tested with Friedman's "
    "test (subgroups as blocks, ε levels as treatments; α=0.05), with a linear regression of "
    "gap on ε as a secondary check. The percentage underestimation of the six-group gap "
    "relative to the eight-group gap was computed as (gap₈ − gap₆) / gap₆ × 100%."
)

h2("3.6 Rényi DP and zCDP Accounting")
para(
    "To contextualize the cumulative privacy cost of the evaluated ε values under "
    "alternative composition frameworks, each pure-ε value was converted to Rényi DP at "
    "orders α ∈ {2, 4, 8, 16, 32, 64} and to ρ-zCDP using standard Laplace-mechanism "
    "conversion formulae [9]."
)

h2("3.7 Statistical Testing")
para(
    "Laplace-versus-Gaussian comparisons used paired Wilcoxon signed-rank tests on the 25 "
    "matched CV scores per (model, ε) combination, with Cohen's d effect sizes. Pairwise "
    "model comparisons at ε=1.0 used paired t-tests. All tests used α=0.05. All analyses were "
    "implemented in Python (scikit-learn, diffprivlib, SciPy); code and result tables are "
    "available in the accompanying analysis repository."
)

doc.save(OUT)
print("checkpoint 3 saved (Methods)")

# ══════════════════════════════════════════════════════════════════════════
# 4. RESULTS
# ══════════════════════════════════════════════════════════════════════════

h1("4. Results")

h2("4.1 Privacy-Utility Tradeoff Across Model Architectures")
para(
    "At baseline (no DP), the Multilayer Perceptron achieved the highest macro F1 "
    "(0.7522, 95% CI [0.7410, 0.7630]), followed by Random Forest (0.6881 [0.6827, 0.6939]), "
    "Logistic Regression (0.6856 [0.6828, 0.6886]), and SVM (0.6504 [0.6426, 0.6579]). "
    "Robustness to DP noise, however, diverged sharply by architecture (Figure 1). Logistic "
    "Regression's macro F1 was essentially unchanged across the entire ε range—even at the "
    "smallest tested budget, ε=0.1, utility loss was −0.01% (F1=0.6857)—whereas SVM lost "
    "61.8% of its macro F1 at ε=0.1 (F1=0.2483) and the MLP lost 35.8% (F1=0.4829). Both "
    "non-linear models recovered toward their baseline only as ε approached 10 (utility loss "
    "of 0.45% for MLP and −6.66% for Random Forest, the latter within CI-consistent noise of "
    "zero)."
)
add_figure(f"{FIG}/figure1_privacy_utility_tradeoff.png",
           "Macro F1 versus privacy budget ε (Laplace mechanism), by model architecture, "
           "DR_binary target.")
para(
    "At ε=2.0—a commonly used operating point in the DP literature—Logistic Regression was "
    "the best-performing model under Laplace noise (F1=0.6856, 0.00% utility loss), despite "
    "being outperformed by both the MLP and Random Forest in the non-private setting "
    "(Table 2). This establishes linear models as disproportionately robust to per-feature DP "
    "noise in this structured/tabular setting, consistent with linear decision boundaries "
    "being less sensitive to feature-level perturbation than the higher-order feature "
    "interactions exploited by tree ensembles, kernel methods, and neural networks."
)

t2 = pd.read_csv('/tmp/table2_condensed.csv')
add_table(t2, "Macro F1, AUC, precision, recall, and utility loss by model and privacy "
              "budget ε (Laplace mechanism, DR_binary target).")

para(
    "The utility-privacy area-under-curve analysis (Figure 2) summarizes this same pattern "
    "across the full ε grid and both mechanisms: Logistic Regression's tradeoff curve is "
    "nearly flat, while the non-linear models show a pronounced \"knee\" below which utility "
    "collapses."
)
add_figure(f"{FIG}/figure6_utility_privacy_auc.png",
           "Utility-privacy tradeoff area-under-curve and recommended (knee-point) ε, by "
           "model, target, and mechanism.")

h2("4.2 Mechanism Comparison: Laplace versus Gaussian")
para(
    "Laplace and Gaussian mechanisms produced significantly different macro F1 in 39 of 60 "
    "tested (model, ε) combinations (65%, paired Wilcoxon p<0.05). These differences "
    "concentrated in the non-linear models at low-to-moderate ε—for example, SVM at ε=0.5 "
    "showed ΔF1=+0.4719 favoring Laplace (d=3.17, p<0.001), and the MLP at ε=0.75 showed "
    "ΔF1=+0.1468 (d=3.23, p<0.001)—while Logistic Regression showed negligible mechanism "
    "sensitivity throughout (|ΔF1|<0.001 at nearly all ε; Figure 3, Table 3). This reinforces "
    "the pattern from Section 4.1: model architecture, not DP mechanism choice, is the "
    "primary determinant of DP robustness for this task."
)
add_figure(f"{FIG}/figure2_mechanism_comparison.png",
           "Macro F1 under Laplace versus Gaussian DP mechanisms, by model architecture and "
           "privacy budget ε.")

t3 = pd.read_csv('/tmp/table3_condensed.csv')
add_table(t3, "Laplace versus Gaussian mechanism comparison (paired Wilcoxon signed-rank "
              "test, Cohen's d), by model and privacy budget ε.")

h2("4.3 Subgroup and Intersectional Fairness")

h2("4.3.1 Six-Group (Single-Dimension) Fairness")
para(
    "For Logistic Regression under Laplace DP, the single-dimension, six-group fairness gap "
    "(Figure 4) was stable at 0.317-0.318 across every tested ε, with Male_Diabetic "
    "consistently the best-performing subgroup (F1≈0.873) and Female_NonDiabetic consistently "
    "the worst (F1≈0.555; Table 4). A Friedman test confirmed this gap was statistically "
    "invariant across the full ε grid (p=0.32 under Laplace, p=0.49 under Gaussian; Table 6)."
)
add_figure(f"{FIG}/figure3_fairness_heatmap.png",
           "Six-group (single-dimension) subgroup fairness heatmap, Logistic Regression, "
           "Laplace mechanism.")

t4 = pd.read_csv('/tmp/table4_condensed.csv')
add_table(t4, "Six-group subgroup macro F1, baseline F1, and DP impact, Logistic Regression, "
              "Laplace mechanism, selected privacy budgets.")

h2("4.3.2 Eight-Group Intersectional Fairness")
para(
    "Extending the identical analysis to the three-way intersectional partition (sex × "
    "diabetes status × age band; Figure 5) revealed a substantially larger gap for Logistic "
    "Regression: 0.391 under Laplace and 0.415 under Gaussian—a 23.0% and 30.5% increase, "
    "respectively, over the corresponding six-group estimate (Table 5)—and this larger gap "
    "was likewise invariant across the full ε grid (Friedman p=0.24 Laplace, p=0.29 Gaussian; "
    "Table 6). This replicates and extends the single-mechanism, single-model finding that "
    "motivated this study: a coarse subgroup audit can materially underestimate the true "
    "disparity revealed by an intersectional decomposition, at least for this model."
)
add_figure(f"{FIGE}/intersectional_fairness_heatmap_LogisticRegression_laplace.png",
           "Eight-group (three-way intersectional) subgroup fairness heatmap, Logistic "
           "Regression, Laplace mechanism.")

h2("4.3.3 Does This Generalize Across Architectures?")
para(
    "Critically, repeating the identical six-group and eight-group analyses for Random "
    "Forest, SVM, and the MLP shows that neither the gap invariance nor the direction and "
    "magnitude of intersectional underestimation observed for Logistic Regression is a "
    "general property of DP training (Figure 6). Friedman tests reject invariance for all "
    "three non-linear models at both the six-group and eight-group level, under both "
    "mechanisms (all p<0.0001; Table 6)—for these architectures, the fairness gap changes "
    "meaningfully as ε varies, rather than remaining stable."
)
add_figure(f"{FIGE}/gap_invariance_all_models.png",
           "Eight-group intersectional fairness gap across the full privacy budget grid, "
           "by model architecture and DP mechanism.")

t5 = pd.read_csv('/tmp/table5_6v8_comparison.csv')
t5.columns = ['Model','Mechanism','Mean 8-group gap','Mean 6-group gap','Mean underestimation (%)']
for c in ['Mean 8-group gap','Mean 6-group gap']:
    t5[c] = t5[c].round(4)
t5['Mean underestimation (%)'] = t5['Mean underestimation (%)'].round(2)
add_table(t5, "Mean intersectional (8-group) versus single-dimension (6-group) fairness gap "
              "and percentage underestimation, averaged across the full ε grid, by model and "
              "mechanism.")

t6 = pd.read_csv('/tmp/table6_invariance.csv')
t6.columns = ['Model','Mechanism','6-group Friedman p','8-group Friedman p']
add_table(t6, "Friedman test p-values for fairness-gap invariance across the full privacy "
              "budget grid, six-group and eight-group schemes, by model and mechanism "
              "(p≥0.05 indicates invariance).")

para(
    "The magnitude of intersectional underestimation ranged from near-zero (Random Forest, "
    "Laplace: +1.0% at ε=2.0) to over 100% (Random Forest, Gaussian: +102.9%; MLP, Gaussian: "
    "+182.8%), and reversed sign entirely for SVM under Gaussian noise (−54.4% at ε=2.0) and "
    "the MLP under Laplace noise (−13.4% at ε=2.0)—meaning that for some model/mechanism "
    "combinations, the eight-group intersectional gap was actually smaller than the six-group "
    "gap. This is not an artifact: for SVM, the single-dimension age-band split alone "
    "(Age_over_60 vs. Age_under_50) already captured a very large disparity (macro F1 0.70 "
    "vs. 0.23 under Gaussian noise at ε=2.0); further crossing age with sex and diabetes "
    "status partially averaged out this extreme contrast rather than sharpening it. No "
    "single rule—\"intersectional audits always reveal larger disparities\" or \"single-"
    "dimension audits are conservative\"—held across all four architectures."
)

h2("4.4 Rényi DP and zCDP Accounting")
para(
    "Converting the evaluated pure-ε values to Rényi DP and ρ-zCDP (Figure 7) provides "
    "additional context for interpreting the ε=1.0-2.0 operating range used in Sections "
    "4.1-4.3 against alternative composition-based privacy accountants. For example, a pure "
    "ε=1.0 corresponds to ρ-zCDP=0.5 and a Rényi DP epsilon of 1.11-1.30 depending on the "
    "Rényi order α (Table 7); model utility (macro F1) was, as expected, unaffected by this "
    "reparameterization, since it reflects only an alternative accounting of the same "
    "underlying noise mechanism."
)
add_figure(f"{FIG}/figure5_renyi_dp.png",
           "Rényi DP epsilon and ρ-zCDP as a function of pure DP epsilon, across Rényi "
           "orders α.")

t7 = pd.read_csv('/tmp/table7_condensed.csv')
add_table(t7, "Pure ε to Rényi DP and ρ-zCDP conversion, selected ε and Rényi orders "
              "(Logistic Regression, Laplace mechanism).")

doc.save(OUT)
print("checkpoint 4 saved (Results)")

# ══════════════════════════════════════════════════════════════════════════
# 5. DISCUSSION
# ══════════════════════════════════════════════════════════════════════════

h1("5. Discussion")

h2("5.1 Decoupling of Privacy and Fairness Is a Property of the Model, Not of DP Itself")
para(
    "Our central finding is that the apparent \"decoupling\" of differential privacy from "
    "fairness structure—stable macro F1 and a stable fairness gap across the full privacy "
    "budget range—holds only for Logistic Regression among the four architectures tested. "
    "For Random Forest, SVM, and the MLP, both overall utility and the fairness gap itself "
    "varied significantly, and sometimes non-monotonically, with ε. A plausible mechanistic "
    "explanation is that linear decision boundaries are comparatively insensitive to "
    "per-feature additive noise, since a linear model's prediction is a weighted sum robust "
    "to zero-mean perturbation of individual features, whereas non-linear models rely on "
    "feature interactions and thresholds that noise can shift unpredictably—and these shifts "
    "need not affect every demographic subgroup's feature distribution equally."
)

h2("5.2 Implications for Reporting DP-Fairness Findings")
para(
    "Because the disparate-impact and gap-invariance findings reported here (and, by "
    "extension, comparable findings reported elsewhere using a single model architecture) do "
    "not generalize across architectures, any claim that \"differential privacy does/does not "
    "harm fairness\" should be understood as conditional on the specific model tested. "
    "Clinical machine learning teams evaluating multiple candidate architectures—or migrating "
    "from one architecture to another during model iteration—cannot assume a fairness audit "
    "performed under DP for one architecture transfers to another; each architecture "
    "requires its own privacy-fairness characterization."
)

h2("5.3 Intersectionality Cuts Both Ways")
para(
    "A coarser, single-dimension fairness audit can either underestimate (Logistic "
    "Regression, both mechanisms; Random Forest and SVM under Laplace) or, contrary to "
    "intuition, overestimate (SVM and MLP under Gaussian, at several ε) the disparity "
    "revealed by a finer intersectional decomposition. This argues against a blanket "
    "methodological rule such as \"always audit at the most granular level available\" or "
    "\"single-dimension audits are conservative and therefore safe.\" Instead, fairness "
    "audits should be run at multiple levels of granularity for the specific model actually "
    "being deployed, since neither the direction nor the magnitude of the intersectional "
    "effect can be assumed in advance."
)

h2("5.4 Limitations")
para(
    "This study has several limitations. First, all analyses used a single dataset from a "
    "single national population (BRSET, Brazil); generalizability to other populations, "
    "healthcare systems, or retinal imaging datasets is untested. Second, DP noise was "
    "injected directly into standardized structured features rather than via gradient-level "
    "DP-SGD applied to raw images; our findings pertain specifically to feature-level DP on "
    "structured clinical metadata and should not be assumed to transfer to image-level DP "
    "training of convolutional or foundation models. Third, the smallest intersectional "
    "subgroups (n=272-283) limit the statistical power of the most granular estimates, and "
    "results for these subgroups should be interpreted with appropriate caution despite "
    "bootstrap confidence intervals. Fourth, only two mechanisms and four model families were "
    "tested; other architectures (e.g., gradient boosting, transformer-based tabular models) "
    "were not evaluated. Finally, we note as a practical, non-scientific limitation that SVM "
    "training with probabilistic output enabled exhibited highly variable, occasionally very "
    "long, convergence times under heavy DP noise in our implementation (using an unbounded "
    "iteration limit)—a computational consideration for other groups attempting to reproduce "
    "this full experimental grid."
)

h2("5.5 Future Work")
para(
    "Future work should extend this architecture-comparison approach to additional model "
    "families and datasets to establish how broadly \"linear-model decoupling\" holds, and "
    "should investigate the mechanistic link between DP noise scale and subgroup-specific "
    "feature distributions to explain the non-monotonic gap behavior observed for non-linear "
    "models. A further direction is fairness-aware DP budget allocation—assigning "
    "differential per-subgroup or per-feature privacy budgets—as a potential mitigation for "
    "architectures where uniform noise injection produces unstable fairness effects."
)

# ══════════════════════════════════════════════════════════════════════════
# 6. CONCLUSION
# ══════════════════════════════════════════════════════════════════════════

h1("6. Conclusion")
para(
    "In a structured-feature diabetic retinopathy classification task on the BRSET dataset, "
    "differential privacy and algorithmic fairness were decoupled—stable utility, stable "
    "fairness gap—only for Logistic Regression; Random Forest, SVM, and a Multilayer "
    "Perceptron all showed privacy-budget-dependent fairness effects that varied in direction "
    "and magnitude. Intersectional (three-way) fairness auditing produced materially "
    "different conclusions than a coarser single-dimension audit, but whether this "
    "intersectional analysis revealed a larger or smaller disparity depended on the model "
    "architecture and DP mechanism. We recommend that clinical machine learning deployments "
    "using differential privacy conduct architecture-specific fairness audits at multiple "
    "levels of subgroup granularity, rather than assuming findings from one model class, or "
    "from a single-dimension subgroup analysis, generalize to another."
)

# ══════════════════════════════════════════════════════════════════════════
# REFERENCES
# ══════════════════════════════════════════════════════════════════════════

doc.add_page_break()
h1("References")

references = [
    "Gulshan V, Peng L, Coram M, et al. Development and validation of a deep learning "
    "algorithm for detection of diabetic retinopathy in retinal fundus photographs. "
    "JAMA. 2016;316(22):2402-2410.",

    "Nakayama LF, Goncalves M, Zago Ribeiro L, et al. A Brazilian multilabel "
    "ophthalmological dataset (BRSET). PhysioNet. Published 2024. "
    "doi:10.13026/1pht-2b69.",

    "Dwork C, Roth A. The algorithmic foundations of differential privacy. Found Trends "
    "Theor Comput Sci. 2014;9(3-4):211-407.",

    "Abadi M, Chu A, Goodfellow I, et al. Deep learning with differential privacy. In: "
    "Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications "
    "Security; 2016:308-318.",

    "Holohan N, Braghin S, Mac Aonghusa P, Levacher K. Diffprivlib: the IBM "
    "differential privacy library. arXiv. Preprint posted online 2019. "
    "arXiv:1907.02444.",

    "Bagdasaryan E, Poursaeed O, Shmatikov V. Differential privacy has disparate "
    "impact on model accuracy. In: Advances in Neural Information Processing Systems "
    "(NeurIPS). 2019;32:15453-15462.",

    "Obermeyer Z, Powers B, Vogeli C, Mullainathan S. Dissecting racial bias in an "
    "algorithm used to manage the health of populations. Science. "
    "2019;366(6464):447-453.",

    "Rajkomar A, Hardt M, Howell MD, Corrado G, Chin MH. Ensuring fairness in machine "
    "learning to advance health equity. Ann Intern Med. 2018;169(12):866-872.",

    "Mironov I. Rényi differential privacy. In: Proceedings of the 30th IEEE Computer "
    "Security Foundations Symposium (CSF). 2017:263-275.",
]
for i, ref in enumerate(references, 1):
    p = doc.add_paragraph()
    p.add_run(f"{i}. {ref}")
    p.paragraph_format.space_after = Pt(4)

# ══════════════════════════════════════════════════════════════════════════
# POST-PROCESS: convert [n] bracket citations to AMA-style superscript numerals
# (skip the References section itself, which uses "N. Author..." numbering)
# ══════════════════════════════════════════════════════════════════════════
import re
refs_heading_seen = [False]
for p in doc.paragraphs:
    if p.text.strip() == "References":
        refs_heading_seen[0] = True
    if refs_heading_seen[0]:
        continue
    for run in list(p.runs):
        text = run.text
        if not re.search(r"\[\d+(?:,\s*\d+)*\]", text):
            continue
        parts = re.split(r"(\[\d+(?:,\s*\d+)*\])", text)
        bold, italic, size, font_name = run.bold, run.italic, run.font.size, run.font.name
        # remove the original run, rebuild as split runs at the same position
        run._element.getparent().remove(run._element)
        for part in parts:
            if not part:
                continue
            m = re.match(r"\[(\d+(?:,\s*\d+)*)\]", part)
            new_run = p.add_run(m.group(1).replace(", ", ",") if m else part)
            new_run.bold = bold
            new_run.italic = italic
            if size:
                new_run.font.size = size
            if font_name:
                new_run.font.name = font_name
            if m:
                new_run.font.superscript = True

doc.save(OUT)
print("checkpoint 5 saved (Discussion + Conclusion + References) -- FULL DRAFT COMPLETE")

# ══════════════════════════════════════════════════════════════════════════
# SEPARATE TITLE PAGE (identified -- kept out of the blinded manuscript body)
# ══════════════════════════════════════════════════════════════════════════
tp = Document()
tstyle = tp.styles['Normal']
tstyle.font.name = 'Times New Roman'
tstyle.font.size = Pt(11)
tsec = tp.sections[0]
tsec.left_margin = tsec.right_margin = Inches(1)
tsec.top_margin = tsec.bottom_margin = Inches(1)

ttitle = tp.add_paragraph()
ttitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
rt = ttitle.add_run(TITLE_TEXT)
rt.bold = True
rt.font.size = Pt(15)

tp.add_paragraph()
tauthor = tp.add_paragraph()
tauthor.alignment = WD_ALIGN_PARAGRAPH.CENTER
ra = tauthor.add_run(f"{AUTHOR_NAME}, {AUTHOR_DEGREE}")
ra.font.size = Pt(12)

taffil = tp.add_paragraph()
taffil.alignment = WD_ALIGN_PARAGRAPH.CENTER
raf = taffil.add_run(AUTHOR_AFFIL)
raf.italic = True

tp.add_paragraph()
tcorr = tp.add_paragraph()
rc = tcorr.add_run("Corresponding author: ")
rc.bold = True
tcorr.add_run(f"{AUTHOR_NAME}. {AUTHOR_AFFIL}. Email: {CORRESPONDING_CONTACT}")

tp.add_paragraph()
tword = tp.add_paragraph()
tword.add_run(
    "Word count (abstract): [see manuscript]    Word count (body text): [see manuscript]    "
    f"Figures: {fig_counter[0]}    Tables: {table_counter[0]}"
)

tp.save(TITLEPAGE_OUT)
print(f"Title page saved: {TITLEPAGE_OUT}")

# Word count
full_text = []
for p in doc.paragraphs:
    full_text.append(p.text)
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            full_text.append(cell.text)
wc = len(" ".join(full_text).split())
print(f"Approximate total word count (incl. tables): {wc}")
print(f"Figures: {fig_counter[0]}  Tables: {table_counter[0]}")
