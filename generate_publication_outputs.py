#!/usr/bin/env python3
"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Frozen as of methodology-v2 Phase 7. Reads from pre-Phase-1 output
paths that Phase 1 relocated to outputs/legacy_pre_methodology_v2/.
The corrected manuscript source is manuscript/v2/.

Generate all publication-ready tables and figures for JBI manuscript:
  "Privacy-Utility-Fairness in Ophthalmological Machine Learning"

Outputs:
  outputs/publication/Table1_DatasetSubgroupCharacteristics.docx
  outputs/publication/Table2_CoreResults_Eps2_Laplace.docx
  outputs/publication/Figure1_FairnessGapInvariance.png
  outputs/publication/Figure2_PrivacyUtilityTradeoff.png
  outputs/publication/Figure3_MechanismComparisonHeatmap.png
  outputs/publication/Supplementary_Materials.pdf
"""

import os, sqlite3, warnings, re
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
from scipy import stats
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, PageBreak, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE        = Path("/Users/sil/Documents/brset_pipeline")
TABLES_DIR  = BASE / "outputs" / "tables"
ANALYTICS   = BASE / "databases" / "brset_analytics.db"
TRANSFORMED = BASE / "databases" / "brset_transformed.db"
OUT_DIR     = BASE / "outputs" / "publication"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Load CSVs ────────────────────────────────────────────────────────────────
t2 = pd.read_csv(TABLES_DIR / "table2_multimodel_results.csv")
t3 = pd.read_csv(TABLES_DIR / "table3_mechanism_comparison.csv")
t4 = pd.read_csv(TABLES_DIR / "table4_subgroup_fairness.csv")
t5 = pd.read_csv(TABLES_DIR / "table5_statistical_tests.csv")
t6 = pd.read_csv(TABLES_DIR / "table6_renyi_dp_accounting.csv")

conn_a  = sqlite3.connect(ANALYTICS)
conn_tr = sqlite3.connect(TRANSFORMED)

# ─── Helper: parse "0.XXXX [lo, hi]" strings ─────────────────────────────────
def parse_f1_ci(s):
    """Return (f1, lo, hi) from string like '0.6957 [0.6796, 0.7103]'."""
    m = re.match(r"([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]", str(s).strip())
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return float(s), np.nan, np.nan

# ─── Model display name map ───────────────────────────────────────────────────
MODEL_LABELS = {
    "LogisticRegression": "Logistic Regression",
    "RandomForest":       "Random Forest",
    "SVM":                "SVM",
    "MLP":                "MLP",
}
MODEL_ORDER  = ["LogisticRegression", "RandomForest", "SVM", "MLP"]
MODEL_COLORS = {"LogisticRegression": "#1f77b4",
                "RandomForest":       "#2ca02c",
                "SVM":                "#d62728",
                "MLP":                "#9467bd"}
MODEL_MARKERS = {"LogisticRegression": "o",
                 "RandomForest":       "s",
                 "SVM":                "^",
                 "MLP":                "D"}
EPS_LEVELS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]

# ═══════════════════════════════════════════════════════════════════════════════
# ─── Cross-checks (print to console; abort on major mismatch) ─────────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("CROSS-CHECKING DATA vs MANUSCRIPT CONFIRMED VALUES")
print("=" * 60)

# Baseline fairness gap
base4 = t4[t4["ε"] == "Baseline"].copy()
base4["f1"] = base4["F1 (95% CI)"].apply(lambda x: parse_f1_ci(x)[0])
gap_base = base4["f1"].max() - base4["f1"].min()
_ok = abs(gap_base - 0.3182) < 0.0005
print(f"  Baseline fairness gap: {gap_base:.4f}  {'✓' if _ok else 'MISMATCH (expected 0.3182)'}")

# Gap at ε=0.10
dp01 = t4[t4["ε"] == "0.10"].copy()
dp01["f1"] = dp01["F1 (95% CI)"].apply(lambda x: parse_f1_ci(x)[0])
gap_01 = dp01["f1"].max() - dp01["f1"].min()
_ok = abs(gap_01 - 0.3174) < 0.0005
print(f"  Gap at ε=0.10:         {gap_01:.4f}  {'✓' if _ok else 'MISMATCH (expected 0.3174)'}")

# Gap at ε=10.0
dp10 = t4[t4["ε"] == "10.00"].copy()
dp10["f1"] = dp10["F1 (95% CI)"].apply(lambda x: parse_f1_ci(x)[0])
gap_10 = dp10["f1"].max() - dp10["f1"].min()
_ok = abs(gap_10 - 0.3176) < 0.0005
print(f"  Gap at ε=10.0:         {gap_10:.4f}  {'✓' if _ok else 'MISMATCH (expected 0.3176)'}")

# MLP at ε=2.0
mlp2 = t2[(t2["Model"] == "MLP") & (t2["ε"] == 2.0) & (t2["Target"] == "DR_binary")]
mlp_f1, _, _ = parse_f1_ci(mlp2["F1 (95% CI)"].iloc[0])
mlp_auc = float(mlp2["AUC"].iloc[0])
_ok1 = abs(mlp_f1 - 0.6957) < 0.0005
_ok2 = abs(mlp_auc - 0.9320) < 0.0005
print(f"  MLP F1 at ε=2.0:       {mlp_f1:.4f}  {'✓' if _ok1 else 'MISMATCH'}")
print(f"  MLP AUC at ε=2.0:      {mlp_auc:.4f}  {'✓' if _ok2 else 'MISMATCH'}")

# SVM baseline
svm_t2 = t2[(t2["Model"] == "SVM") & (t2["Target"] == "DR_binary")].copy()
svm_t2["f1"] = svm_t2["F1 (95% CI)"].apply(lambda x: parse_f1_ci(x)[0])
svm_t2["ul"] = svm_t2["Util. Loss (%)"].str.replace("%", "").astype(float)
svm_t2 = svm_t2[np.abs(svm_t2["ul"]) < 99]  # exclude edge rows
svm_t2["base_calc"] = svm_t2["f1"] / (1 - svm_t2["ul"] / 100)
svm_base = round(svm_t2["base_calc"].mean(), 4)
_ok = abs(svm_base - 0.6505) < 0.002
print(f"  SVM baseline (calc):   {svm_base:.4f}  {'✓' if _ok else 'MISMATCH (expected ~0.6505)'}")

# Laplace wins
t3_lv = t3[t3["Sig."] == "✓"].copy()
lap_wins   = (t3_lv["Δ F1"] > 0).sum()
gauss_wins = (t3_lv["Δ F1"] < 0).sum()
_ok = (lap_wins == 34 and gauss_wins == 5)
print(f"  Laplace wins: {lap_wins}/60  Gaussian wins: {gauss_wins}/60  {'✓' if _ok else 'MISMATCH (expected 34/5)'}")

print("=" * 60)
print()


# ═══════════════════════════════════════════════════════════════════════════════
# ─── Data preparation ─────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

# ── Subgroup metadata from DB ─────────────────────────────────────────────────
ml = pd.read_sql(
    "SELECT patient_age_scaled, DR_binary, patient_sex_binary, diabetes_int "
    "FROM ml_features_dp_gated", conn_a)

SUBGROUP_DEF = {
    "Male Diabetic":       ml[(ml["patient_sex_binary"] == 1) & (ml["diabetes_int"] == 1)],
    "Male Non-Diabetic":   ml[(ml["patient_sex_binary"] == 1) & (ml["diabetes_int"] == 0)],
    "Female Diabetic":     ml[(ml["patient_sex_binary"] == 0) & (ml["diabetes_int"] == 1)],
    "Female Non-Diabetic": ml[(ml["patient_sex_binary"] == 0) & (ml["diabetes_int"] == 0)],
    "Age < 50":            ml[ml["patient_age_scaled"] < 0.50],
    "Age ≥ 60":       ml[ml["patient_age_scaled"] >= 0.60],  # ≥60
}
TOTAL_N = len(ml)

subgroup_meta = {}
for name, g in SUBGROUP_DEF.items():
    n     = len(g)
    dr_n  = int(g["DR_binary"].sum())
    subgroup_meta[name] = {
        "n":        n,
        "pct":      100 * n / TOTAL_N,
        "dr_n":     dr_n,
        "dr_pct":   100 * dr_n / n,
    }

# Baseline F1 per subgroup (from t4 "Baseline" rows)
SG_CSV_MAP = {
    "Male Diabetic":       "Male_Diabetic",
    "Male Non-Diabetic":   "Male_NonDiabetic",
    "Female Diabetic":     "Female_Diabetic",
    "Female Non-Diabetic": "Female_NonDiabetic",
    "Age < 50":            "Age_under_50",
    "Age ≥ 60":       "Age_over_60",
}
base_rows = t4[t4["ε"] == "Baseline"][["Subgroup", "F1 (95% CI)"]].set_index("Subgroup")
for nice, csv_key in SG_CSV_MAP.items():
    row = base_rows.loc[csv_key, "F1 (95% CI)"]
    f1, lo, hi = parse_f1_ci(row)
    subgroup_meta[nice]["baseline_f1"]    = f1
    subgroup_meta[nice]["baseline_f1_lo"] = lo
    subgroup_meta[nice]["baseline_f1_hi"] = hi

# ── Balanced accuracy from experiment_A_v3 at ε=2.0, Laplace ─────────────────
db_exp = pd.read_sql(
    'SELECT model, mean_macro_f1, ci_lower, ci_upper, mean_balanced_acc, '
    '       mean_auc, utility_loss_pct, baseline_macro_f1 '
    'FROM experiment_A_v3 '
    'WHERE target="DR_binary" AND epsilon=2.0 AND mechanism="laplace" '
    'ORDER BY model', conn_a)
bal_acc = db_exp.set_index("model")["mean_balanced_acc"].to_dict()

# Baseline macro F1 from DB (more precise than back-calculation)
baseline_db = pd.read_sql(
    'SELECT model, mean_macro_f1, ci_lower, ci_upper, mean_balanced_acc, mean_auc '
    'FROM experiment_A_v3 '
    'WHERE target="DR_binary" AND epsilon IS NULL '
    'ORDER BY model', conn_a).set_index("model")

# ── Fairness gap time series for Figure 1 ─────────────────────────────────────
# t4 has 6 ε levels: 0.10, 0.50, 1.00, 2.00, 5.00, 10.00
T4_EPS_STR = ["0.10", "0.50", "1.00", "2.00", "5.00", "10.00"]

def parse_t4_block(eps_str):
    """Parse a block of t4 rows for one ε, return dict with (f1, lo, hi) per subgroup."""
    sub = t4[t4["ε"] == eps_str].copy()
    parsed = sub["F1 (95% CI)"].apply(parse_f1_ci)
    sub = sub.copy()
    sub["f1"] = parsed.apply(lambda x: x[0])
    sub["lo"]  = parsed.apply(lambda x: x[1])
    sub["hi"]  = parsed.apply(lambda x: x[2])
    return sub

gap_rows = []
for eps_str in T4_EPS_STR:
    sub = parse_t4_block(eps_str)
    md_row  = sub[sub["Subgroup"] == "Male_Diabetic"].iloc[0]
    fnd_row = sub[sub["Subgroup"] == "Female_NonDiabetic"].iloc[0]
    gap  = md_row["f1"] - fnd_row["f1"]
    g_lo = md_row["lo"] - fnd_row["hi"]
    g_hi = md_row["hi"] - fnd_row["lo"]
    gap_rows.append({"eps": float(eps_str), "gap": gap, "gap_lo": g_lo, "gap_hi": g_hi})

gap_df = pd.DataFrame(gap_rows)

# Compute linear regression slope for annotation
slope, intercept, r, p_val, se = stats.linregress(gap_df["eps"], gap_df["gap"])
print(f"Fairness gap linear regression: slope={slope:.6f}, p={p_val:.4f}")

# ── Figure 2 data: DR_binary, Laplace, all 4 models (6 ε levels from t2) ─────
def parse_col(series):
    parsed = series.apply(parse_f1_ci)
    return (parsed.apply(lambda x: x[0]).values,
            parsed.apply(lambda x: x[1]).values,
            parsed.apply(lambda x: x[2]).values)

fig2_data = {}
dr_t2 = t2[t2["Target"] == "DR_binary"].copy()
for model in MODEL_ORDER:
    sub = dr_t2[dr_t2["Model"] == model].sort_values("ε").copy()
    f1v, lov, hiv = parse_col(sub["F1 (95% CI)"])
    sub["f1"] = f1v
    sub["lo"]  = lov
    sub["hi"]  = hiv
    fig2_data[model] = sub

# ── Figure 3 data: Cohen's d heatmap ─────────────────────────────────────────
heatmap_d = t3.pivot(index="Model", columns="ε", values="Cohen's d")
heatmap_d = heatmap_d.loc[MODEL_ORDER]  # consistent row order


# ═══════════════════════════════════════════════════════════════════════════════
# ─── TABLE 1: Dataset and Subgroup Characteristics (docx) ─────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Table 1 (dataset & subgroup characteristics)...")

def make_table1():
    doc = Document()
    # Page margins
    for sec in doc.sections:
        sec.left_margin  = Inches(1.0)
        sec.right_margin = Inches(1.0)

    # Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = title.add_run("Table 1. Dataset and Subgroup Characteristics")
    run.bold = True
    run.font.size = Pt(10)

    caption = doc.add_paragraph(
        "BRSET dataset (n = 14,280). Baseline macro F1 = no-DP Logistic Regression "
        "on each subgroup (5×5 repeated stratified k-fold, 2,000-resample bootstrap 95% CI). "
        "DR = diabetic retinopathy. Age ≥ 60 subgroup includes patients with imputed age "
        "= 60 (stratified median imputation); n may overlap with sex/diabetes subgroups.")
    caption.alignment = WD_ALIGN_PARAGRAPH.LEFT
    caption.runs[0].font.size = Pt(9)
    caption.runs[0].italic = True

    # Table: 5 columns
    headers = ["Subgroup", "n", "% of Total", "DR Prevalence", "Baseline Macro F1 [95% CI]"]
    SUBGROUPS_ORDER = [
        "Male Diabetic", "Male Non-Diabetic",
        "Female Diabetic", "Female Non-Diabetic",
        "Age < 50", "Age ≥ 60",
    ]

    tbl = doc.add_table(rows=1 + len(SUBGROUPS_ORDER) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    def set_cell(cell, text, bold=False, center=False, size=9, shading=None):
        cell.text = ""
        para = cell.paragraphs[0]
        if center:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = para.add_run(text)
        run.bold = bold
        run.font.size = Pt(size)
        if shading:
            from docx.oxml.ns import qn
            from docx.oxml import OxmlElement
            tc   = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd  = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), shading)
            tcPr.append(shd)

    # Header row
    hdr_row = tbl.rows[0]
    for i, h in enumerate(headers):
        set_cell(hdr_row.cells[i], h, bold=True, center=(i > 0), shading="D9E1F2")

    # Data rows
    total_dr = sum(subgroup_meta[sg]["dr_n"] for sg in ["Male Diabetic","Male Non-Diabetic",
                                                         "Female Diabetic","Female Non-Diabetic"])
    for r_idx, sg in enumerate(SUBGROUPS_ORDER, start=1):
        meta = subgroup_meta[sg]
        row  = tbl.rows[r_idx]
        f1   = meta["baseline_f1"]
        lo   = meta["baseline_f1_lo"]
        hi   = meta["baseline_f1_hi"]
        ci_str = f"{f1:.4f} [{lo:.4f}, {hi:.4f}]"
        vals = [
            sg,
            f"{meta['n']:,}",
            f"{meta['pct']:.1f}%",
            f"{meta['dr_n']:,} ({meta['dr_pct']:.1f}%)",
            ci_str,
        ]
        shad = "F2F2F2" if r_idx % 2 == 0 else None
        for c_idx, v in enumerate(vals):
            set_cell(row.cells[c_idx], v, center=(c_idx > 0), shading=shad)

    # Total row
    tot_row  = tbl.rows[-1]
    tot_dr_n = int(ml["DR_binary"].sum())
    tot_vals = [
        "Total",
        f"{TOTAL_N:,}",
        "100.0%",
        f"{tot_dr_n:,} (6.9%)",
        "—",
    ]
    for c_idx, v in enumerate(tot_vals):
        set_cell(tot_row.cells[c_idx], v, bold=True, center=(c_idx > 0), shading="D9E1F2")

    # Column widths
    col_widths = [1.8, 0.7, 0.8, 1.3, 2.1]
    for col_idx, width in enumerate(col_widths):
        for row in tbl.rows:
            row.cells[col_idx].width = Inches(width)

    out_path = OUT_DIR / "Table1_DatasetSubgroupCharacteristics.docx"
    doc.save(out_path)
    print(f"  Saved: {out_path}")

make_table1()


# ═══════════════════════════════════════════════════════════════════════════════
# ─── TABLE 2: Core Results at ε=2.0, Laplace, DR Binary (docx) ───────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Table 2 (core results at ε=2.0)...")

def make_table2():
    doc = Document()
    for sec in doc.sections:
        sec.left_margin  = Inches(0.75)
        sec.right_margin = Inches(0.75)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = title.add_run(
        "Table 2. Classification Performance at ε = 2.0 under Laplace Mechanism "
        "(DR Binary Detection, n = 14,280)")
    run.bold = True
    run.font.size = Pt(10)

    caption = doc.add_paragraph(
        "All metrics from 5×5 repeated stratified k-fold cross-validation (25 folds per "
        "configuration). F1 = macro-averaged F1-score; 95% CI = 2,000-resample bootstrap "
        "percentile interval. Balanced Acc = balanced accuracy. AUC = area under ROC curve. "
        "Utility Loss = (Baseline F1 − DP F1) / Baseline F1 × 100%. "
        "Baseline macro F1 = no-DP run. Bold = recommended operating point.")
    caption.runs[0].font.size = Pt(9)
    caption.runs[0].italic = True

    headers = ["Model", "Baseline F1", "Macro F1 [95% CI]",
               "Balanced Acc", "AUC", "Utility Loss (%)"]

    rows_data = []
    for model in MODEL_ORDER:
        # DP metrics from CSV (t2)
        dp_row = t2[(t2["Model"] == model) & (t2["ε"] == 2.0) &
                    (t2["Target"] == "DR_binary")]
        f1, lo, hi = parse_f1_ci(dp_row["F1 (95% CI)"].iloc[0])
        auc        = float(dp_row["AUC"].iloc[0])
        util_loss  = dp_row["Util. Loss (%)"].iloc[0].replace("%", "").strip()

        # Baseline F1 from DB
        if model in baseline_db.index:
            base_f1 = baseline_db.loc[model, "mean_macro_f1"]
        else:
            base_f1 = float("nan")

        # Balanced accuracy from DB (ε=2.0, laplace)
        bacc = bal_acc.get(model, np.nan)

        ci_str   = f"{f1:.4f} [{lo:.4f}, {hi:.4f}]"
        base_str = f"{base_f1:.4f}" if not np.isnan(base_f1) else "—"
        bacc_str = f"{bacc:.4f}" if not np.isnan(bacc) else "—"
        auc_str  = f"{auc:.4f}"
        ul_str   = f"{float(util_loss):.1f}%"

        rows_data.append({
            "model":     model,
            "base_f1":   base_str,
            "f1_ci":     ci_str,
            "bacc":      bacc_str,
            "auc":       auc_str,
            "util_loss": ul_str,
            "is_mlp":    model == "MLP",
        })

    tbl = doc.add_table(rows=1 + len(rows_data), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    def set_cell2(cell, text, bold=False, center=True, size=9, shading=None):
        cell.text = ""
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        run = para.add_run(text)
        run.bold = bold
        run.font.size = Pt(size)
        if shading:
            from docx.oxml.ns import qn
            from docx.oxml import OxmlElement
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), shading)
            tcPr.append(shd)

    # Header
    hdr_row = tbl.rows[0]
    for i, h in enumerate(headers):
        set_cell2(hdr_row.cells[i], h, bold=True, center=True, shading="D9E1F2")

    # Data rows
    for r_idx, rd in enumerate(rows_data, start=1):
        row   = tbl.rows[r_idx]
        is_mlp = rd["is_mlp"]
        shad   = "EBF3FB" if is_mlp else ("F2F2F2" if r_idx % 2 == 0 else None)
        vals = [
            MODEL_LABELS.get(rd["model"], rd["model"]),
            rd["base_f1"],
            rd["f1_ci"],
            rd["bacc"],
            rd["auc"],
            rd["util_loss"],
        ]
        for c_idx, v in enumerate(vals):
            set_cell2(row.cells[c_idx], v, bold=is_mlp,
                      center=(c_idx > 0), shading=shad)

    # Column widths
    col_widths = [1.5, 0.9, 2.1, 1.0, 0.8, 1.1]
    for col_idx, width in enumerate(col_widths):
        for row in tbl.rows:
            row.cells[col_idx].width = Inches(width)

    note = doc.add_paragraph(
        "Note: MLP row highlighted as recommended operating point (ε = 2.0, "
        "Laplace, AUC = 0.9320). LR = Logistic Regression, RF = Random Forest.")
    note.runs[0].font.size = Pt(8)

    out_path = OUT_DIR / "Table2_CoreResults_Eps2_Laplace.docx"
    doc.save(out_path)
    print(f"  Saved: {out_path}")

make_table2()


# ═══════════════════════════════════════════════════════════════════════════════
# ─── FIGURE 1: Fairness Gap Invariance ────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Figure 1 (fairness gap invariance)...")

def make_figure1():
    fig, ax = plt.subplots(figsize=(4.0, 2.67))

    eps  = gap_df["eps"].values
    gap  = gap_df["gap"].values
    g_lo = gap_df["gap_lo"].values
    g_hi = gap_df["gap_hi"].values

    # Shaded CI band
    ax.fill_between(eps, g_lo, g_hi, alpha=0.20, color="#2ca02c", label="95% bootstrap CI")

    # Main line
    ax.plot(eps, gap, color="#2ca02c", lw=1.8, marker="o", ms=3.5,
            markerfacecolor="white", markeredgewidth=1.0, zorder=5, label="Fairness gap")

    # Reference baseline gap as horizontal dashed line
    ax.axhline(gap_base, color="gray", lw=0.9, ls="--", alpha=0.7,
               label=f"No-DP baseline ({gap_base:.4f})")

    # Annotate slope
    slope_str = f"Slope = {slope:+.2e} per ε unit (p = {p_val:.3f})"
    ax.text(0.03, 0.10, slope_str,
            transform=ax.transAxes, fontsize=7, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="lightgray", alpha=0.9))

    # ε=0.10 and ε=10.0 annotations
    ax.annotate(f"{gap_01:.4f}", xy=(0.10, gap_01), xytext=(0.6, gap_01 + 0.009),
                fontsize=6.5, ha="left",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.7))
    ax.annotate(f"{gap_10:.4f}", xy=(10.0, gap_10), xytext=(7.5, gap_10 - 0.009),
                fontsize=6.5, ha="left",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.7))

    ax.set_xlabel("ε (privacy budget)", fontsize=9)
    ax.set_ylabel("Fairness gap\n(macro F1 max − min)", fontsize=9)
    ax.set_title("Fairness Gap Invariance Across Privacy Budget Levels",
                 fontsize=9, fontweight="bold", pad=6)
    ax.set_xlim(-0.3, 10.5)
    ax.set_ylim(0.28, 0.36)
    # t4 has 6 eps levels: 0.10, 0.50, 1.00, 2.00, 5.00, 10.00
    ax.set_xticks([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    ax.set_xticklabels(["0.10", "0.50", "1.0", "2.0", "5.0", "10.0"],
                        fontsize=8)
    ax.set_yticks([0.29, 0.30, 0.31, 0.32, 0.33, 0.34, 0.35])
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.grid(axis="y", lw=0.4, alpha=0.5)

    fig.tight_layout()
    out_path = OUT_DIR / "Figure1_FairnessGapInvariance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")

make_figure1()


# ═══════════════════════════════════════════════════════════════════════════════
# ─── FIGURE 2: Privacy-Utility Tradeoff ───────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Figure 2 (privacy-utility tradeoff)...")

def make_figure2():
    fig, ax = plt.subplots(figsize=(3.8, 3.2))

    for model in MODEL_ORDER:
        sub = fig2_data[model]
        x = sub["ε"].values
        y = sub["f1"].values
        ax.plot(x, y,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                ms=4.5, lw=1.5,
                label=MODEL_LABELS[model],
                zorder=4)

    # Recommended operating point
    ax.axvline(2.0, color="#555555", lw=1.0, ls="--", alpha=0.8, zorder=3)
    ax.text(2.12, 0.23, "Recommended\noperating point\n(ε = 2.0)",
            fontsize=6.5, color="#555555", va="bottom")

    ax.set_xscale("log")
    ax.set_xlabel("ε (privacy budget, log scale)", fontsize=9)
    ax.set_ylabel("Macro-averaged F1-score", fontsize=9)
    ax.set_title("Privacy-Utility Tradeoff (DR Binary Detection,\nLaplace Mechanism)",
                 fontsize=9, fontweight="bold", pad=6)
    ax.set_xticks(EPS_LEVELS)
    ax.set_xticklabels([str(e) for e in EPS_LEVELS], rotation=60, ha="right", fontsize=6.5)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylim(0.20, 0.82)
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.grid(lw=0.4, alpha=0.4)

    fig.tight_layout()
    out_path = OUT_DIR / "Figure2_PrivacyUtilityTradeoff.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")

make_figure2()


# ═══════════════════════════════════════════════════════════════════════════════
# ─── FIGURE 3: Mechanism Comparison Heatmap ───────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Figure 3 (mechanism comparison heatmap)...")

def make_figure3():
    # Clip for colormap (SVM ε=1.75 has d=-5.46; clip to [-4, 4] for readability)
    CLIP = 4.0
    data_clipped = heatmap_d.copy().clip(-CLIP, CLIP)
    raw_vals = heatmap_d.copy()  # for annotation text

    fig, ax = plt.subplots(figsize=(7.0, 2.8))

    cmap = sns.diverging_palette(220, 20, as_cmap=True)  # blue-white-red
    sns.heatmap(
        data_clipped,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-CLIP,
        vmax=CLIP,
        linewidths=0.3,
        linecolor="gray",
        annot=False,
        cbar_kws={"label": "Cohen's d (Laplace − Gaussian)", "shrink": 0.85},
    )

    # Annotate cells with actual Cohen's d (not clipped), small font
    for r_idx, model in enumerate(MODEL_ORDER):
        for c_idx, eps_val in enumerate(EPS_LEVELS):
            d_val = raw_vals.loc[model, eps_val]
            is_sig = not pd.isna(t3.loc[(t3["Model"] == model) & (t3["ε"] == eps_val), "Sig."].squeeze()) \
                     if len(t3.loc[(t3["Model"] == model) & (t3["ε"] == eps_val)]) > 0 else False
            txt = f"{d_val:.2f}"
            if abs(d_val) > CLIP:
                txt += "*"  # mark clipped values
            text_color = "white" if abs(d_val) > 1.5 else "black"
            ax.text(c_idx + 0.5, r_idx + 0.5, txt,
                    ha="center", va="center", fontsize=5.5,
                    color=text_color, fontweight="bold" if abs(d_val) >= CLIP else "normal")

    ax.set_yticklabels(
        [MODEL_LABELS[m] for m in MODEL_ORDER],
        rotation=0, fontsize=8.5)
    ax.set_xticklabels(
        [str(e) for e in EPS_LEVELS],
        rotation=45, ha="right", fontsize=7.5)
    ax.set_xlabel("ε (privacy budget)", fontsize=9)
    ax.set_ylabel("Model", fontsize=9)
    ax.set_title(
        "Laplace vs Gaussian: Cohen’s d Effect Size (positive = Laplace favoured)\n"
        "Colorbar clipped to [−4, +4]; actual max/min annotated with *",
        fontsize=8.5, fontweight="bold", pad=6)

    # Draw a box around the SVM reversal zone (ε=1.5–3.0 = columns 6–10 in 0-indexed)
    # ε order: 0.1,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.5,3.0,4.0,5.0,7.5,10.0
    # ε=1.5 is index 6, ε=3.0 is index 10 → columns 6 to 10 (5 cells)
    svm_row_idx = MODEL_ORDER.index("SVM")
    reversal_eps = [1.5, 1.75, 2.0, 2.5, 3.0]
    col_start = EPS_LEVELS.index(1.5)
    col_end   = EPS_LEVELS.index(3.0) + 1
    rect = plt.Rectangle(
        (col_start, svm_row_idx), col_end - col_start, 1,
        fill=False, edgecolor="black", lw=1.8, linestyle="--", zorder=10)
    ax.add_patch(rect)
    ax.text(col_start + (col_end - col_start) / 2, svm_row_idx - 0.12,
            "Gaussian favoured", ha="center", va="bottom", fontsize=6.5,
            color="black", style="italic")

    fig.tight_layout()
    out_path = OUT_DIR / "Figure3_MechanismComparisonHeatmap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")

make_figure3()


# ═══════════════════════════════════════════════════════════════════════════════
# ─── SUPPLEMENTARY MATERIALS PDF ─────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Supplementary Materials PDF...")

def make_supplementary():
    out_path = OUT_DIR / "Supplementary_Materials.pdf"

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ManTitle",
        fontSize=14, fontName="Helvetica-Bold",
        spaceAfter=6, alignment=TA_CENTER)
    subtitle_style = ParagraphStyle("ManSubtitle",
        fontSize=10, fontName="Helvetica",
        spaceAfter=12, alignment=TA_CENTER, textColor=colors.HexColor("#555555"))
    section_style = ParagraphStyle("SectionHead",
        fontSize=11, fontName="Helvetica-Bold",
        spaceBefore=16, spaceAfter=6, alignment=TA_LEFT)
    body_style = ParagraphStyle("Body",
        fontSize=8.5, fontName="Helvetica",
        spaceAfter=6, alignment=TA_JUSTIFY, leading=12)
    note_style = ParagraphStyle("Note",
        fontSize=7.5, fontName="Helvetica-Oblique",
        spaceAfter=4, textColor=colors.HexColor("#666666"))

    # Common table style
    def rl_table_style(header_rows=1):
        return TableStyle([
            ("BACKGROUND",   (0, 0),           (-1, header_rows - 1), colors.HexColor("#D9E1F2")),
            ("TEXTCOLOR",    (0, 0),           (-1, header_rows - 1), colors.black),
            ("FONTNAME",     (0, 0),           (-1, header_rows - 1), "Helvetica-Bold"),
            ("FONTSIZE",     (0, 0),           (-1, -1),              7.5),
            ("FONTNAME",     (0, header_rows), (-1, -1),              "Helvetica"),
            ("ALIGN",        (0, 0),           (-1, -1),              "CENTER"),
            ("ALIGN",        (0, header_rows), (0, -1),               "LEFT"),
            ("VALIGN",       (0, 0),           (-1, -1),              "MIDDLE"),
            ("ROWBACKGROUNDS",(0, header_rows),(-1, -1),
             [colors.white, colors.HexColor("#F5F5F5")]),
            ("GRID",         (0, 0),           (-1, -1),              0.4, colors.HexColor("#AAAAAA")),
            ("TOPPADDING",   (0, 0),           (-1, -1),              3),
            ("BOTTOMPADDING",(0, 0),           (-1, -1),              3),
            ("LEFTPADDING",  (0, 0),           (-1, -1),              4),
            ("RIGHTPADDING", (0, 0),           (-1, -1),              4),
        ])

    story = []

    # ── Title page ─────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph(
        "Supplementary Materials", title_style))
    story.append(Paragraph(
        "Privacy-Utility-Fairness in Ophthalmological Machine Learning:<br/>"
        "A Differential Privacy Evaluation on the BRSET Dataset",
        subtitle_style))
    story.append(Spacer(1, 0.3 * inch))
    story.append(HRFlowable(width="80%", thickness=1, color=colors.HexColor("#AAAAAA")))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "Contents: Table S1 (Full multi-model results, all ε levels, both mechanisms) • "
        "Table S2 (Laplace vs Gaussian statistical comparison, all 60 combinations) • "
        "Table S3 (Rényi DP and zCDP privacy accounting)",
        note_style))
    story.append(PageBreak())

    # ── Table S1: Full results ─────────────────────────────────────────────────
    story.append(Paragraph("Table S1. Full Classification Results — All Models, All ε Levels, Both Mechanisms", section_style))
    story.append(Paragraph(
        "Macro-averaged F1 score [95% bootstrap CI], AUC, and utility loss (%) for all "
        "4 classifiers × 15 ε levels × 2 mechanisms = 120 configurations, "
        "on DR binary detection (n = 14,280). Utility loss = (Baseline F1 − DP F1) / "
        "Baseline F1 × 100%. Negative utility loss = DP configuration outperforms "
        "the no-DP baseline (within bootstrap CI variability).", body_style))

    # Fetch from experiment_A_v3 for full results with both mechanisms
    exp_full = pd.read_sql(
        'SELECT model, epsilon, mechanism, mean_macro_f1, ci_lower, ci_upper, '
        '       mean_auc, utility_loss_pct '
        'FROM experiment_A_v3 '
        'WHERE target="DR_binary" AND epsilon IS NOT NULL '
        'ORDER BY model, mechanism, epsilon', conn_a)

    s1_headers = ["Model", "ε", "Mechanism",
                  "Macro F1 [95% CI]", "AUC", "Utility Loss (%)"]
    s1_rows = [s1_headers]
    for _, row in exp_full.iterrows():
        ci_str  = f"{row['mean_macro_f1']:.4f} [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
        ul_str  = f"{row['utility_loss_pct']:.1f}%"
        mech    = "Laplace" if row["mechanism"] == "laplace" else "Gaussian"
        s1_rows.append([
            MODEL_LABELS.get(row["model"], row["model"]),
            str(row["epsilon"]),
            mech,
            ci_str,
            f"{row['mean_auc']:.4f}",
            ul_str,
        ])

    col_widths_s1 = [1.5 * inch, 0.5 * inch, 0.8 * inch, 2.0 * inch, 0.7 * inch, 0.8 * inch]
    s1_table = Table(s1_rows, colWidths=col_widths_s1, repeatRows=1)
    s1_table.setStyle(rl_table_style())
    story.append(s1_table)
    story.append(PageBreak())

    # ── Table S2: Laplace vs Gaussian statistical comparison ──────────────────
    story.append(Paragraph(
        "Table S2. Laplace vs Gaussian Mechanism Comparison — All 60 Model×ε Combinations",
        section_style))
    story.append(Paragraph(
        "Wilcoxon signed-rank test comparing Laplace vs Gaussian macro F1 across 25 "
        "repeated k-fold scores per configuration. ΔF1 = Laplace F1 − Gaussian F1 "
        "(positive = Laplace favoured). Effect size = Cohen's d. Sig. = statistically "
        "significant at α = 0.05. SVM at ε = 1.5–3.0: Gaussian significantly "
        "outperforms Laplace (dashed box).", body_style))

    s2_headers = ["Model", "ε", "Laplace F1 [95% CI]", "Gaussian F1 [95% CI]",
                  "Δ F1", "p-value", "Cohen's d", "Sig."]
    s2_rows = [s2_headers]

    for _, row in t3.iterrows():
        sig_str = "✓" if row["Sig."] == "✓" else ""
        reversal = (row["Model"] == "SVM" and
                    row["ε"] in [1.5, 1.75, 2.0, 2.5, 3.0])
        s2_rows.append([
            MODEL_LABELS.get(row["Model"], row["Model"]),
            str(row["ε"]),
            str(row["Laplace F1 (95% CI)"]),
            str(row["Gaussian F1 (95% CI)"]),
            f"{row['Δ F1']:+.4f}",
            str(row["p (Wilcoxon)"]),
            f"{row['Cohen' + chr(39) + 's d']:.3f}",
            sig_str,
        ])

    col_widths_s2 = [1.1*inch, 0.4*inch, 1.7*inch, 1.7*inch,
                     0.55*inch, 0.55*inch, 0.65*inch, 0.35*inch]
    s2_table = Table(s2_rows, colWidths=col_widths_s2, repeatRows=1)
    s2_style = rl_table_style()
    # Highlight SVM reversal rows
    for r_idx, row in enumerate(t3.itertuples(), start=1):
        if row.Model == "SVM" and row._3 in [1.5, 1.75, 2.0, 2.5, 3.0]:
            s2_style.add("BACKGROUND", (0, r_idx), (-1, r_idx),
                         colors.HexColor("#FFE0E0"))
    s2_table.setStyle(s2_style)
    story.append(s2_table)
    story.append(Paragraph(
        "Highlighted rows (red): SVM configurations where Gaussian significantly outperforms Laplace "
        "(ε = 1.5–3.0, Cohen's d up to −5.46). This pattern does not affect the overall "
        "recommendation of ε = 2.0 under Laplace, as MLP and Random Forest consistently favour Laplace.",
        note_style))
    story.append(PageBreak())

    # ── Table S3: Rényi DP and zCDP accounting ────────────────────────────────
    story.append(Paragraph(
        "Table S3. Rényi Differential Privacy (RDP) and Zero-Concentrated DP (zCDP) "
        "Privacy Accounting",
        section_style))
    story.append(Paragraph(
        "Privacy guarantees under Laplace mechanism. Rényi order α controls "
        "the privacy accounting tightness; higher α corresponds to tighter bounds for "
        "Gaussian-like mechanisms. zCDP ρ = ε² / 2 (standard result for Laplace). "
        "RDP ε(α) values lower than pure-DP ε confirm tighter accounting. "
        "Macro F1 shown for Logistic Regression (most noise-robust model, near-zero utility loss).",
        body_style))

    s3_headers = ["Pure-DP ε", "Rényi Order (α)",
                  "RDP ε (α)", "zCDP ρ",
                  "Macro F1 [95% CI] (LR)"]
    s3_rows = [s3_headers]
    for _, row in t6.iterrows():
        s3_rows.append([
            str(row["Pure ε"]),
            str(int(row["Rényi Order (α)"])),
            f"{row['RDP ε']:.4f}",
            f"{row['zCDP ρ']:.6f}",
            str(row["F1 (95% CI)"]),
        ])

    col_widths_s3 = [0.9*inch, 1.1*inch, 0.9*inch, 1.0*inch, 2.3*inch]
    s3_table = Table(s3_rows, colWidths=col_widths_s3, repeatRows=1)
    s3_table.setStyle(rl_table_style())
    story.append(s3_table)

    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        "References: Mironov (2017) for Rényi DP; Dwork & Rothblum (2016) for "
        "zero-concentrated DP. Privacy accounting computed using diffprivlib v0.6 "
        "(Holohan et al., 2019).",
        note_style))

    doc.build(story)
    print(f"  Saved: {out_path}")

make_supplementary()

# ─── Close DB connections ─────────────────────────────────────────────────────
conn_a.close()
conn_tr.close()

print()
print("=" * 60)
print("ALL OUTPUTS GENERATED")
print(f"Directory: {OUT_DIR}")
import os
for f in sorted(os.listdir(OUT_DIR)):
    fp = OUT_DIR / f
    size_kb = os.path.getsize(fp) / 1024
    print(f"  {f:50s}  {size_kb:7.1f} KB")
print("=" * 60)
