"""
[LEGACY — SUPERSEDED, DO NOT CITE AS CORRECTED METHODOLOGY]
Frozen as of methodology-v2 Phase 7 -- reads directly from
databases/brset_analytics.db tables produced by the frozen-legacy
src/dp/dp_engine_v2.py / experiment_e_full.py. The corrected
manuscript source is manuscript/v2/.

BRSET DP Pipeline — Publication Figures & Tables Generator
===========================================================
Reads completed experiment results from brset_analytics.db
and generates:

FIGURES (saved to outputs/figures/)
  Figure 1 — Privacy-utility tradeoff curves (4 models, CI bands)
  Figure 2 — Laplace vs Gaussian with significance markers
  Figure 3 — Subgroup fairness heatmap
  Figure 4 — Fairness gap collapse curve
  Figure 5 — Rényi DP vs Pure DP comparison
  Figure 6 — Utility-Privacy AUC bar chart

TABLES (saved to outputs/tables/ as CSV + printed)
  Table 1 — Dataset characteristics
  Table 2 — Multi-model results at key epsilon levels
  Table 3 — Mechanism comparison with statistics
  Table 4 — Subgroup fairness with CI
  Table 5 — Statistical significance summary
  Table 6 — Rényi DP accounting

Run from your project root:
  python3 generate_figures_tables.py
"""

import sqlite3
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "font.family":      "serif",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  9,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
DB_PATH     = str(BASE_DIR / "databases" / "brset_analytics.db")
FIG_DIR     = BASE_DIR / "outputs" / "figures"
TAB_DIR     = BASE_DIR / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "LogisticRegression": "#2196F3",
    "RandomForest":       "#4CAF50",
    "SVM":                "#FF9800",
    "MLP":                "#9C27B0",
}
MECH_COLORS = {"laplace": "#1565C0", "gaussian": "#C62828"}
SG_COLORS   = sns.color_palette("husl", 6)
MODEL_MARKERS = {
    "LogisticRegression": "o",
    "RandomForest":       "s",
    "SVM":                "^",
    "MLP":                "D",
}

# ── DB helper ─────────────────────────────────────────────────────────────────
def query(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql(sql, conn, params=params)
    conn.close()
    return df

def get_run_id():
    """Get the most recent v2 run_id."""
    df = query("SELECT DISTINCT run_id FROM experiment_A_v3 ORDER BY run_id DESC LIMIT 1")
    if df.empty:
        raise ValueError("No v2 experiment results found. Run dp_engine_v2.py first.")
    return df.iloc[0]["run_id"]

# ═════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═════════════════════════════════════════════════════════════════════════════

def figure1_tradeoff(run_id):
    """Privacy-utility tradeoff curves for all 4 models with 95% CI bands."""
    print("  Generating Figure 1 — Privacy-Utility Tradeoff...")
    df = query("""
        SELECT model, target, epsilon, mechanism, mean_macro_f1, ci_lower, ci_upper
        FROM experiment_A_v3
        WHERE run_id=? AND mechanism='laplace' AND epsilon IS NOT NULL
        ORDER BY model, target, epsilon
    """, (run_id,))

    targets  = ["DR_binary", "diabetes_int"]
    t_labels = {"DR_binary": "Diabetic Retinopathy Detection",
                "diabetes_int": "Diabetes Classification"}
    models   = ["LogisticRegression", "RandomForest", "SVM", "MLP"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle(
        "Figure 1: Privacy-Utility Tradeoff Under Laplace Differential Privacy\n"
        "BRSET Ophthalmological Dataset (n=14,280) — 5×5 Repeated Stratified K-Fold CV",
        fontsize=11, y=1.02)

    for ax, target in zip(axes, targets):
        for model in models:
            sub = df[(df["model"] == model) & (df["target"] == target)].copy()
            if sub.empty:
                continue
            sub = sub.sort_values("epsilon")
            color  = MODEL_COLORS[model]
            marker = MODEL_MARKERS[model]
            ax.plot(sub["epsilon"], sub["mean_macro_f1"],
                    color=color, marker=marker, linewidth=2,
                    markersize=5, label=model, zorder=3)
            ax.fill_between(sub["epsilon"], sub["ci_lower"], sub["ci_upper"],
                            alpha=0.12, color=color)

        # Recommended operating point
        ax.axvline(x=2.0, color="red", linestyle="--", linewidth=1.2,
                   alpha=0.7, label="ε=2.0 (recommended)")
        ax.set_xlabel("Privacy Budget (ε)", fontsize=11)
        ax.set_ylabel("Macro F1 Score", fontsize=11)
        ax.set_title(t_labels[target], fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", framealpha=0.9)
        ax.set_xlim(0, 10.5)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.annotate("Stronger\nPrivacy →", xy=(0.1, 0.01),
                    xycoords=("data", "axes fraction"),
                    fontsize=8, color="grey",
                    ha="left", va="bottom")

    plt.tight_layout()
    path = FIG_DIR / "figure1_privacy_utility_tradeoff.png"
    plt.savefig(path)
    plt.close()
    print(f"    Saved: {path}")

def figure2_mechanisms(run_id):
    """Laplace vs Gaussian with significance markers."""
    print("  Generating Figure 2 — Mechanism Comparison...")
    df = query("""
        SELECT model, epsilon, laplace_macro_f1, laplace_ci_lower, laplace_ci_upper,
               gaussian_macro_f1, gaussian_ci_lower, gaussian_ci_upper,
               wilcoxon_p, significant, f1_diff
        FROM experiment_B_v3
        WHERE run_id=?
        ORDER BY model, epsilon
    """, (run_id,))

    models = ["LogisticRegression", "RandomForest", "SVM", "MLP"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Figure 2: Laplace vs Gaussian Mechanism Comparison with Statistical Significance\n"
        "Target: DR Binary Classification — Wilcoxon Signed-Rank Test (α=0.05)",
        fontsize=11, y=1.01)

    for ax, model in zip(axes.flatten(), models):
        sub = df[df["model"] == model].sort_values("epsilon")
        if sub.empty:
            ax.set_visible(False)
            continue

        ax.plot(sub["epsilon"], sub["laplace_macro_f1"],
                color=MECH_COLORS["laplace"], marker="o",
                linewidth=2, markersize=5, label="Laplace")
        ax.fill_between(sub["epsilon"],
                        sub["laplace_ci_lower"], sub["laplace_ci_upper"],
                        alpha=0.15, color=MECH_COLORS["laplace"])

        ax.plot(sub["epsilon"], sub["gaussian_macro_f1"],
                color=MECH_COLORS["gaussian"], marker="s",
                linewidth=2, markersize=5, label="Gaussian", linestyle="--")
        ax.fill_between(sub["epsilon"],
                        sub["gaussian_ci_lower"], sub["gaussian_ci_upper"],
                        alpha=0.15, color=MECH_COLORS["gaussian"])

        # Significance markers
        sig_rows = sub[sub["significant"] == 1]
        for _, row in sig_rows.iterrows():
            y_pos = max(row["laplace_macro_f1"], row["gaussian_macro_f1"]) + 0.003
            ax.text(row["epsilon"], y_pos, "*", ha="center",
                    fontsize=14, color="black", fontweight="bold")

        ax.set_title(model, fontweight="bold")
        ax.set_xlabel("Privacy Budget (ε)")
        ax.set_ylabel("Macro F1 Score")
        ax.legend(framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.text(0.98, 0.02, "* p<0.05", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="grey")

    plt.tight_layout()
    path = FIG_DIR / "figure2_mechanism_comparison.png"
    plt.savefig(path)
    plt.close()
    print(f"    Saved: {path}")

def figure3_fairness_heatmap(run_id):
    """Subgroup fairness heatmap."""
    print("  Generating Figure 3 — Fairness Heatmap...")
    df = query("""
        SELECT model, subgroup, epsilon, mean_macro_f1
        FROM experiment_C_v3
        WHERE run_id=? AND model='LogisticRegression' AND epsilon IS NOT NULL
        ORDER BY subgroup, epsilon
    """, (run_id,))

    if df.empty:
        print("    No fairness data — skipping Figure 3")
        return

    pivot = df.pivot_table(
        index="subgroup", columns="epsilon", values="mean_macro_f1", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="RdYlGn",
                linewidths=0.5, ax=ax,
                cbar_kws={"label": "Macro F1 Score"},
                vmin=pivot.values.min() - 0.01,
                vmax=pivot.values.max() + 0.01)
    ax.set_title(
        "Figure 3: Subgroup Fairness Heatmap Under Laplace DP\n"
        "Logistic Regression — DR Binary Classification (BRSET, n=14,280)",
        fontsize=11, fontweight="bold")
    ax.set_xlabel("Privacy Budget (ε)", fontsize=11)
    ax.set_ylabel("Demographic Subgroup", fontsize=11)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()
    path = FIG_DIR / "figure3_fairness_heatmap.png"
    plt.savefig(path)
    plt.close()
    print(f"    Saved: {path}")

def figure4_fairness_gap(run_id):
    """Fairness gap collapse curve."""
    print("  Generating Figure 4 — Fairness Gap Collapse...")
    df = query("""
        SELECT epsilon,
               MAX(mean_macro_f1) - MIN(mean_macro_f1) AS gap,
               MIN(mean_macro_f1) AS worst_f1,
               MAX(mean_macro_f1) AS best_f1
        FROM experiment_C_v3
        WHERE run_id=? AND model='LogisticRegression' AND epsilon IS NOT NULL
        GROUP BY epsilon ORDER BY epsilon
    """, (run_id,))

    if df.empty:
        print("    No fairness gap data — skipping Figure 4")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Figure 4: Fairness Gap Across Demographic Subgroups\n"
        "Logistic Regression — DR Binary Classification",
        fontsize=11, y=1.02)

    # Gap collapse
    ax1.plot(df["epsilon"], df["gap"],
             color="#E53935", marker="o", linewidth=2.5, markersize=7)
    ax1.fill_between(df["epsilon"], 0, df["gap"], alpha=0.15, color="#E53935")
    ax1.axvline(x=2.0, color="navy", linestyle="--",
                linewidth=1.5, label="ε=2.0 (recommended)")
    ax1.set_xlabel("Privacy Budget (ε)", fontsize=11)
    ax1.set_ylabel("Fairness Gap (max F1 − min F1)", fontsize=11)
    ax1.set_title("Fairness Gap vs Privacy Budget", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3, linestyle=":")

    # Best vs worst
    ax2.plot(df["epsilon"], df["best_f1"],
             color="#2E7D32", marker="^", linewidth=2, label="Best subgroup")
    ax2.plot(df["epsilon"], df["worst_f1"],
             color="#C62828", marker="v", linewidth=2,
             linestyle="--", label="Worst subgroup")
    ax2.fill_between(df["epsilon"], df["worst_f1"], df["best_f1"],
                     alpha=0.1, color="grey", label="Fairness gap region")
    ax2.axvline(x=2.0, color="navy", linestyle="--", linewidth=1.5)
    ax2.set_xlabel("Privacy Budget (ε)", fontsize=11)
    ax2.set_ylabel("Macro F1 Score", fontsize=11)
    ax2.set_title("Best vs Worst Subgroup Performance", fontweight="bold")
    ax2.legend(framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle=":")

    plt.tight_layout()
    path = FIG_DIR / "figure4_fairness_gap.png"
    plt.savefig(path)
    plt.close()
    print(f"    Saved: {path}")

def figure5_rdp(run_id):
    """Rényi DP vs Pure DP comparison."""
    print("  Generating Figure 5 — Rényi DP Comparison...")
    df = query("""
        SELECT epsilon_pure, rdp_alpha, rdp_epsilon, zcdp_rho, macro_f1, mechanism
        FROM experiment_D_v3
        WHERE run_id=? AND mechanism='laplace'
        ORDER BY epsilon_pure, rdp_alpha
    """, (run_id,))

    if df.empty:
        print("    No RDP data — skipping Figure 5")
        return

    alphas = sorted(df["rdp_alpha"].unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(alphas)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Figure 5: Rényi DP vs Pure DP Privacy Accounting (Laplace Mechanism)\n"
        "BRSET Ophthalmological Dataset",
        fontsize=11, y=1.02)

    # RDP epsilon vs pure epsilon
    ax = axes[0]
    for alpha, color in zip(alphas, colors):
        sub = df[df["rdp_alpha"] == alpha].sort_values("epsilon_pure")
        ax.plot(sub["epsilon_pure"], sub["rdp_epsilon"],
                color=color, linewidth=1.8, label=f"α={int(alpha)}")
    ax.plot(df["epsilon_pure"].unique(),
            df["epsilon_pure"].unique(),
            "k--", linewidth=1.5, label="Pure DP (reference)", alpha=0.6)
    ax.set_xlabel("Pure DP (ε)")
    ax.set_ylabel("RDP Epsilon (ε_RDP)")
    ax.set_title("RDP vs Pure DP Budget", fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3, linestyle=":")

    # zCDP rho vs pure epsilon
    ax = axes[1]
    sub_zcdp = df.groupby("epsilon_pure")["zcdp_rho"].first().reset_index()
    ax.plot(sub_zcdp["epsilon_pure"], sub_zcdp["zcdp_rho"],
            color="#7B1FA2", marker="o", linewidth=2, markersize=5)
    ax.fill_between(sub_zcdp["epsilon_pure"], 0, sub_zcdp["zcdp_rho"],
                    alpha=0.15, color="#7B1FA2")
    ax.set_xlabel("Pure DP (ε)")
    ax.set_ylabel("zCDP (ρ)")
    ax.set_title("Zero-Concentrated DP Budget", fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle=":")

    # F1 score vs epsilon
    ax = axes[2]
    sub_f1 = df.groupby("epsilon_pure")["macro_f1"].mean().reset_index()
    ax.plot(sub_f1["epsilon_pure"], sub_f1["macro_f1"],
            color="#1565C0", marker="D", linewidth=2, markersize=5)
    ax.axvline(x=2.0, color="red", linestyle="--",
               linewidth=1.5, label="ε=2.0 (recommended)")
    ax.set_xlabel("Pure DP (ε)")
    ax.set_ylabel("F1 Score (LR, DR Binary)")
    ax.set_title("Utility Under RDP Accounting", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle=":")

    plt.tight_layout()
    path = FIG_DIR / "figure5_renyi_dp.png"
    plt.savefig(path)
    plt.close()
    print(f"    Saved: {path}")

def figure6_auc_bar(run_id):
    """Utility-Privacy AUC bar chart."""
    print("  Generating Figure 6 — Utility-Privacy AUC...")
    df = query("""
        SELECT model, target, mechanism, auc_score, knee_epsilon
        FROM utility_privacy_auc_v3
        WHERE run_id=?
        ORDER BY auc_score DESC
    """, (run_id,))

    if df.empty:
        print("    No AUC data — skipping Figure 6")
        return

    df["label"] = df["model"] + "\n" + df["target"].str.replace("_", " ") + "\n(" + df["mechanism"] + ")"
    colors = [MECH_COLORS.get(m, "#607D8B") for m in df["mechanism"]]

    fig, ax = plt.subplots(figsize=(14, 12))
    bars = ax.barh(range(len(df)), df["auc_score"],
                   color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)

    # Knee epsilon annotations
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(row["auc_score"] + 0.001, i,
                f"  knee ε={row['knee_epsilon']:.2f}",
                va="center", fontsize=8, color="grey")

    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["label"], fontsize=8)
    ax.set_xlabel("Utility-Privacy AUC (higher = better tradeoff)", fontsize=11)
    ax.set_title(
        "Figure 6: Utility-Privacy Tradeoff AUC by Model, Target, and Mechanism\n"
        "Area Under the F1 vs ε Curve (Normalised ε Axis)",
        fontsize=11, fontweight="bold")
    ax.set_xlim(df["auc_score"].min() - 0.02, 1.02)
    ax.axvline(x=df["auc_score"].median(), color="navy",
               linestyle="--", linewidth=1, alpha=0.6, label="Median AUC")

    lap_patch = mpatches.Patch(color=MECH_COLORS["laplace"],  label="Laplace")
    gau_patch = mpatches.Patch(color=MECH_COLORS["gaussian"], label="Gaussian")
    ax.legend(handles=[lap_patch, gau_patch], loc="lower right")
    ax.grid(True, alpha=0.3, axis="x", linestyle=":")

    plt.tight_layout()
    path = FIG_DIR / "figure6_utility_privacy_auc.png"
    plt.savefig(path)
    plt.close()
    print(f"    Saved: {path}")

# ═════════════════════════════════════════════════════════════════════════════
# TABLES
# ═════════════════════════════════════════════════════════════════════════════

def save_table(df, name, caption):
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"\n{'='*65}")
    print(f"{caption}")
    print('='*65)
    print(df.to_string(index=False))
    print(f"\n  → Saved: {path}")

def table1_dataset():
    """Dataset characteristics."""
    print("\n  Generating Table 1 — Dataset Characteristics...")
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql("SELECT * FROM brset_analytics", conn)
        conn.close()
    except Exception:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql("SELECT * FROM brset_transformed", conn)
        conn.close()

    rows = [
        {"Characteristic": "Total records (post quality filter)", "Value": f"{len(df):,}", "Notes": "Adequate quality only"},
        {"Characteristic": "DR Negative (Grade 0)", "Value": f"{(df['DR_ICDR']==0).sum():,} ({(df['DR_ICDR']==0).mean()*100:.1f}%)", "Notes": "No diabetic retinopathy"},
        {"Characteristic": "DR Grade 1", "Value": f"{(df['DR_ICDR']==1).sum():,} ({(df['DR_ICDR']==1).mean()*100:.1f}%)", "Notes": "Mild NPDR"},
        {"Characteristic": "DR Grade 2", "Value": f"{(df['DR_ICDR']==2).sum():,} ({(df['DR_ICDR']==2).mean()*100:.1f}%)", "Notes": "Moderate NPDR"},
        {"Characteristic": "DR Grade 3", "Value": f"{(df['DR_ICDR']==3).sum():,} ({(df['DR_ICDR']==3).mean()*100:.1f}%)", "Notes": "Severe NPDR"},
        {"Characteristic": "DR Grade 4", "Value": f"{(df['DR_ICDR']==4).sum():,} ({(df['DR_ICDR']==4).mean()*100:.1f}%)", "Notes": "Proliferative DR"},
        {"Characteristic": "DR Positive (any grade)", "Value": f"{(df['DR_ICDR']>0).sum():,} ({(df['DR_ICDR']>0).mean()*100:.1f}%)", "Notes": "Primary outcome"},
        {"Characteristic": "Diabetic patients", "Value": f"{df['diabetes_int'].sum():,.0f} ({df['diabetes_int'].mean()*100:.1f}%)" if 'diabetes_int' in df else "N/A", "Notes": "Secondary outcome"},
        {"Characteristic": "Female", "Value": f"{(df.get('patient_sex_binary',pd.Series())==0).sum():,}" if 'patient_sex_binary' in df else "N/A", "Notes": ""},
        {"Characteristic": "Male", "Value": f"{(df.get('patient_sex_binary',pd.Series())==1).sum():,}" if 'patient_sex_binary' in df else "N/A", "Notes": ""},
        {"Characteristic": "Mean age (imputed)", "Value": f"{(df['patient_age_scaled']*100).mean():.1f} years" if 'patient_age_scaled' in df else "N/A", "Notes": "Stratified median imputation"},
        {"Characteristic": "Features used", "Value": "16", "Notes": "Post de-identification"},
        {"Characteristic": "Privacy budget max (ε)", "Value": "200.0", "Notes": "Architectural limit"},
        {"Characteristic": "DP mechanism tested", "Value": "Laplace, Gaussian", "Notes": "diffprivlib v0.6"},
        {"Characteristic": "CV strategy", "Value": "5×5 Repeated Stratified K-Fold", "Notes": "25 folds per config"},
        {"Characteristic": "Bootstrap CI resamples", "Value": "2,000", "Notes": "95% percentile CI"},
    ]
    t = pd.DataFrame(rows)
    save_table(t, "table1_dataset_characteristics",
               "Table 1: Dataset Characteristics — BRSET Ophthalmological Dataset")

def table2_multimodel(run_id):
    """Multi-model results at key epsilon levels."""
    print("\n  Generating Table 2 — Multi-Model Results...")
    key_eps = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    df = query("""
        SELECT model, target, epsilon, mechanism, mean_macro_f1, ci_lower, ci_upper,
               mean_auc, mean_precision, mean_recall, utility_loss_pct, baseline_macro_f1
        FROM experiment_A_v3
        WHERE run_id=? AND mechanism='laplace'
        AND (epsilon IN (0.1, 0.5, 1.0, 2.0, 5.0, 10.0) OR epsilon IS NULL)
        ORDER BY target, model, epsilon
    """, (run_id,))

    df["F1 (95% CI)"] = df.apply(
        lambda r: f"{r['mean_macro_f1']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]"
        if pd.notna(r["mean_macro_f1"]) else "—", axis=1)
    df["AUC"] = df["mean_auc"].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    df["Precision"] = df["mean_precision"].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    df["Recall"] = df["mean_recall"].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
    df["Util. Loss (%)"] = df["utility_loss_pct"].apply(
        lambda x: f"{x:.1f}%" if pd.notna(x) else "—")
    df["ε"] = df["epsilon"].apply(lambda x: "Baseline" if pd.isna(x) else f"{x:.2f}")

    out = df[["target","model","ε","F1 (95% CI)","AUC","Precision","Recall","Util. Loss (%)"]].copy()
    out.columns = ["Target","Model","ε","F1 (95% CI)","AUC","Precision","Recall","Util. Loss (%)"]
    save_table(out, "table2_multimodel_results",
               "Table 2: Multi-Model Performance Under Laplace DP — Key Epsilon Levels")

def table3_mechanisms(run_id):
    """Mechanism comparison with statistical tests."""
    print("\n  Generating Table 3 — Mechanism Comparison...")
    df = query("""
        SELECT model, epsilon,
               laplace_macro_f1, laplace_ci_lower, laplace_ci_upper,
               gaussian_macro_f1, gaussian_ci_lower, gaussian_ci_upper,
               f1_diff, wilcoxon_p, effect_size_d, significant
        FROM experiment_B_v3
        WHERE run_id=?
        ORDER BY model, epsilon
    """, (run_id,))

    df["Laplace F1 (95% CI)"] = df.apply(
        lambda r: f"{r['laplace_macro_f1']:.4f} [{r['laplace_ci_lower']:.4f}, {r['laplace_ci_upper']:.4f}]", axis=1)
    df["Gaussian F1 (95% CI)"] = df.apply(
        lambda r: f"{r['gaussian_macro_f1']:.4f} [{r['gaussian_ci_lower']:.4f}, {r['gaussian_ci_upper']:.4f}]", axis=1)
    df["Δ F1"] = df["f1_diff"].apply(lambda x: f"{x:+.4f}")
    df["p-value"] = df["wilcoxon_p"].apply(lambda x: f"{x:.4f}" if x >= 0.0001 else "<0.0001")
    df["Cohen's d"] = df["effect_size_d"].apply(lambda x: f"{x:.2f}")
    df["Sig."] = df["significant"].apply(lambda x: "✓" if x == 1 else "")

    out = df[["model","epsilon","Laplace F1 (95% CI)","Gaussian F1 (95% CI)",
              "Δ F1","p-value","Cohen's d","Sig."]].copy()
    out.columns = ["Model","ε","Laplace F1 (95% CI)","Gaussian F1 (95% CI)",
                   "Δ F1","p (Wilcoxon)","Cohen's d","Sig."]
    save_table(out, "table3_mechanism_comparison",
               "Table 3: Laplace vs Gaussian Mechanism Comparison — Wilcoxon Signed-Rank Test (α=0.05)")

def table4_fairness(run_id):
    """Subgroup fairness with CI."""
    print("\n  Generating Table 4 — Subgroup Fairness...")
    df = query("""
        SELECT subgroup, epsilon, n, mean_macro_f1, ci_lower, ci_upper,
               baseline_macro_f1, dp_impact
        FROM experiment_C_v3
        WHERE run_id=? AND model='LogisticRegression'
        ORDER BY subgroup, epsilon
    """, (run_id,))

    df["F1 (95% CI)"] = df.apply(
        lambda r: f"{r['mean_macro_f1']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]", axis=1)
    df["DP Impact"] = df["dp_impact"].apply(
        lambda x: f"{x:+.4f}" if pd.notna(x) else "—")
    df["ε"] = df["epsilon"].apply(lambda x: "Baseline" if pd.isna(x) else f"{x:.2f}")

    out = df[["subgroup","n","ε","F1 (95% CI)","baseline_macro_f1","DP Impact"]].copy()
    out.columns = ["Subgroup","N","ε","F1 (95% CI)","Baseline F1","DP Impact"]
    save_table(out, "table4_subgroup_fairness",
               "Table 4: Subgroup Fairness Analysis — Logistic Regression, DR Binary (Laplace DP)")

def table5_stats(run_id):
    """Statistical significance summary."""
    print("\n  Generating Table 5 — Statistical Tests...")
    df = query("""
        SELECT test_name, comparison, statistic, p_value,
               effect_size, significant, interpretation
        FROM statistical_tests_v3
        WHERE run_id=?
        ORDER BY p_value
    """, (run_id,))

    if df.empty:
        print("    No statistical test results found")
        return

    df["p-value"] = df["p_value"].apply(lambda x: f"{x:.4f}" if x >= 0.0001 else "<0.0001")
    df["Statistic"] = df["statistic"].apply(lambda x: f"{x:.4f}")
    df["Effect Size"] = df["effect_size"].apply(lambda x: f"{x:.3f}")
    df["Sig."] = df["significant"].apply(lambda x: "✓" if x == 1 else "")

    out = df[["test_name","comparison","Statistic","p-value",
              "Effect Size","Sig.","interpretation"]].copy()
    out.columns = ["Test","Comparison","Statistic","p-value",
                   "Effect Size","Sig.","Interpretation"]
    save_table(out, "table5_statistical_tests",
               "Table 5: Statistical Significance Summary — All Pairwise Tests")

def table6_rdp(run_id):
    """Rényi DP accounting table."""
    print("\n  Generating Table 6 — Rényi DP Accounting...")
    df = query("""
        SELECT epsilon_pure, rdp_alpha, rdp_epsilon, zcdp_rho,
               macro_f1, ci_lower, ci_upper, mechanism
        FROM experiment_D_v3
        WHERE run_id=? AND mechanism='laplace'
        AND rdp_alpha IN (2, 8, 32)
        ORDER BY epsilon_pure, rdp_alpha
    """, (run_id,))

    if df.empty:
        print("    No RDP data found")
        return

    df["RDP ε"] = df["rdp_epsilon"].apply(lambda x: f"{x:.6f}")
    df["zCDP ρ"] = df["zcdp_rho"].apply(lambda x: f"{x:.6f}")
    df["F1 (95% CI)"] = df.apply(
        lambda r: f"{r['macro_f1']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]", axis=1)
    df["α"] = df["rdp_alpha"].apply(lambda x: f"{int(x)}")

    out = df[["epsilon_pure","α","RDP ε","zCDP ρ","F1 (95% CI)"]].copy()
    out.columns = ["Pure ε","Rényi Order (α)","RDP ε","zCDP ρ","F1 (95% CI)"]
    save_table(out, "table6_renyi_dp_accounting",
               "Table 6: Rényi DP and zCDP Accounting — Laplace Mechanism, DR Binary")

# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*65)
    print("  BRSET DP Pipeline — Figures & Tables Generator")
    print("="*65)

    run_id = get_run_id()
    print(f"  Using run_id: {run_id}")
    print(f"  Figures → {FIG_DIR}")
    print(f"  Tables  → {TAB_DIR}")

    print("\n── Generating Figures ──────────────────────────────────────")
    figure1_tradeoff(run_id)
    figure2_mechanisms(run_id)
    figure3_fairness_heatmap(run_id)
    figure4_fairness_gap(run_id)
    figure5_rdp(run_id)
    figure6_auc_bar(run_id)

    print("\n── Generating Tables ───────────────────────────────────────")
    table1_dataset()
    table2_multimodel(run_id)
    table3_mechanisms(run_id)
    table4_fairness(run_id)
    table5_stats(run_id)
    table6_rdp(run_id)

    print("\n" + "="*65)
    print("  COMPLETE")
    print(f"  6 figures saved to: {FIG_DIR}")
    print(f"  6 tables  saved to: {TAB_DIR}")
    print("="*65 + "\n")