#!/usr/bin/env python3
"""Generates the concise manuscript draft's main tables (as markdown,
for manuscript_draft.md and manuscript_tables.docx) and figures 1-3
and 6 (Track 1 and Track 2 -- non-fairness-dependent) under
manuscript/draft_for_human_review/. Figures 4-5 (fairness) are
generated separately by generate_concise_fairness_assets.py once
outputs/fairness_corrected/ exists.

Every number is loaded from an existing outputs/ CSV -- nothing here
is a hand-typed literal. Max 5 main tables and max 6 main figures
overall (Part F constraint); this script produces the 3 non-fairness
tables (1, 2, 5) and 4 non-fairness figures (1, 2, 3, 6).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"
DRAFT_DIR = REPO_ROOT / "manuscript" / "draft_for_human_review"
FIGURES_DIR = DRAFT_DIR / "figures"
TABLES_DIR = DRAFT_DIR / "tables"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

TRACK1_ARCH_COLORS = {"logistic": BLUE, "mlp": ORANGE}
TRACK1_ARCH_LABELS = {"logistic": "Logistic Regression", "mlp": "MLP"}
TRACK2_ARCH_COLORS = {
    "LogisticRegression": BLUE,
    "RandomForest": ORANGE,
    "SVM": AQUA,
    "MLP": YELLOW,
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "grid.color": GRID,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": False,
    }
)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def savefig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[assets] wrote {path}")


# ---------------------------------------------------------------- Table 1


def table1_dataset_characteristics():
    df = pd.read_csv(OUTPUTS_DIR / "dataset" / "table1_characteristics.csv")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md = df.to_markdown(index=False)
    (TABLES_DIR / "table1_dataset_characteristics.md").write_text(md + "\n")
    print(f"[assets] wrote {TABLES_DIR / 'table1_dataset_characteristics.md'}")
    return df


# ---------------------------------------------------------------- Table 2


def table2_track1_utility():
    disc = pd.read_csv(
        OUTPUTS_DIR / "track1_formal_dp" / "discrimination_calibration_summary.csv"
    )
    eps = pd.read_csv(OUTPUTS_DIR / "track1_formal_dp" / "achieved_epsilon_summary.csv")

    rows = []
    for _, r in disc.iterrows():
        target_eps = (
            None
            if r["config"] == "nonprivate"
            else float(r["config"].replace("eps_", ""))
        )
        achieved = None
        if target_eps is not None:
            m = eps[
                (eps["architecture"] == r["architecture"])
                & (eps["target_epsilon"] == target_eps)
            ]
            if not m.empty:
                achieved = round(float(m["mean"].iloc[0]), 4)
        rows.append(
            {
                "Architecture": TRACK1_ARCH_LABELS[r["architecture"]],
                "Config": (
                    "Non-private" if target_eps is None else f"eps={target_eps:g}"
                ),
                "Achieved epsilon": achieved if achieved is not None else "--",
                "Threshold policy": (
                    "Fixed (0.5)"
                    if r["threshold_policy"] == "fixed_threshold"
                    else "Youden-calibrated"
                ),
                "ROC-AUC": round(r["roc_auc"], 3),
                "PR-AUC": round(r["pr_auc"], 3),
                "Brier": round(r["brier_score"], 3),
                "Sensitivity": round(r["sensitivity"], 3),
                "Specificity": round(r["specificity"], 3),
            }
        )
    out = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md = out.to_markdown(index=False)
    (TABLES_DIR / "table2_track1_utility.md").write_text(md + "\n")
    path = TABLES_DIR / "table2_track1_utility.md"
    print(f"[assets] wrote {path} ({len(out)} rows, {len(out.columns)} cols)")
    return out


# ---------------------------------------------------------------- Table 5


def table5_track2_summary():
    df = pd.read_csv(
        OUTPUTS_DIR
        / "track2_perturbation_robustness"
        / "full"
        / "discrimination_calibration_summary.csv"
    )
    rows = []
    for arch, g in df.groupby("architecture"):
        rows.append(
            {
                "Architecture": arch,
                "Mean ROC-AUC": round(g["roc_auc_mean"].mean(), 3),
                "Mean PR-AUC": round(g["pr_auc_mean"].mean(), 3),
                "Mean Brier": round(g["brier_score_mean"].mean(), 3),
                "Fixed-thresh. sensitivity": round(g["sensitivity_mean"].mean(), 3),
                "Fixed-thresh. specificity": round(g["specificity_mean"].mean(), 3),
                "Balanced accuracy": round(g["balanced_accuracy_mean"].mean(), 3),
            }
        )
    out = pd.DataFrame(rows).sort_values("Architecture").reset_index(drop=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md = out.to_markdown(index=False)
    (TABLES_DIR / "table5_track2_summary.md").write_text(md + "\n")
    path = TABLES_DIR / "table5_track2_summary.md"
    print(f"[assets] wrote {path} ({len(out)} rows, {len(out.columns)} cols)")
    return out


# ---------------------------------------------------------------- Figure 1


def figure1_track1_roc_pr_vs_epsilon():
    """Track 1 ROC-AUC/PR-AUC vs epsilon, both architectures, threshold-
    independent metrics (identical for fixed/calibrated rows by
    construction, so the fixed_threshold rows are used as the single
    representative source)."""
    df = pd.read_csv(
        OUTPUTS_DIR / "track1_formal_dp" / "discrimination_calibration_summary.csv"
    )
    df = df[df["threshold_policy"] == "fixed_threshold"].copy()
    df["eps_x"] = df["config"].apply(
        lambda c: 0 if c == "nonprivate" else float(c.replace("eps_", ""))
    )
    epsilons = sorted(e for e in df["eps_x"].unique() if e != 0)
    x_labels = ["Non-priv"] + [str(int(e)) for e in epsilons]
    x_pos = list(range(len(x_labels)))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, arch in zip(axes, ["logistic", "mlp"]):
        sub = df[df["architecture"] == arch].sort_values("eps_x")
        roc = [sub[sub["eps_x"] == 0]["roc_auc"].iloc[0]] + [
            sub[sub["eps_x"] == e]["roc_auc"].iloc[0] for e in epsilons
        ]
        pr = [sub[sub["eps_x"] == 0]["pr_auc"].iloc[0]] + [
            sub[sub["eps_x"] == e]["pr_auc"].iloc[0] for e in epsilons
        ]
        ax.plot(x_pos, roc, marker="o", linewidth=2, color=BLUE, label="ROC-AUC")
        ax.plot(x_pos, pr, marker="s", linewidth=2, color=ORANGE, label="PR-AUC")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Target epsilon")
        ax.set_ylim(0, 1.02)
        ax.set_title(TRACK1_ARCH_LABELS[arch])
        style_axes(ax)
    axes[0].set_ylabel("Metric value")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2)
    fig.suptitle(
        "Figure 1. Track 1: discrimination (ROC-AUC, PR-AUC) vs. epsilon,\n"
        "patient-level predictions pooled across 3 noise seeds, both architectures",
        y=1.2,
        fontsize=10,
    )
    savefig(fig, "fig1_track1_discrimination_vs_epsilon.png")


# ---------------------------------------------------------------- Figure 2


def figure2_fixed_vs_calibrated_sensitivity():
    df = pd.read_csv(
        OUTPUTS_DIR / "track1_formal_dp" / "discrimination_calibration_summary.csv"
    )
    df["eps_x"] = df["config"].apply(
        lambda c: 0 if c == "nonprivate" else float(c.replace("eps_", ""))
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, arch in zip(axes, ["logistic", "mlp"]):
        sub = df[df["architecture"] == arch].sort_values("eps_x")
        configs = sorted(sub["eps_x"].unique())
        x_labels = ["Non-priv" if c == 0 else str(int(c)) for c in configs]
        x = range(len(configs))
        width = 0.35
        fixed_vals = [
            sub[(sub["eps_x"] == c) & (sub["threshold_policy"] == "fixed_threshold")][
                "sensitivity"
            ].iloc[0]
            for c in configs
        ]
        cal_vals = [
            sub[(sub["eps_x"] == c) & (sub["threshold_policy"] == "youden_calibrated")][
                "sensitivity"
            ].iloc[0]
            for c in configs
        ]
        ax.bar(
            [i - width / 2 for i in x],
            fixed_vals,
            width,
            color=CRITICAL,
            label="Fixed threshold (0.5)",
        )
        ax.bar(
            [i + width / 2 for i in x],
            cal_vals,
            width,
            color=GOOD,
            label="Youden-calibrated",
        )
        for i, v in enumerate(fixed_vals):
            ax.text(
                i - width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK2
            )
        for i, v in enumerate(cal_vals):
            ax.text(
                i + width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK2
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Target epsilon (both DP and non-private shown)")
        ax.set_ylim(0, 1.05)
        ax.set_title(TRACK1_ARCH_LABELS[arch])
        style_axes(ax)
    axes[0].set_ylabel("Sensitivity")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2)
    fig.suptitle(
        "Figure 2. Track 1: fixed vs. identically-calibrated sensitivity,\n"
        "both DP and non-private, same policy applied to both",
        y=1.2,
        fontsize=10,
    )
    savefig(fig, "fig2_fixed_vs_calibrated_sensitivity.png")


# ---------------------------------------------------------------- Figure 3


def figure3_achieved_vs_target_epsilon():
    df = pd.read_csv(OUTPUTS_DIR / "track1_formal_dp" / "achieved_epsilon_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    styles = {"logistic": ("-", "o"), "mlp": ("--", "s")}
    for arch in ["logistic", "mlp"]:
        sub = df[df["architecture"] == arch].sort_values("target_epsilon")
        residual = sub["mean"] - sub["target_epsilon"]
        linestyle, marker = styles[arch]
        ax.plot(
            sub["target_epsilon"],
            residual,
            marker=marker,
            markersize=7,
            markerfacecolor="none",
            markeredgewidth=2,
            linewidth=2,
            linestyle=linestyle,
            color=TRACK1_ARCH_COLORS[arch],
            label=TRACK1_ARCH_LABELS[arch],
        )
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("Target epsilon")
    ax.set_ylabel("Achieved epsilon minus target epsilon")
    ax.set_title(
        "Figure 3. Track 1: DP accountant fidelity (achieved vs. target epsilon)"
    )
    style_axes(ax)
    ax.legend(loc="best")
    savefig(fig, "fig3_epsilon_accountant_fidelity.png")


# ---------------------------------------------------------------- Figure 6


def figure6_track2_discrimination_vs_sensitivity():
    df = pd.read_csv(
        OUTPUTS_DIR
        / "track2_perturbation_robustness"
        / "full"
        / "discrimination_calibration_summary.csv"
    )
    agg = (
        df.groupby("architecture")
        .agg(
            roc_auc=("roc_auc_mean", "mean"),
            sensitivity=("sensitivity_mean", "mean"),
            specificity=("specificity_mean", "mean"),
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(agg))
    width = 0.28
    ax.bar(
        [i - width for i in x],
        agg["roc_auc"],
        width,
        color=BLUE,
        label="ROC-AUC (discrimination)",
    )
    ax.bar(
        [i for i in x],
        agg["sensitivity"],
        width,
        color=CRITICAL,
        label="Fixed-threshold sensitivity",
    )
    ax.bar(
        [i + width for i in x],
        agg["specificity"],
        width,
        color=MUTED,
        label="Fixed-threshold specificity",
    )
    ax.axhline(
        0.5, color=INK2, linewidth=1, linestyle=":", label="Chance (ROC-AUC=0.5)"
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(agg["architecture"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric value")
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=2,
        fontsize=8,
    )
    fig.suptitle(
        "Figure 6. Track 2: discrimination vs. fixed-threshold classification\n"
        "by architecture (mean across full perturbation grid)",
        y=1.28,
        fontsize=10,
    )
    savefig(fig, "fig6_track2_discrimination_vs_threshold.png")


def main():
    table1_dataset_characteristics()
    table2_track1_utility()
    table5_track2_summary()
    figure1_track1_roc_pr_vs_epsilon()
    figure2_fixed_vs_calibrated_sensitivity()
    figure3_achieved_vs_target_epsilon()
    figure6_track2_discrimination_vs_sensitivity()
    print("\n[assets] non-fairness tables/figures complete.")


if __name__ == "__main__":
    main()
