#!/usr/bin/env python3
"""Generates the concise manuscript draft's fairness tables (3, 4) and
figures (4, 5) from outputs/fairness_corrected/ -- the corrected,
like-for-like threshold-policy fairness analysis (Part B of the
independent-audit correction). Primary analysis: youden_calibrated.
Every number loaded from an existing CSV, nothing hand-typed.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs" / "fairness_corrected"
DRAFT_DIR = REPO_ROOT / "manuscript" / "draft_for_human_review"
FIGURES_DIR = DRAFT_DIR / "figures"
TABLES_DIR = DRAFT_DIR / "tables"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

TRACK1_ARCH_COLORS = {"logistic": BLUE, "mlp": ORANGE}
TRACK1_ARCH_LABELS = {"logistic": "Logistic Regression", "mlp": "MLP"}

PRIMARY_AXES = ["sex", "age_band", "diabetes_status"]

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
    print(f"[fairness-assets] wrote {path}")


def _parse_config(config: str):
    if config.endswith("_nonprivate"):
        return "Non-private", 0.0
    eps = float(config.split("_eps_")[1])
    return f"eps={eps:g}", eps


# ---------------------------------------------------------------- Table 3


def table3_primary_fairness_comparison():
    gap = pd.read_csv(OUTPUTS_DIR / "youden_calibrated" / "gap_summary.csv")
    rows = []
    for scheme in PRIMARY_AXES:
        for arch in ["logistic", "mlp"]:
            sub = gap[(gap["scheme"] == scheme) & (gap["architecture"] == arch)]
            nonpriv = sub[sub["config"].str.endswith("_nonprivate")].iloc[0]
            dp_rows = sub[~sub["config"].str.endswith("_nonprivate")]
            dp_mean = dp_rows["sensitivity_gap_point_estimate"].mean()
            dp_min = dp_rows["sensitivity_gap_point_estimate"].min()
            dp_max = dp_rows["sensitivity_gap_point_estimate"].max()
            rows.append(
                {
                    "Axis": scheme,
                    "Architecture": TRACK1_ARCH_LABELS[arch],
                    "Non-private gap [95% CI]": (
                        f"{nonpriv['sensitivity_gap_point_estimate']:.3f} "
                        f"[{nonpriv['sensitivity_gap_ci_lower']:.3f}, "
                        f"{nonpriv['sensitivity_gap_ci_upper']:.3f}]"
                    ),
                    "DP gap, mean (range) across eps 1-8": (
                        f"{dp_mean:.3f} ({dp_min:.3f}-{dp_max:.3f})"
                    ),
                    "Non-private Holm-adj. p": round(
                        nonpriv["permutation_p_value_holm_adjusted"], 4
                    ),
                    "DP Holm-adj. p, range": (
                        f"{dp_rows['permutation_p_value_holm_adjusted'].min():.4f}-"
                        f"{dp_rows['permutation_p_value_holm_adjusted'].max():.4f}"
                    ),
                    "Stable groups": int(nonpriv["n_stable_groups"]),
                }
            )
    out = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md = out.to_markdown(index=False)
    path = TABLES_DIR / "table3_primary_fairness_comparison.md"
    path.write_text(md + "\n")
    print(f"[fairness-assets] wrote {path} ({len(out)} rows, {len(out.columns)} cols)")
    return out


# ---------------------------------------------------------------- Table 4


def table4_intersectional_fairness():
    gap = pd.read_csv(OUTPUTS_DIR / "youden_calibrated" / "gap_summary.csv")
    scheme = "sex_x_age_x_diabetes"
    rows = []
    for arch in ["logistic", "mlp"]:
        sub = gap[(gap["scheme"] == scheme) & (gap["architecture"] == arch)]
        nonpriv = sub[sub["config"].str.endswith("_nonprivate")].iloc[0]
        dp_rows = sub[~sub["config"].str.endswith("_nonprivate")]
        rows.append(
            {
                "Architecture": TRACK1_ARCH_LABELS[arch],
                "Scheme": "Sex x Age x Diabetes (12 groups)",
                "Non-private gap [95% CI]": (
                    f"{nonpriv['sensitivity_gap_point_estimate']:.3f} "
                    f"[{nonpriv['sensitivity_gap_ci_lower']:.3f}, "
                    f"{nonpriv['sensitivity_gap_ci_upper']:.3f}]"
                ),
                "DP gap, mean (range)": (
                    f"{dp_rows['sensitivity_gap_point_estimate'].mean():.3f} "
                    f"({dp_rows['sensitivity_gap_point_estimate'].min():.3f}-"
                    f"{dp_rows['sensitivity_gap_point_estimate'].max():.3f})"
                ),
                "Best-performing subgroup (non-priv.)": nonpriv[
                    "sensitivity_gap_best_group"
                ],
                "Worst-performing subgroup (non-priv.)": nonpriv[
                    "sensitivity_gap_worst_group"
                ],
                "Stable groups / 12": int(nonpriv["n_stable_groups"]),
            }
        )
    out = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    md = out.to_markdown(index=False)
    path = TABLES_DIR / "table4_intersectional_fairness.md"
    path.write_text(md + "\n")
    print(f"[fairness-assets] wrote {path} ({len(out)} rows, {len(out.columns)} cols)")
    return out


# ---------------------------------------------------------------- Figure 4


def figure4_corrected_fairness_gaps():
    gap = pd.read_csv(OUTPUTS_DIR / "youden_calibrated" / "gap_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharex=True)
    for ax, scheme in zip(axes, PRIMARY_AXES):
        sub = gap[gap["scheme"] == scheme]
        for arch in ["logistic", "mlp"]:
            arch_sub = sub[sub["architecture"] == arch].copy()
            arch_sub["label"], arch_sub["eps_x"] = zip(
                *arch_sub["config"].map(_parse_config)
            )
            arch_sub = arch_sub.sort_values("eps_x")
            x = range(len(arch_sub))
            y = arch_sub["sensitivity_gap_point_estimate"]
            lo = y - arch_sub["sensitivity_gap_ci_lower"]
            hi = arch_sub["sensitivity_gap_ci_upper"] - y
            ax.errorbar(
                x,
                y,
                yerr=[lo, hi],
                marker="o",
                markersize=4,
                linewidth=2,
                capsize=3,
                color=TRACK1_ARCH_COLORS[arch],
                label=TRACK1_ARCH_LABELS[arch],
            )
        ax.set_xticks(list(range(len(arch_sub))))
        ax.set_xticklabels(arch_sub["label"])
        ax.set_title(scheme.replace("_", " ").title())
        ax.set_ylim(bottom=0)
        style_axes(ax)
    axes[0].set_ylabel("Sensitivity gap (best - worst group)")
    for ax in axes:
        ax.set_xlabel("Configuration")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    fig.suptitle(
        "Figure 4. Corrected sensitivity gaps under the identical\n"
        "Youden-calibrated threshold policy, both DP and non-private "
        "(bootstrap 95% CI, patient-level)",
        y=1.16,
        fontsize=10,
    )
    savefig(fig, "fig4_corrected_fairness_gaps.png")


# ---------------------------------------------------------------- Figure 5


def figure5_intersectional_heatmap():
    sm = pd.read_csv(OUTPUTS_DIR / "youden_calibrated" / "subgroup_metrics_summary.csv")
    scheme = "sex_x_age_x_diabetes"
    sub = sm[sm["scheme"] == scheme].copy()
    configs = [
        "logistic_nonprivate",
        "logistic_eps_2.0",
        "mlp_nonprivate",
        "mlp_eps_2.0",
    ]
    config_labels = [
        "Logistic\n(non-private)",
        "Logistic\n(eps=2.0)",
        "MLP\n(non-private)",
        "MLP\n(eps=2.0)",
    ]
    sub = sub[sub["config"].isin(configs)]
    groups = sorted(sub[scheme].unique())

    matrix = pd.DataFrame(index=groups, columns=configs, dtype=float)
    for _, row in sub.iterrows():
        matrix.loc[row[scheme], row["config"]] = row["sensitivity"]

    fig, ax = plt.subplots(figsize=(6.5, 7))
    im = ax.imshow(matrix.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(config_labels)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    for i in range(len(groups)):
        for j in range(len(configs)):
            val = matrix.values[i, j]
            if val == val:
                text_color = "white" if val > 0.55 else INK
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )
    ax.set_title(
        "Figure 5. Subgroup sensitivity, sex x age x diabetes,\n"
        "Youden-calibrated threshold, non-private vs. eps=2.0"
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sensitivity")
    for spine in ax.spines.values():
        spine.set_visible(False)
    savefig(fig, "fig5_intersectional_heatmap_corrected.png")


def main():
    table3_primary_fairness_comparison()
    table4_intersectional_fairness()
    figure4_corrected_fairness_gaps()
    figure5_intersectional_heatmap()
    print("\n[fairness-assets] fairness tables/figures complete.")


if __name__ == "__main__":
    main()
