#!/usr/bin/env python3
"""Generates publication figures from the real Phase 8 result
artifacts under outputs/ (never from outputs/legacy_pre_methodology_v2/,
never from hand-typed numbers -- every value plotted is read from a
CSV written by a run_*.py script).

Writes PNG files to outputs/figures/. Run after the outputs/ CSVs
exist (i.e. after scripts/build_real_patient_table.py, run_track1_full.py,
run_track1_threshold_recalibrated.py, run_track2_full.py,
run_fairness_analysis_expanded.py have all been run).

    python3 scripts/generate_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Colors: docs/audit -- see the dataviz skill's reference palette
# (references/palette.md). Categorical hues used in the fixed,
# validated adjacent-pair order; status colors reserved for the one
# figure (threshold recalibration) that is genuinely a before/after
# failure-vs-fixed state, not an arbitrary category.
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
METRIC_COLORS = {
    "accuracy": BLUE,
    "sensitivity": ORANGE,
    "specificity": AQUA,
    "roc_auc": YELLOW,
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "roc_auc": "ROC-AUC",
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
    print(f"[figures] wrote {path}")


def fig1_track1_privacy_utility_tradeoff():
    """Track 1 (DP-SGD): default-threshold accuracy/sensitivity/
    specificity/ROC-AUC vs. epsilon, both architectures, non-private
    comparator included as a reference point."""
    summary = pd.read_csv(OUTPUTS_DIR / "track1_formal_dp" / "summary.csv")
    nonpriv = pd.read_csv(OUTPUTS_DIR / "track1_formal_dp" / "nonprivate_summary.csv")

    metrics = ["accuracy", "sensitivity", "specificity", "roc_auc"]
    architectures = ["logistic", "mlp"]
    epsilons = sorted(summary["target_epsilon"].unique())
    x_labels = ["Non-priv"] + [str(e) for e in epsilons]
    x_pos = list(range(len(x_labels)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, arch in zip(axes, architectures):
        arch_summary = (
            summary[summary["architecture"] == arch]
            .groupby("target_epsilon")[metrics]
            .mean()
        )
        arch_nonpriv = nonpriv[nonpriv["architecture"] == arch][metrics].mean()

        for metric in metrics:
            y = [arch_nonpriv[metric]] + [arch_summary.loc[e, metric] for e in epsilons]
            ax.plot(
                x_pos,
                y,
                marker="o",
                markersize=4,
                linewidth=2,
                color=METRIC_COLORS[metric],
                label=METRIC_LABELS[metric],
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Target epsilon")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(TRACK1_ARCH_LABELS[arch])
        style_axes(ax)

    axes[0].set_ylabel("Metric value")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4)
    fig.suptitle(
        "Track 1 (DP-SGD): default-threshold utility vs. privacy budget",
        y=1.2,
        fontsize=11,
    )
    savefig(fig, "fig1_track1_privacy_utility_tradeoff.png")


def fig3_threshold_recalibration():
    """Track 1: sensitivity at the default 0.5 threshold vs. the
    inner-validation-calibrated threshold, both architectures, all
    epsilons -- the failure-mode/fixed comparison."""
    df = pd.read_csv(
        OUTPUTS_DIR / "track1_formal_dp" / "threshold_recalibrated_summary.csv"
    )
    architectures = ["logistic", "mlp"]
    epsilons = sorted(df["target_epsilon"].unique())
    x = range(len(epsilons))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, arch in zip(axes, architectures):
        sub = df[df["architecture"] == arch]
        default_vals = [
            sub[
                (sub["target_epsilon"] == e)
                & (sub["threshold_policy"] == "default_0.5")
            ]["sensitivity"].iloc[0]
            for e in epsilons
        ]
        calibrated_vals = [
            sub[
                (sub["target_epsilon"] == e)
                & (sub["threshold_policy"] == "nested_calibrated")
            ]["sensitivity"].iloc[0]
            for e in epsilons
        ]
        ax.bar(
            [i - width / 2 for i in x],
            default_vals,
            width,
            color=CRITICAL,
            label="Default threshold (0.5)",
        )
        ax.bar(
            [i + width / 2 for i in x],
            calibrated_vals,
            width,
            color=GOOD,
            label="Inner-validation-calibrated threshold",
        )
        # Default-threshold bars round to ~0 height and would
        # otherwise be visually indistinguishable from "no data" --
        # label every bar so the near-zero collapse is legible rather
        # than looking like a missing series.
        for i, v in zip(x, default_vals):
            ax.text(
                i - width / 2,
                0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK2,
            )
        for i, v in zip(x, calibrated_vals):
            ax.text(
                i + width / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK2,
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(e) for e in epsilons])
        ax.set_xlabel("Target epsilon")
        ax.set_ylim(0, 1.02)
        ax.set_title(TRACK1_ARCH_LABELS[arch])
        style_axes(ax)

    axes[0].set_ylabel("Sensitivity")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2)
    fig.suptitle(
        "Track 1: threshold recalibration recovers sensitivity", y=1.18, fontsize=11
    )
    savefig(fig, "fig3_threshold_recalibration.png")


def fig4_track2_architecture_comparison():
    """Track 2, full prespecified grid: sensitivity vs. epsilon by
    architecture, faceted by mechanism."""
    df = pd.read_csv(
        OUTPUTS_DIR / "track2_perturbation_robustness" / "full" / "summary.csv"
    )
    mechanisms = sorted(df["mechanism"].unique())
    architectures = sorted(df["architecture"].unique())

    fig, axes = plt.subplots(1, len(mechanisms), figsize=(11, 4.2), sharey=True)
    for ax, mech in zip(axes, mechanisms):
        sub = df[df["mechanism"] == mech]
        for arch in architectures:
            arch_sub = sub[sub["architecture"] == arch].sort_values("target_epsilon")
            ax.plot(
                arch_sub["target_epsilon"],
                arch_sub["sensitivity"],
                marker="o",
                markersize=3,
                linewidth=2,
                color=TRACK2_ARCH_COLORS[arch],
                label=arch,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Target epsilon (log scale)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(mech.capitalize() + " mechanism")
        style_axes(ax)

    axes[0].set_ylabel("Sensitivity")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4)
    fig.suptitle(
        "Track 2 (full grid): sensitivity vs. epsilon by architecture",
        y=1.2,
        fontsize=11,
    )
    savefig(fig, "fig4_track2_architecture_comparison.png")


def fig2_epsilon_accountant_fidelity():
    """Track 1: achieved epsilon (Opacus RDP accountant) minus target
    epsilon, both architectures -- shows the accountant tracks the
    target closely rather than being assumed equal to it. The two
    architectures' residuals are numerically identical (the RDP
    accountant depends only on the noise multiplier/sampling
    rate/step count, not the model architecture) -- distinct
    linestyles/markers are used so both series stay visible when
    perfectly overlapping, rather than one silently hiding the other."""
    df = pd.read_csv(OUTPUTS_DIR / "track1_formal_dp" / "achieved_epsilon_summary.csv")
    architectures = sorted(df["architecture"].unique())
    styles = {"logistic": ("-", "o"), "mlp": ("--", "s")}

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arch in architectures:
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
    ax.set_ylabel("Achieved epsilon − target epsilon")
    ax.set_title("Track 1: DP accountant fidelity")
    style_axes(ax)
    ax.legend(loc="best")
    savefig(fig, "fig2_epsilon_accountant_fidelity.png")


def fig6_fairness_gaps_by_axis():
    """Fairness: sensitivity gap vs. epsilon for four demographic
    axes (sex, diabetes_status, age_band, and the three-way
    intersection), both architectures, with bootstrap CIs -- shows
    the axis-dependent, non-monotonic effect of DP on subgroup gaps."""
    df = pd.read_csv(OUTPUTS_DIR / "fairness" / "gap_summary_expanded.csv")
    schemes = ["sex", "diabetes_status", "age_band", "sex_x_age_x_diabetes"]
    scheme_titles = {
        "sex": "Sex",
        "diabetes_status": "Diabetes status",
        "age_band": "Age band",
        "sex_x_age_x_diabetes": "Sex x age x diabetes (3-way)",
    }
    architectures = ["logistic", "mlp"]

    def parse_x(config):
        if config.endswith("_nonprivate"):
            return 0
        return float(config.split("_eps_")[1])

    df = df.copy()
    df["_x"] = df["config"].apply(parse_x)
    epsilons = sorted(e for e in df["_x"].unique() if e != 0)
    x_positions = {0: 0}
    for i, e in enumerate(epsilons, start=1):
        x_positions[e] = i
    x_labels = ["Non-priv"] + [str(e) for e in epsilons]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
    for ax, scheme in zip(axes.flat, schemes):
        sub = df[df["scheme"] == scheme]
        for arch in architectures:
            arch_sub = sub[sub["architecture"] == arch].sort_values("_x")
            xs = [x_positions[v] for v in arch_sub["_x"]]
            ys = arch_sub["sensitivity_gap_point_estimate"]
            lo = (
                arch_sub["sensitivity_gap_point_estimate"]
                - arch_sub["sensitivity_gap_ci_lower"]
            )
            hi = (
                arch_sub["sensitivity_gap_ci_upper"]
                - arch_sub["sensitivity_gap_point_estimate"]
            )
            ax.errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                marker="o",
                markersize=4,
                linewidth=2,
                capsize=3,
                color=TRACK1_ARCH_COLORS[arch],
                label=TRACK1_ARCH_LABELS[arch],
            )
        ax.set_xticks(list(x_positions.values()))
        ax.set_xticklabels(x_labels)
        ax.set_title(scheme_titles[scheme])
        ax.set_ylim(bottom=0)
        style_axes(ax)

    axes[0, 0].set_ylabel("Sensitivity gap (best − worst group)")
    axes[1, 0].set_ylabel("Sensitivity gap (best − worst group)")
    for ax in axes[1, :]:
        ax.set_xlabel("Target epsilon")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2)
    fig.suptitle(
        "Sensitivity gap vs. epsilon by demographic axis "
        "(bootstrap 95% CI, threshold-calibrated predictions)",
        y=1.08,
        fontsize=11,
    )
    savefig(fig, "fig6_fairness_gaps_by_axis.png")


def fig5_intersectional_sensitivity_heatmap():
    """Subgroup-level sensitivity heatmap for the full sex x age x
    diabetes intersection, non-private baseline vs. epsilon=2.0,
    both architectures -- shows exactly which subgroups the
    aggregate gap numbers in fig5 are summarizing."""
    df = pd.read_csv(OUTPUTS_DIR / "fairness" / "subgroup_metrics_summary_expanded.csv")
    sub = df[df["scheme"] == "sex_x_age_x_diabetes"].copy()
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
    groups = sorted(sub["sex_x_age_x_diabetes"].unique())

    matrix = pd.DataFrame(index=groups, columns=configs, dtype=float)
    for _, row in sub.iterrows():
        matrix.loc[row["sex_x_age_x_diabetes"], row["config"]] = row["sensitivity"]

    fig, ax = plt.subplots(figsize=(6.5, 7))
    im = ax.imshow(matrix.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(config_labels)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    for i in range(len(groups)):
        for j in range(len(configs)):
            val = matrix.values[i, j]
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
    ax.set_title("Subgroup sensitivity: sex x age x diabetes intersection")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sensitivity")
    for spine in ax.spines.values():
        spine.set_visible(False)
    savefig(fig, "fig5_intersectional_sensitivity_heatmap.png")


def main():
    # Numbered to match the order figures actually appear in the
    # built manuscript (manuscript/v2/build_manuscript_v2.py's
    # FIGURES_MANIFEST), not the order they're implemented here.
    fig1_track1_privacy_utility_tradeoff()
    fig2_epsilon_accountant_fidelity()
    fig3_threshold_recalibration()
    fig4_track2_architecture_comparison()
    fig5_intersectional_sensitivity_heatmap()
    fig6_fairness_gaps_by_axis()
    print(f"\n[figures] all figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
