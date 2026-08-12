"""Patient-level / hierarchical bootstrap (Problem H).

Resamples PATIENTS -- the true unit of independence -- not correlated
repeated-CV fold scores (the legacy
src/dp/dp_engine_v2.bootstrap_ci bug: bootstrapping 25 overlapping CV
scores as if independent) and not aggregated fold means. If a patient
appears in multiple out-of-fold rows (multiple CV repeats, multiple
DP-noise replicates/seeds), ALL of that patient's rows travel together
in every resample -- this is the "hierarchical" part: patients are the
outer resampling unit, and the repeat/replicate structure within a
patient's rows is preserved intact rather than treated as additional
independent observations.
"""

import numpy as np
import pandas as pd

from brset_dp_pipeline.statistics.multiplicity import safe_p_value


def bootstrap_p_value(boot_distribution: np.ndarray) -> float:
    """Two-sided bootstrap p-value for the null hypothesis that the
    bootstrapped statistic (e.g. a gap) is zero, using the standard
    (Davison & Hinkley 1997) continuity correction: (count + 1) /
    (n + 1) rather than the raw proportion crossing zero.

    Why this matters (found during the Phase 8 real-data run): a raw
    proportion of 0/n_boot, passed through Problem H.12's p=0 floor
    (multiplicity.safe_p_value), produces an arbitrarily tiny value
    (1e-300) that then collapses right back to a DISPLAYED 0.0 the
    moment it is rounded for a table -- silently reintroducing the
    exact p=0.0 reporting bug that floor exists to prevent. The
    continuity-corrected value instead reflects the true resolution
    limit of a FINITE bootstrap (e.g. ~1/301 with n_boot=300), which
    survives ordinary rounding intact and is honest about what a
    finite number of replicates can actually resolve."""
    n = len(boot_distribution)
    if n == 0:
        return float("nan")
    count_le = int((boot_distribution <= 0).sum())
    count_ge = int((boot_distribution >= 0).sum())
    p_le = (count_le + 1) / (n + 1)
    p_ge = (count_ge + 1) / (n + 1)
    return safe_p_value(2 * min(p_le, p_ge, 0.5))


def patient_level_bootstrap(
    oof_df: pd.DataFrame,
    statistic_fn,
    n_boot: int = 2000,
    patient_id_col: str = "patient_group_id",
    ci: float = 0.95,
    random_seed: int = 0,
) -> dict:
    """statistic_fn(df) -> float, computed on a resampled set of
    patients (drawn with replacement; every row belonging to a
    resampled patient is included). Returns the point estimate (on the
    full, unresampled data), a percentile CI, and the boot
    distribution."""
    rng = np.random.default_rng(random_seed)
    patient_ids = oof_df[patient_id_col].unique()
    n_patients = len(patient_ids)
    grouped = dict(tuple(oof_df.groupby(patient_id_col)))

    point_estimate = statistic_fn(oof_df)
    raw_boot_stats = []
    for _ in range(n_boot):
        sampled_ids = rng.choice(patient_ids, size=n_patients, replace=True)
        resampled = pd.concat([grouped[pid] for pid in sampled_ids], ignore_index=True)
        raw_boot_stats.append(statistic_fn(resampled))
    boot_stats = np.array([b for b in raw_boot_stats if b == b])  # drop NaN replicates

    if len(boot_stats) == 0:
        return {
            "point_estimate": point_estimate,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "boot_distribution": boot_stats,
            "n_boot_valid": 0,
            "n_patients": n_patients,
        }
    lo = np.percentile(boot_stats, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_stats, (1 + ci) / 2 * 100)
    return {
        "point_estimate": point_estimate,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "boot_distribution": boot_stats,
        "n_boot_valid": len(boot_stats),
        "n_patients": n_patients,
    }


def bootstrap_gap_directly(
    oof_df_with_groups: pd.DataFrame,
    group_col: str,
    metric_fn,
    n_boot: int = 2000,
    patient_id_col: str = "patient_group_id",
    ci: float = 0.95,
    random_seed: int = 0,
) -> dict:
    """Bootstraps the max-min GAP statistic DIRECTLY within each
    bootstrap replicate -- never by subtracting the endpoints of two
    separately-bootstrapped per-group CIs (Problem H.5; this is the
    exact bug in the legacy experiment_e_full.compute_gap:
    gap_lo = best.ci_lower - worst.ci_upper). metric_fn(group_df) ->
    float, applied to each group's resampled rows within one
    replicate; groups with fewer than 2 non-NaN values in a replicate
    are excluded from that replicate's gap (not treated as zero)."""

    def gap_statistic(df):
        vals = []
        for _name, g in df.groupby(group_col, observed=True):
            v = metric_fn(g)
            if v == v:  # not NaN
                vals.append(v)
        if len(vals) < 2:
            return np.nan
        return max(vals) - min(vals)

    return patient_level_bootstrap(
        oof_df_with_groups, gap_statistic, n_boot, patient_id_col, ci, random_seed
    )
