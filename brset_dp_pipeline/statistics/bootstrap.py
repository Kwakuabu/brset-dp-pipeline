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


def _max_min_gap(df: pd.DataFrame, group_by, metric_fn) -> float:
    """Shared max-min gap statistic: metric_fn(group_df) -> float,
    applied per group, gap = max - min across groups with a non-NaN
    value (a group with too few non-NaN values in a given replicate
    is EXCLUDED from that replicate's gap, never treated as zero).
    `group_by` may be a column name in df, or any array-like of the
    same length as df (both are valid pandas groupby() inputs) -- the
    array-like form lets permutation_gap_p_value reuse this exact
    logic against a permuted label array without copying or mutating
    df."""
    vals = []
    for _name, g in df.groupby(group_by, observed=True):
        v = metric_fn(g)
        if v == v:  # not NaN
            vals.append(v)
    if len(vals) < 2:
        return np.nan
    return max(vals) - min(vals)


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
    are excluded from that replicate's gap (not treated as zero).

    This function's bootstrap distribution is appropriate for a CI
    (how much would this gap vary under patient resampling) but must
    NOT be fed to bootstrap_p_value() to test "is the gap zero" --
    see permutation_gap_p_value() below for why, and for the correct
    significance test for this statistic."""
    return patient_level_bootstrap(
        oof_df_with_groups,
        lambda df: _max_min_gap(df, group_col, metric_fn),
        n_boot,
        patient_id_col,
        ci,
        random_seed,
    )


def permutation_gap_p_value(
    oof_df_with_group: pd.DataFrame,
    group_col: str,
    metric_fn,
    n_perm: int = 300,
    patient_id_col: str = "patient_group_id",
    random_seed: int = 0,
) -> float:
    """One-sided permutation p-value for the null hypothesis that
    group membership is unrelated to the metric, for the max-min GAP
    statistic computed by _max_min_gap.

    Why this exists (found during manuscript review of the Phase 8
    real-data run): the obvious-looking approach --
    bootstrap_p_value(bootstrap_gap_directly(...)["boot_distribution"])
    -- silently produces the same p-value for every gap regardless of
    its size. bootstrap_p_value tests whether a statistic's bootstrap
    (sampling) distribution straddles zero, which is the right test
    for a SIGNED statistic (e.g. group_A_metric - group_B_metric, which
    can legitimately land on either side of zero). A max-min GAP is
    non-negative by construction: with >=2 groups and any real-valued
    metric, the empirical max will essentially never exactly equal the
    empirical min, so its bootstrap distribution is (almost) always
    strictly positive REGARDLESS of whether the true, population-level
    gap is large or approximately zero -- the "sampling noise floor"
    alone guarantees significance under that test. bootstrap_p_value
    itself is correct (see its tests); the bug was applying it to a
    statistic whose sampling distribution can never straddle zero even
    under a true null.

    The correct null here is "no association between group membership
    and outcome" -- i.e. would randomly reassigning the SAME group
    labels across the SAME patients (preserving group sizes) produce a
    gap at least as large as the one actually observed? That is what
    this function tests: permutes patient-level group labels (never
    row-level -- attach_group_labels's validate="many_to_one" and
    real-world demographics guarantee one label per patient, so a
    permutation must move whole patients, never split one patient's
    repeated rows across two groups within a single replicate),
    recomputes the max-min gap on each permutation, and reports the
    continuity-corrected (Davison & Hinkley) one-sided proportion of
    permuted gaps at least as large as the observed one."""
    observed_gap = _max_min_gap(oof_df_with_group, group_col, metric_fn)
    if observed_gap != observed_gap:  # NaN: fewer than 2 groups present
        return float("nan")

    patient_labels = (
        oof_df_with_group[[patient_id_col, group_col]]
        .drop_duplicates(subset=patient_id_col)
        .set_index(patient_id_col)[group_col]
    )
    patient_ids = patient_labels.index.to_numpy()
    label_values = patient_labels.to_numpy()
    patient_pos = {pid: i for i, pid in enumerate(patient_ids)}
    row_pos = oof_df_with_group[patient_id_col].map(patient_pos).to_numpy()

    rng = np.random.default_rng(random_seed)
    count_ge = 0
    n_valid = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(label_values)
        permuted_row_labels = shuffled[row_pos]
        perm_gap = _max_min_gap(oof_df_with_group, permuted_row_labels, metric_fn)
        if perm_gap == perm_gap:  # not NaN
            n_valid += 1
            if perm_gap >= observed_gap:
                count_ge += 1

    if n_valid == 0:
        return float("nan")
    return safe_p_value((count_ge + 1) / (n_valid + 1))
