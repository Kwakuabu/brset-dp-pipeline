"""Equivalence testing (Problem H.14): "If the claim concerns
equivalence or stability, define a scientifically meaningful
equivalence margin before testing and use equivalence testing." Never
interpret a non-significant difference test as proof of invariance
(Problem H.13) -- this is the corrected replacement for the legacy
experiment_e_full.py pattern of labeling a non-significant Friedman
test result "INVARIANT".
"""

import numpy as np
from scipy import stats

from brset_dp_pipeline.statistics.multiplicity import safe_p_value


def tost_equivalence_test(differences, margin: float, alpha: float = 0.05) -> dict:
    """Two one-sided tests (TOST) for equivalence of paired
    differences within +/- margin. `margin` must be decided BEFORE
    running this test, based on a scientifically meaningful threshold
    (e.g. a difference too small to matter clinically) -- never chosen
    post-hoc to make a result come out "equivalent"."""
    if margin <= 0:
        raise ValueError("margin must be positive and prespecified")
    diffs = np.asarray(differences, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    if n < 2:
        return {
            "equivalent": None,
            "p_value": np.nan,
            "mean_difference": np.nan,
            "margin": margin,
            "n": n,
            "reason": "insufficient data (n < 2)",
        }

    mean = float(diffs.mean())
    se = diffs.std(ddof=1) / np.sqrt(n)
    if se == 0:
        equivalent = abs(mean) < margin
        return {
            "equivalent": bool(equivalent),
            "p_value": safe_p_value(0.0 if equivalent else 1.0),
            "mean_difference": mean,
            "margin": margin,
            "n": n,
        }

    t_lower = (mean - (-margin)) / se  # H0: true difference <= -margin
    t_upper = (mean - margin) / se  # H0: true difference >= +margin
    p_lower = 1 - stats.t.cdf(t_lower, df=n - 1)
    p_upper = stats.t.cdf(t_upper, df=n - 1)
    p_tost = max(
        p_lower, p_upper
    )  # equivalence requires BOTH one-sided tests to reject

    return {
        "equivalent": bool(p_tost < alpha),
        "p_value": safe_p_value(p_tost),
        "mean_difference": mean,
        "margin": margin,
        "alpha": alpha,
        "n": n,
    }
