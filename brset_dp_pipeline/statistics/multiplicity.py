"""Multiple-comparison correction and safe p-value handling
(Problem H.9-12).
"""

import numpy as np

P_VALUE_FLOOR = 1e-300  # a p-value must never be reported as exactly 0.0


def safe_p_value(p: float, floor: float = P_VALUE_FLOOR) -> float:
    if p != p:  # NaN passes through
        return p
    return max(float(p), floor)


def holm_correction(p_values: list) -> list:
    """Holm-Bonferroni step-down correction. Returns adjusted p-values
    in the SAME order as the input."""
    p = np.array([safe_p_value(x) for x in p_values], dtype=float)
    n = len(p)
    order = np.argsort(p)  # ascending
    adjusted_sorted = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min((n - rank) * p[idx], 1.0)
        running_max = max(running_max, val)
        adjusted_sorted[rank] = running_max
    adjusted = np.empty(n)
    adjusted[order] = adjusted_sorted
    return [safe_p_value(v) for v in adjusted]


def benjamini_hochberg_correction(p_values: list) -> list:
    """Benjamini-Hochberg step-up FDR correction. Returns adjusted
    p-values in the SAME order as the input."""
    p = np.array([safe_p_value(x) for x in p_values], dtype=float)
    n = len(p)
    order_desc = np.argsort(p)[::-1]  # largest p-value first
    adjusted_desc = np.empty(n)
    running_min = 1.0
    for rank, idx in enumerate(order_desc):
        original_rank = n - rank  # 1-indexed rank when sorted ascending
        val = min(p[idx] * n / original_rank, 1.0)
        running_min = min(running_min, val)
        adjusted_desc[rank] = running_min
    adjusted = np.empty(n)
    adjusted[order_desc] = adjusted_desc
    return [safe_p_value(v) for v in adjusted]
