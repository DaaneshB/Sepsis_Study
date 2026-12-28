"""Exact McNemar test for paired answers, and Holm correction for several tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar_counts(correct_a, correct_b) -> tuple[int, int]:
    """Discordant pairs: (A right and B wrong, A wrong and B right).

    Report these next to the p-value. With few discordant pairs, the p-value says little.
    """
    a = np.asarray(correct_a).astype(int)
    b = np.asarray(correct_b).astype(int)
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    return n01, n10


def mcnemar(correct_a, correct_b) -> float:
    """Exact two-sided McNemar p-value."""
    n01, n10 = mcnemar_counts(correct_a, correct_b)
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(n01, n01 + n10, 0.5).pvalue)


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Which tests are significant with a family-wise error rate of alpha."""
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out, prev = {}, True
    for i, (name, p) in enumerate(ordered):
        reject = prev and (p <= alpha / (m - i))
        out[name] = reject
        prev = reject
    return out


def holm_adjusted(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values: never decreasing down the ordered list, at most 1."""
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out
