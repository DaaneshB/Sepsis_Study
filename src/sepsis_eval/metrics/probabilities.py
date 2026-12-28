"""Metrics from a probability: AUROC, AUPRC, Brier score, and calibration error.

A missing probability gets the worst possible score, like a blank answer, unless the run
uses blank_policy="exclude".
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

N_BINS = 10


def auroc(y, s) -> float:
    """Area under the ROC curve, with average ranks for ties. NaN if a class is missing."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s) -> float:
    """Average precision: the step-wise area under the precision-recall curve."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    # Tied scores enter together.
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def calibration(y, prob, n_bins: int = N_BINS) -> dict:
    """Brier score, expected calibration error, and the points of the calibration plot."""
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    keep = ~np.isnan(prob)
    y, prob = y[keep], prob[keep]
    if len(y) == 0:
        return {"brier": float("nan"), "ece": float("nan"), "bins": []}
    brier = float(np.mean((prob - y) ** 2))
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=True), 0, n_bins - 1)
    ece, bins = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf, acc, n = float(prob[m].mean()), float(y[m].mean()), int(m.sum())
        ece += n / len(y) * abs(acc - conf)
        bins.append(
            {
                "bin": b,
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "mean_predicted": conf,
                "observed_rate": acc,
                "n": n,
            }
        )
    return {"brier": brier, "ece": float(ece), "bins": bins}


def fill_missing(y, prob):
    """Replace a missing probability with a confidently wrong one: 0 for a positive, 1 for a negative."""
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    return np.where(np.isnan(prob), 1.0 - y, prob)


def score_for_auc(y, prob, policy: str):
    """Labels and scores for AUROC and AUPRC, with blanks handled by policy."""
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    if policy == "exclude":
        keep = ~np.isnan(prob)
        return y[keep], prob[keep]
    # Outside the range 0 to 1, so a blank never ties with a real score.
    return y, np.where(np.isnan(prob), np.where(y == 1, -1.0, 2.0), prob)
