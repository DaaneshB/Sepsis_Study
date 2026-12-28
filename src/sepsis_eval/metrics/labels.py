"""Metrics from the 0/1 answers: precision, recall, specificity, F1, accuracy, and kappa.

A blank answer counts as wrong: a missed case on a positive note, and a false alarm on a
negative one.
"""

from __future__ import annotations

import numpy as np


def confusion(y, pred) -> dict:
    """Count tp, fp, fn, and tn. NaN in `pred` is a blank answer and counts as wrong."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=float)
    blank = np.isnan(pred)
    p = np.where(blank, 1 - y, pred).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def ratio(a, b) -> float:
    return a / b if b else float("nan")


def label_metrics(c: dict) -> dict:
    """Every metric that comes from tp, fp, fn, and tn."""
    precision = ratio(c["tp"], c["tp"] + c["fp"])
    recall = ratio(c["tp"], c["tp"] + c["fn"])
    denom = 2 * c["tp"] + c["fp"] + c["fn"]
    f1 = 2 * c["tp"] / denom if denom else float("nan")
    specificity = ratio(c["tn"], c["tn"] + c["fp"])
    n = sum(c.values())
    acc = ratio(c["tp"] + c["tn"], n)
    # Cohen's kappa against the reference label: agreement beyond chance (Pak et al. 2025).
    if n:
        p_yes = ((c["tp"] + c["fp"]) / n) * ((c["tp"] + c["fn"]) / n)
        p_no = ((c["fn"] + c["tn"]) / n) * ((c["fp"] + c["tn"]) / n)
        pe = p_yes + p_no
        kappa = (acc - pe) / (1 - pe) if pe < 1 else float("nan")
    else:
        kappa = float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "npv": ratio(c["tn"], c["tn"] + c["fn"]),
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": f1,
        "accuracy": acc,
        "kappa": kappa,
        "positive_rate": ratio(c["tp"] + c["fp"], n),
    }


def at_prevalence(recall: float, specificity: float, prevalence: float) -> tuple[float, float]:
    """PPV and NPV at a given prevalence.

    A test set that is balanced by design inflates PPV. These use the cohort's own rate.
    """
    tp = recall * prevalence
    fp = (1 - specificity) * (1 - prevalence)
    tn = specificity * (1 - prevalence)
    fn = (1 - recall) * prevalence
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    return ppv, npv
