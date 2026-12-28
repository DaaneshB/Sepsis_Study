"""Scores for one model on one outcome, and paired tests between models (Step 6)."""

from .cell import (
    PARSE_GATE,
    answer_arrays,
    bootstrap_cis,
    cell_metrics,
    correct_vector,
    evidence_flags,
)
from .labels import at_prevalence, confusion, label_metrics
from .paired import holm_adjusted, holm_bonferroni, mcnemar, mcnemar_counts
from .probabilities import auprc, auroc, calibration, fill_missing, score_for_auc

__all__ = [
    "PARSE_GATE",
    "answer_arrays",
    "at_prevalence",
    "auprc",
    "auroc",
    "bootstrap_cis",
    "calibration",
    "cell_metrics",
    "confusion",
    "correct_vector",
    "evidence_flags",
    "fill_missing",
    "holm_adjusted",
    "holm_bonferroni",
    "label_metrics",
    "mcnemar",
    "mcnemar_counts",
    "score_for_auc",
]
