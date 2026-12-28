"""Choose which figures a results folder gets.

ROC and precision-recall curves are never drawn, because their steps are patient counts. Bars
of AUROC and AUPRC with confidence intervals take their place.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import metrics
from ..config import MODELS
from . import plots

ARM_NAMES = {"A": "full note", "B": "model summary"}
BARS = (
    ("f1", "f1_by_model.png", "F1 by outcome"),
    ("auroc_token", "auroc_by_model.png", "AUROC (token probability) by outcome"),
    ("auroc_self", "auroc_self_by_model.png", "AUROC (self-reported probability) by outcome"),
    ("auprc_token", "auprc_by_model.png", "AUPRC (token probability) by outcome"),
)


def write_figures(
    answers: pd.DataFrame, table: pd.DataFrame, pairs: pd.DataFrame, folder: Path, blank_policy: str
) -> None:
    """Draw every figure. `table` and `pairs` are the shareable versions."""
    for (outcome, arm, variant), g in answers.groupby(["outcome", "arm", "variant"], sort=False):
        tag = f"{outcome}_arm{arm}" + ("" if variant == "original" else f"_{variant}")
        title = f"{outcome} · {ARM_NAMES[arm]}"
        shown = _same_cell(table, outcome, arm, variant)
        shown = set(shown.loc[shown["calibration_plot"].astype(bool), "model"])
        bins = {
            m: _calibration_bins(g[g["model_key"] == m], blank_policy) for m in MODELS if m in shown
        }
        if bins:
            plots.calibration_figure(
                bins, f"Calibration · {title} (self-reported)", folder / f"calibration_{tag}.png"
            )
        models = [m for m in MODELS if m in set(g["model_key"])]
        tests = _same_cell(pairs, outcome, arm, variant)
        if len(models) > 1 and not tests.empty:
            plots.pvalue_heatmap(tests, models, f"McNemar · {title}", folder / f"mcnemar_{tag}.png")
    original = table[table["variant"] == "original"]
    if not original.empty:
        for metric, name, title in BARS:
            plots.metric_bars(original, metric, folder / name, title)


def _same_cell(df: pd.DataFrame, outcome: str, arm: str, variant: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["outcome"] == outcome) & (df["arm"] == arm) & (df["variant"] == variant)]


def _calibration_bins(answers: pd.DataFrame, blank_policy: str) -> list[dict]:
    y, _, prob, _, _ = metrics.answer_arrays(answers)
    if blank_policy != "exclude":
        prob = metrics.fill_missing(y, prob)
    return metrics.calibration(y, prob)["bins"]
