"""The metric tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import metrics
from ..config import EVEN_SPLITS, MODELS, OUTCOMES


def common_items(answers: pd.DataFrame, partial: bool = False) -> tuple[pd.DataFrame, bool]:
    """Keep only the notes that every model answered.

    For complete runs this changes nothing. For a partial merge, one set of notes is used for every
    model, outcome, arm, and note version, so that every score is on the same notes. Returns
    (answers, whether any were dropped).
    """
    if answers.empty:
        return answers, False
    if partial:
        combo = (
            answers["model_key"]
            + "|"
            + answers["outcome"]
            + "|"
            + answers["arm"]
            + "|"
            + answers["variant"]
        )
        keep = combo.groupby(answers["item_id"]).transform("nunique") == combo.nunique()
    else:
        keys = ["outcome", "arm", "variant"]
        combo = answers["model_key"] + "|" + answers["outcome"] + "|" + answers["arm"]
        n_combos = combo.groupby([answers[k] for k in keys]).transform("nunique")
        per_item = combo.groupby([answers[k] for k in keys] + [answers["item_id"]]).transform(
            "nunique"
        )
        keep = per_item == n_combos
    return answers[keep].copy(), bool((~keep).any())


def metrics_table(
    rows: pd.DataFrame, blank_policy: str, n_boot: int, seed: int, gate: float
) -> pd.DataFrame:
    """One row of metrics per model, outcome, arm, and note version."""
    out = []
    for (model, outcome, arm, variant), g in rows.groupby(
        ["model_key", "outcome", "arm", "variant"], sort=False
    ):
        m = metrics.cell_metrics(g, blank_policy=blank_policy, n_boot=n_boot, seed=seed, gate=gate)
        out.append({"model": model, "outcome": outcome, "arm": arm, "variant": variant, **m})
    return sort_panel(pd.DataFrame(out))


def sort_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by outcome, arm, and version, with models in panel order."""
    if df.empty:
        return df
    mo = {k: i for i, k in enumerate(MODELS)}
    oo = {k: i for i, k in enumerate(OUTCOMES)}
    key = df.assign(
        _m=df["model"].map(mo).fillna(99) if "model" in df else 0,
        _o=df["outcome"].map(oo).fillna(99),
    )
    cols = [c for c in ("_o", "arm", "variant", "_m", "stratum") if c in key.columns]
    return key.sort_values(cols).drop(columns=["_m", "_o"]).reset_index(drop=True)


def add_prevalence_metrics(table: pd.DataFrame, prevalence: dict) -> pd.DataFrame:
    """Add PPV and NPV at each outcome's rate in the whole cohort.

    Not for an outcome in config.EVEN_SPLITS: its test notes do not have the cohort's mix of
    stays, so its recall and specificity do not carry over.
    """
    m = table.copy()
    ppv, npv = [], []
    for r in m.itertuples():
        prev = None if r.outcome in EVEN_SPLITS else prevalence.get(r.outcome)
        if prev is None:
            ppv.append(np.nan)
            npv.append(np.nan)
            continue
        a, b = metrics.at_prevalence(r.recall, r.specificity, float(prev))
        ppv.append(a)
        npv.append(b)
    m["ppv_at_prevalence"], m["npv_at_prevalence"] = ppv, npv
    return m


def death_by_sepsis(
    rows: pd.DataFrame, attrs: pd.DataFrame | None, blank_policy, n_boot, seed, gate
) -> pd.DataFrame:
    """The death metrics for stays with and without a sepsis code."""
    if attrs is None or "label_sepsis" not in attrs.columns:
        return pd.DataFrame()
    a = attrs[["item_id", "label_sepsis"]].astype({"item_id": str})
    if not a["item_id"].is_unique:
        raise ValueError(
            "item attributes have repeated item_id; the death strata would "
            "count those notes more than once"
        )
    d = rows[rows["outcome"] == "death"].merge(a, on="item_id", how="left")
    if d["label_sepsis"].isna().any():
        raise ValueError(
            "some death notes have no label_sepsis in the item attributes; "
            "fix the cohort table (e.g. COALESCE the sepsis label) and merge "
            "again"
        )
    out = []
    for (model, arm, variant, sep), g in d.groupby(["model_key", "arm", "variant", "label_sepsis"]):
        m = metrics.cell_metrics(g, blank_policy=blank_policy, n_boot=n_boot, seed=seed, gate=gate)
        out.append(
            {
                "model": model,
                "outcome": "death",
                "arm": arm,
                "variant": variant,
                "stratum": "with sepsis" if int(sep) == 1 else "without sepsis",
                **m,
            }
        )
    return sort_panel(pd.DataFrame(out))
