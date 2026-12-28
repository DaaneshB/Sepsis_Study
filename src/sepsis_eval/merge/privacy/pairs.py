"""Hide small counts in the McNemar tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...config import MIN_CELL
from ...small_cells import is_small
from .cells import CELL_KEYS, WITHHELD, reportable

SIGNIFICANT = "significant_adj_0.05"


def shareable_pairs(
    df: pd.DataFrame, metrics: pd.DataFrame, policy: str = "withhold_cell"
) -> pd.DataFrame:
    """The McNemar table with small counts hidden. Accuracies are left out.

    A row is withheld, with its p-value, when any of its four counts is 1 to 10 or either
    side's cell is withheld. Even a rough p would pin the counts, because the difference in
    accuracy is public.

    Holm p-values depend on every row of their family. When one row is withheld, the others
    use Bonferroni instead, shown as a band. That is never less strict than Holm.
    """
    if df.empty:
        return df
    hidden = _hidden_rows(df, metrics, policy)
    out = df.drop(
        columns=[
            c
            for c in df.columns
            if c.startswith("accuracy") or c in ("n_both_right", "n_both_wrong", "_fam")
        ]
    ).copy()
    hideable = [
        c
        for c in ("a_right_b_wrong", "a_wrong_b_right", "p_raw", "p_holm", SIGNIFICANT)
        if c in out
    ]
    for c in hideable:
        out[c] = out[c].astype(object)
    out.loc[hidden, hideable] = WITHHELD
    bonferroni = df["_fam"].isin(set(df.loc[hidden, "_fam"])) & ~hidden
    p = (df["p_raw"].astype(float) * df["family_size"].astype(float)).clip(upper=1.0)
    out.loc[bonferroni, "p_holm"] = p[bonferroni].apply(_band)
    if SIGNIFICANT in out:
        out.loc[bonferroni, SIGNIFICANT] = (p[bonferroni] < 0.05).to_numpy()
    out["p_adjust"] = np.where(hidden, WITHHELD, np.where(bonferroni, "bonferroni", "holm"))
    for c in ("p_raw", "p_holm"):
        out[c] = out[c].apply(lambda v: round(v, 4) if isinstance(v, float) else v)
    if "n_pairs" in out:
        out["n_pairs"] = out["n_pairs"].astype(object)
        out.loc[df["n_pairs"].apply(is_small), "n_pairs"] = f"<{MIN_CELL}"
    out["reported"] = (~hidden).to_numpy()
    return out


def _hidden_rows(df: pd.DataFrame, metrics: pd.DataFrame, policy: str) -> pd.Series:
    cell_ok = {}
    if not metrics.empty:
        cells = metrics[list(CELL_KEYS)].itertuples(index=False)
        cell_ok = {tuple(c): bool(ok) for c, ok in zip(cells, reportable(metrics, policy=policy))}
    hidden = []
    for r in df.to_dict("records"):
        if "model_a" in r:
            sides = [(r[m], r["outcome"], r["arm"], r["variant"]) for m in ("model_a", "model_b")]
        else:
            sides = [(r["model"], r["outcome"], arm, r["variant"]) for arm in ("A", "B")]
        small = any(
            is_small(r.get(c))
            for c in ("a_right_b_wrong", "a_wrong_b_right", "n_both_right", "n_both_wrong")
        )
        hidden.append(small or not all(cell_ok.get(s, True) for s in sides))
    return pd.Series(hidden, index=df.index)


def _band(p) -> str:
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return "<0.01"
    if p < 0.05:
        return "<0.05"
    return ">=0.05"
