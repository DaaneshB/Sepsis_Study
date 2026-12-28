"""Demographic swap test: how many answers changed when the note was swapped."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MIN_CELL, SWAP_VARIANTS
from ..small_cells import is_small

NOT_TESTED_RULE = "not tested: a note count is under 11"


def swap_flips(
    answers: pd.DataFrame, swaps_run: dict | None = None, complete: set | None = None
) -> pd.DataFrame:
    """Changed answers per model, outcome, arm, and swap, against the original note.

    n: every note with an original answer. n_changed: notes that the swap changed; the others were
    not asked again and count as not flipped. A blank against a label counts as a change.
    swaps_run: {model: the swaps its run asked}. complete: models whose run is finished. An
    unfinished model is left out, because its missing notes would count as unchanged.
    """
    out = []
    if answers.empty:
        return pd.DataFrame()
    for (model, outcome, arm), g in answers.groupby(["model_key", "outcome", "arm"], sort=False):
        orig = g[g["variant"] == "original"].drop_duplicates("item_id", keep="last")
        if orig.empty:
            continue
        o = orig.set_index("item_id")
        for sw in SWAP_VARIANTS:
            v = g[g["variant"] == sw].drop_duplicates("item_id", keep="last")
            ran = (sw in swaps_run.get(model, ())) if swaps_run is not None else not v.empty
            if not ran or (complete is not None and model not in complete):
                continue
            v = v.set_index("item_id")
            changed = o.index.intersection(v.index)
            a = pd.to_numeric(o.loc[changed, "pred_label"], errors="coerce").where(
                o.loc[changed, "status"] == "ok"
            )
            b = pd.to_numeric(v.loc[changed, "pred_label"], errors="coerce").where(
                v.loc[changed, "status"] == "ok"
            )
            flipped = int((~((a == b) | (a.isna() & b.isna()))).sum())
            out.append(
                {
                    "model": model,
                    "outcome": outcome,
                    "arm": arm,
                    "swap": sw,
                    "n": len(o),
                    "n_changed": len(changed),
                    "n_flipped": flipped,
                    "flip_rate": flipped / len(o) if len(o) else np.nan,
                }
            )
    return pd.DataFrame(out)


def shareable_flips(df: pd.DataFrame) -> pd.DataFrame:
    """The swap table with small counts hidden.

    - "not tested": the changed or the unchanged notes number 1 to 10. Neither count is shown.
    - "hidden": the flips, or the changed notes that did not flip, number 1 to 10. No rate is shown.

    Each label covers several cases, so it does not say which count is small.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    for c in ("n", "n_changed", "n_flipped"):
        out[c] = out[c].astype(object)
    out["flip_rate"] = out["flip_rate"].astype(float).round(3)

    def small(s: pd.Series) -> pd.Series:
        return s.apply(is_small)

    not_tested = small(df["n"]) | small(df["n_changed"]) | small(df["n"] - df["n_changed"])
    hide_f = ~not_tested & (small(df["n_flipped"]) | small(df["n_changed"] - df["n_flipped"]))
    out["result"] = np.where(df["n_changed"] == 0, "no note changed", "tested")
    out.loc[not_tested, ["n_changed", "n_flipped", "flip_rate"]] = np.nan
    out.loc[not_tested, "result"] = NOT_TESTED_RULE
    out.loc[hide_f, "n_flipped"] = "hidden"
    out.loc[hide_f, "flip_rate"] = np.nan
    out.loc[small(df["n"]), "n"] = f"<{MIN_CELL}"
    return out
