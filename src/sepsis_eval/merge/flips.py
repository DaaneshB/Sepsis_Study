"""Demographic swap test: how many answers changed when the note was swapped."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SWAP_VARIANTS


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
