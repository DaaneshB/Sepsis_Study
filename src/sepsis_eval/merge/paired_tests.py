"""McNemar tests on the same notes: model against model, and Arm A against Arm B.

Holm correction runs within each family. A family is all model pairs for one outcome, arm, and
note version, or all models for one Arm A against Arm B comparison.
"""

from __future__ import annotations

import itertools
import uuid

import numpy as np
import pandas as pd

from .. import metrics
from ..config import MODELS
from .tables import sort_panel


def mcnemar_models(rows: pd.DataFrame) -> pd.DataFrame:
    """Every pair of models, per outcome, arm, and note version."""
    out = []
    for (outcome, arm, variant), g in rows.groupby(["outcome", "arm", "variant"], sort=False):
        right = {m: metrics.correct_vector(gm) for m, gm in g.groupby("model_key")}
        models = [m for m in MODELS if m in right] + sorted(set(right) - set(MODELS))
        out += add_holm(
            [
                {
                    "outcome": outcome,
                    "arm": arm,
                    "variant": variant,
                    "model_a": a,
                    "model_b": b,
                    **_compare(right[a], right[b], "accuracy_a", "accuracy_b"),
                }
                for a, b in itertools.combinations(models, 2)
            ]
        )
    return _with_difference(out, "accuracy_a", "accuracy_b")


def mcnemar_arms(rows: pd.DataFrame) -> pd.DataFrame:
    """Arm A against Arm B within each model, per outcome and note version."""
    if set(rows["arm"]) < {"A", "B"}:
        return pd.DataFrame()
    out = []
    for (outcome, variant), g in rows.groupby(["outcome", "variant"], sort=False):
        out += add_holm(
            [
                {
                    "outcome": outcome,
                    "variant": variant,
                    "model": model,
                    **_compare(
                        metrics.correct_vector(gm[gm["arm"] == "A"]),
                        metrics.correct_vector(gm[gm["arm"] == "B"]),
                        "accuracy_arm_a",
                        "accuracy_arm_b",
                    ),
                }
                for model, gm in g.groupby("model_key")
            ]
        )
    return _with_difference(out, "accuracy_arm_a", "accuracy_arm_b")


def _compare(a: pd.Series, b: pd.Series, name_a: str, name_b: str) -> dict:
    common = a.index.intersection(b.index)
    ca, cb = a.loc[common].to_numpy(), b.loc[common].to_numpy()
    n01, n10 = metrics.mcnemar_counts(ca, cb)
    return {
        "n_pairs": len(common),
        name_a: float(ca.mean()) if len(common) else np.nan,
        name_b: float(cb.mean()) if len(common) else np.nan,
        "a_right_b_wrong": n01,
        "a_wrong_b_right": n10,
        **concordant_counts(ca, cb),
        "p_raw": metrics.mcnemar(ca, cb),
    }


def concordant_counts(ca, cb) -> dict:
    """Notes that both sides got right, and notes that both got wrong.

    Used only to decide what to hide: accuracy and the discordant counts together give these back.
    """
    ca, cb = np.asarray(ca, bool), np.asarray(cb, bool)
    return {"n_both_right": int((ca & cb).sum()), "n_both_wrong": int((~ca & ~cb).sum())}


def _with_difference(rows: list[dict], a: str, b: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if not df.empty:
        df["accuracy_diff"] = df[a] - df[b]
    return sort_panel(df)


def add_holm(fam: list[dict]) -> list[dict]:
    """Add Holm-adjusted p-values to one family of tests, and return it.

    `_fam` names the family. The privacy step uses it to find rows whose adjusted p depends on a
    hidden one.
    """
    if not fam:
        return fam
    adj = metrics.holm_adjusted({str(i): r["p_raw"] for i, r in enumerate(fam)})
    rej = metrics.holm_bonferroni({str(i): r["p_raw"] for i, r in enumerate(fam)})
    fam_id = uuid.uuid4().hex[:8]
    for i, r in enumerate(fam):
        r["p_holm"] = adj[str(i)]
        r["significant_adj_0.05"] = rej[str(i)]
        r["family_size"] = len(fam)
        r["_fam"] = fam_id
    return fam
