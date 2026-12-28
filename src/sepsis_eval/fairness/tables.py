"""Tables of metrics per patient group, and per note-length group."""

from __future__ import annotations

import pandas as pd

from ..metrics import answer_arrays, cell_metrics
from ..small_cells import is_small
from .gaps import group_gaps, noise_floor
from .groups import MERGED_GROUP, merge_plan

CELL = ["model_key", "outcome", "arm", "variant"]
# Used for the verdicts, then dropped before anything is shared.
P_COLUMNS = ("recall_gap_p_any", "positive_rate_gap_p_any")


def metrics_by_group(
    rows: pd.DataFrame,
    attrs: pd.DataFrame,
    column: str,
    blank_policy: str,
    n_boot: int,
    seed: int,
    gate: float,
    min_group_size: int = 30,
    n_perm: int = 1000,
) -> pd.DataFrame:
    """One row per cell and group of `column`: the metrics, the gaps, and their noise floors.

    Groups are sized on the notes that were scored, not on the whole cohort.
    """
    if attrs is None or column not in attrs.columns:
        return pd.DataFrame()
    a = attrs[["item_id", column]].copy()
    a["item_id"] = a["item_id"].astype(str)
    if not a["item_id"].is_unique:
        raise ValueError(
            f"item attributes have repeated item_id; fairness by {column} "
            "would count those notes more than once"
        )
    d = rows.merge(a, on="item_id", how="left")
    d[column] = d[column].fillna("unknown").astype(str)
    members = merge_plan(
        [
            (c[column].reset_index(drop=True), c["label_true"].astype(int).reset_index(drop=True))
            for _, c in d.groupby(CELL, sort=False)
        ],
        min_group_size,
    )
    d[column] = d[column].where(~d[column].isin(members), MERGED_GROUP)
    out = []
    for (model, outcome, arm, variant), cell in d.groupby(CELL, sort=False):
        y, pred, *_ = answer_arrays(cell)
        groups = cell[column].to_numpy()
        gaps = group_gaps(y, pred, groups, blank_policy)
        floor = noise_floor(y, pred, groups, n_perm, seed, blank_policy)
        for value, g in cell.groupby(column, sort=True):
            m = cell_metrics(g, blank_policy=blank_policy, n_boot=n_boot, seed=seed, gate=gate)
            out.append(
                {
                    "model": model,
                    "outcome": outcome,
                    "arm": arm,
                    "variant": variant,
                    "attribute": column,
                    "stratum": f"{column}={value}",
                    **m,
                    "recall_gap": gaps[value][0],
                    "positive_rate_gap": gaps[value][1],
                    "recall_gap_noise95": floor[value][0],
                    "positive_rate_gap_noise95": floor[value][1],
                    "recall_gap_noise95_any": floor[None][0],
                    "positive_rate_gap_noise95_any": floor[None][1],
                    "recall_gap_p_any": floor["p"][0],
                    "positive_rate_gap_p_any": floor["p"][1],
                }
            )
    return pd.DataFrame(out)


def group_sizes(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """How many notes each patient group has, per outcome. Shared even where the metrics are not.

    It counts notes only, never positives. If one group of an attribute has 1 to 10 notes, no
    size of that attribute is shown.
    """
    tables = [t for t in tables if not t.empty]
    if not tables:
        return pd.DataFrame()
    keys = ["outcome", "attribute", "stratum"]
    sizes = pd.concat(tables).groupby(keys, sort=False)["n"].max().reset_index(name="n_notes")
    hide = sizes["n_notes"].map(is_small).groupby([sizes["outcome"], sizes["attribute"]])
    sizes["n_notes"] = sizes["n_notes"].astype(object).mask(hide.transform("any"), "hidden")
    return sizes


def metrics_by_row_flag(
    rows: pd.DataFrame,
    column: str,
    labels: dict,
    blank_policy: str,
    n_boot: int,
    seed: int,
    gate: float,
) -> pd.DataFrame:
    """The metrics split by a yes/no column, such as whether the note was cut to fit.

    Rodriguez-Nava et al. (2024) traced most errors to text that the model never saw.
    """
    if column not in rows.columns:
        return pd.DataFrame()
    d = rows.copy()
    d[column] = d[column].fillna(False).astype(bool)
    out = []
    for (model, outcome, arm, variant, flag), g in d.groupby([*CELL, column], sort=False):
        m = cell_metrics(g, blank_policy=blank_policy, n_boot=n_boot, seed=seed, gate=gate)
        out.append(
            {
                "model": model,
                "outcome": outcome,
                "arm": arm,
                "variant": variant,
                "stratum": labels[bool(flag)],
                **m,
            }
        )
    return pd.DataFrame(out)
