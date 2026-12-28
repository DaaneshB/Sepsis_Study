"""Hide every count of 1 to 10, and everything that would let one be worked out.

cells     the metric tables
pairs     the McNemar tables
records   the run records that go into the results folder
"""

import pandas as pd

from ...metrics import PARSE_GATE
from .cells import (
    DROP_FROM_EXPORT,
    EXPORT_COUNTS,
    SMALL_CELL_POLICIES,
    WITHHELD,
    reportable,
    shareable_metrics,
)
from .pairs import shareable_pairs
from .records import assert_no_row_data, shareable_manifest

__all__ = [
    "DROP_FROM_EXPORT",
    "EXPORT_COUNTS",
    "SMALL_CELL_POLICIES",
    "WITHHELD",
    "assert_no_row_data",
    "reportable",
    "shareable",
    "shareable_manifest",
    "shareable_metrics",
    "shareable_pairs",
]


def shareable(
    df: pd.DataFrame,
    kind: str,
    metrics: pd.DataFrame | None = None,
    policy: str = "withhold_cell",
    gate: float = PARSE_GATE,
) -> pd.DataFrame:
    """The version of a table that may leave Colab.

    kind: "metrics" (one row per cell), "strata" (a cell split into groups), or "pairs" (McNemar).
    metrics: the full metrics table, which "pairs" needs to see which cells are withheld.
    """
    if policy not in SMALL_CELL_POLICIES:
        raise ValueError(f"small-cell policy must be one of {SMALL_CELL_POLICIES}")
    if kind == "metrics":
        return shareable_metrics(df, policy=policy, gate=gate)
    if kind == "strata":
        return shareable_metrics(df, strata_col="stratum", policy=policy, gate=gate)
    return shareable_pairs(df, metrics if metrics is not None else pd.DataFrame(), policy)
