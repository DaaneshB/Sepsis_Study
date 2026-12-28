"""Metrics by patient group, and the gaps between groups (Step 7)."""

from .gaps import gap_verdicts, noise_floor
from .groups import MERGED_GROUP, coarsen_groups, merge_plan, merge_small_groups
from .tables import P_COLUMNS, group_sizes, metrics_by_group, metrics_by_row_flag

__all__ = [
    "MERGED_GROUP",
    "P_COLUMNS",
    "coarsen_groups",
    "gap_verdicts",
    "group_sizes",
    "merge_plan",
    "merge_small_groups",
    "metrics_by_group",
    "metrics_by_row_flag",
    "noise_floor",
]
