"""Patient groups: map MIMIC's values to the study's groups, and merge groups that are too small."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..config import AGE_BANDS, INSURANCE_GROUPS, MIN_CELL, RACE_GROUPS

MERGED_GROUP = "merged small groups"
OTHER_RACE = "Other or unknown"
OTHER_INSURANCE = "Private or other"


def coarsen_groups(attrs: pd.DataFrame | None) -> pd.DataFrame | None:
    """Map race, age, and insurance to the groups in config.study. Sex stays as recorded.

    An `age` column wins over a ready-made `age_group`.
    """
    if attrs is None:
        return None
    a = attrs.copy()
    if "race" in a:
        a["race"] = a["race"].map(lambda v: _match_group(v, RACE_GROUPS, OTHER_RACE))
    if "age" in a:
        a["age_group"] = a["age"].map(age_band)
        a = a.drop(columns="age")
    elif "age_group" in a:
        a["age_group"] = a["age_group"].map(_band_from_group)
    if "insurance" in a:
        a["insurance"] = a["insurance"].map(
            lambda v: _match_group(v, INSURANCE_GROUPS, OTHER_INSURANCE)
        )
    return a


def _match_group(value, groups, other: str) -> str:
    if pd.isna(value):
        return other
    v = str(value).upper().strip()
    for name, prefixes in groups:
        if any(v.startswith(p) for p in prefixes):
            return name
    return other


def age_band(v) -> str:
    """The study's age band for an age in years. Under 18 or not a number is "unknown"."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unknown"
    if v != v:
        return "unknown"
    for i, (lo, _hi, name) in enumerate(AGE_BANDS):
        nxt = AGE_BANDS[i + 1][0] if i + 1 < len(AGE_BANDS) else float("inf")
        if lo <= v < nxt:
            return name
    return "unknown"


def _band_from_group(v) -> str:
    """The study's band for a ready-made group such as "18-29". "unknown" if it spans two."""
    names = {name for _lo, _hi, name in AGE_BANDS}
    if pd.isna(v):
        return "unknown"
    s = str(v).strip()
    if s in names:
        return s
    m = re.match(r"^(\d+)\s*(?:-\s*(\d+)|\+)?$", s)
    if not m:
        return "unknown"
    lo_band = age_band(m.group(1))
    hi_band = age_band(m.group(2)) if m.group(2) else lo_band
    return lo_band if lo_band == hi_band or not m.group(2) else "unknown"


def merge_plan(cells: list[tuple[pd.Series, object]], min_group_size: int) -> set:
    """Which groups to merge, decided once for every cell of a merge.

    A group is too small when it has fewer than `min_group_size` notes in any cell, or 1 to 10
    positives or negatives there. It is then merged in every cell. If cells merged different
    groups, subtracting one table from another would give a small group's size back. If the
    merged group is still too small, the next smallest group joins it.

    cells: one (group of each note, label of each note) pair per cell.
    """
    members: set = set()
    for values, labels in cells:
        members |= _too_small(values, labels, min_group_size)
    if not members:
        return members
    total = pd.concat([v for v, _ in cells]).value_counts()
    rest = [g for g in total.sort_values(kind="mergesort").index if g not in members]
    while rest and not all(_merged_ok(v, lab, members, min_group_size) for v, lab in cells):
        members.add(rest.pop(0))
    return members


def merge_small_groups(
    values: pd.Series, min_group_size: int, labels: pd.Series | None = None
) -> pd.Series:
    """Merge the small groups of a single cell."""
    values = values.reset_index(drop=True)
    lab = None if labels is None else pd.Series(np.asarray(labels, int))
    members = merge_plan([(values, lab)], min_group_size)
    return values.where(~values.isin(members), MERGED_GROUP)


def _too_small(values: pd.Series, labels, min_group_size: int) -> set:
    """Groups with too few notes, or with 1 to 10 positives or negatives."""
    size = values.value_counts()
    out = set(size[size < min_group_size].index)
    if labels is not None:
        lab = pd.Series(np.asarray(labels, int), index=values.index)
        pos = lab.groupby(values).sum().reindex(size.index, fill_value=0)
        neg = size - pos
        out |= {g for g in size.index if 1 <= pos[g] < MIN_CELL or 1 <= neg[g] < MIN_CELL}
    return out


def _merged_ok(values: pd.Series, labels, members: set, min_group_size: int) -> bool:
    """Is the merged group big enough in this cell?"""
    inside = values.isin(members).to_numpy()
    if not inside.any():
        return True
    if inside.sum() < min_group_size:
        return False
    if labels is None:
        return True
    lab = np.asarray(labels, int)[inside]
    pos, neg = int(lab.sum()), int(len(lab) - lab.sum())
    return not (1 <= pos < MIN_CELL or 1 <= neg < MIN_CELL)
