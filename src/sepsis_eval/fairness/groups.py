"""Patient groups: map MIMIC's values to the study's groups, and merge groups that are too small."""

from __future__ import annotations

import re

import pandas as pd

from ..config import AGE_BANDS, HISPANIC_VALUES, INSURANCE_GROUPS, RACE_GROUPS

MERGED_GROUP = "merged small groups"
OTHER_RACE = "Other or unknown"
HISPANIC = "Hispanic or Latino"
NOT_HISPANIC = "Not recorded as Hispanic or Latino"
OTHER_INSURANCE = "Private or other"


def coarsen_groups(attrs: pd.DataFrame | None) -> pd.DataFrame | None:
    """Map race, age, and insurance to the groups in config.study. Sex stays as recorded.

    Ethnicity comes from the race value, because MIMIC has no separate field for it. An `age`
    column wins over a ready-made `age_group`.
    """
    if attrs is None:
        return None
    a = attrs.copy()
    if "race" in a:
        a["ethnicity"] = a["race"].map(
            lambda v: _match_group(v, ((HISPANIC, HISPANIC_VALUES),), NOT_HISPANIC)
        )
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


def merge_plan(cells: list[pd.Series], min_group_size: int) -> set:
    """Which groups to merge, decided once for every cell of a merge.

    A group is too small when it has fewer than `min_group_size` notes in any cell. It is then
    merged in every cell, so that all cells compare the same groups. If the merged group is still
    too small, the next smallest group joins it.

    cells: the group of each note, one series per cell.
    """
    sizes = [values.value_counts() for values in cells]
    members = {g for size in sizes for g in size.index[size < min_group_size]}
    if not members:
        return members
    total = pd.concat(cells).value_counts()
    rest = [g for g in total.sort_values(kind="mergesort").index if g not in members]
    while rest and any(0 < size[size.index.isin(members)].sum() < min_group_size for size in sizes):
        members.add(rest.pop(0))
    return members


def merge_small_groups(values: pd.Series, min_group_size: int) -> pd.Series:
    """Merge the small groups of a single cell."""
    return values.where(~values.isin(merge_plan([values], min_group_size)), MERGED_GROUP)
