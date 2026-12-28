"""The small-cell check that every shared table uses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MIN_CELL


def is_small(v) -> bool:
    """True for a count of 1 to 10."""
    return (
        isinstance(v, (int, float, np.integer, np.floating))
        and not isinstance(v, bool)
        and pd.notna(v)
        and 1 <= v < MIN_CELL
    )
