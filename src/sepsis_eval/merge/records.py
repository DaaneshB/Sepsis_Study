"""Keep single notes out of the results folder."""

from __future__ import annotations

import json

import pandas as pd

from ..storage import TEXT_COLUMNS


def shareable_manifest(manifest: dict) -> dict:
    """A copy of a run record without its answer keys, which stand for single notes."""
    out = json.loads(json.dumps(manifest, default=str))
    out.pop("expected_keys", None)
    for session in out.get("sessions", []):
        session.pop("expected_key_list", None)
    return out


def assert_no_row_data(df: pd.DataFrame, name: str) -> None:
    """Stop if a table for the results folder has a column that belongs to single notes."""
    bad = [c for c in df.columns if c in TEXT_COLUMNS or c in ("item_id", "cache_key", "note_text")]
    if bad:
        raise AssertionError(f"{name} would write row-level columns {bad}; refusing")
