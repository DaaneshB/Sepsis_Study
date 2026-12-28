"""Remove counts, ids, and clock times from what goes into the results folder."""

from __future__ import annotations

import json

import pandas as pd

from ...storage import TEXT_COLUMNS


def shareable_manifest(m: dict) -> dict:
    """A copy of a run record without counts, answer keys, or clock times.

    A session's length divided by its time per answer gives roughly how many notes it asked. After
    a change to the swap rules, that can be 1 to 10. So times are cut to the date, and session ids,
    which hold a start time, become s1, s2, and so on.
    """
    out = json.loads(json.dumps(m, default=str))
    out.pop("expected_keys", None)
    out.pop("written_at", None)
    for i, s in enumerate(out.get("sessions", []), 1):
        for k in ("counts", "expected_key_list", "expected_keys", "written_at"):
            s.pop(k, None)
        if "session_id" in s:
            s["session_id"] = f"s{i}"
        for k in ("started_at", "ended_at"):
            if s.get(k):
                s[k] = str(s[k])[:10]
    return _drop_timings(out)


def _drop_timings(obj):
    if isinstance(obj, dict):
        return {
            k: _drop_timings(v)
            for k, v in obj.items()
            if not (k.endswith("_seconds") or k.endswith("_time") or k == "written_at")
        }
    if isinstance(obj, list):
        return [_drop_timings(v) for v in obj]
    return obj


def assert_no_row_data(df: pd.DataFrame, name: str) -> None:
    """Stop if a table for the results folder has a column that belongs to single notes."""
    bad = [c for c in df.columns if c in TEXT_COLUMNS or c in ("item_id", "cache_key", "note_text")]
    if bad:
        raise AssertionError(f"{name} would write row-level columns {bad}; refusing")
