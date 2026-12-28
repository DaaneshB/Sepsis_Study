"""Column layout of the two tables a run writes: answers and run records."""

from __future__ import annotations

from ..config import SUMMARY_OUTCOME  # noqa: F401

ROW_SCHEMA: list[tuple[str, str]] = [
    ("run_id", "STRING"),
    ("session_id", "STRING"),
    ("model_key", "STRING"),
    ("cache_key", "STRING"),
    ("item_id", "STRING"),
    ("outcome", "STRING"),
    ("arm", "STRING"),
    ("variant", "STRING"),
    ("split", "STRING"),
    ("label_true", "INTEGER"),
    ("pred_label", "INTEGER"),
    ("prob_self", "FLOAT"),
    ("prob_token", "FLOAT"),
    ("parse_tier", "STRING"),
    ("prob_scale", "STRING"),
    ("inconsistent", "BOOLEAN"),
    ("status", "STRING"),
    ("error", "STRING"),
    ("raw_output", "STRING"),
    ("evidence", "STRING"),
    ("n_input_tokens", "INTEGER"),
    ("n_output_tokens", "INTEGER"),
    ("note_truncated", "BOOLEAN"),
    ("seconds", "FLOAT"),
    ("created_at", "TIMESTAMP"),
    # New columns go last. BigQueryStore adds a missing one to an existing table.
    ("evidence_found", "BOOLEAN"),
]
ROW_COLUMNS = [c for c, _ in ROW_SCHEMA]
# Columns that hold text from a note. They never reach a results folder.
TEXT_COLUMNS = ("raw_output", "evidence")
RUN_SCHEMA: list[tuple[str, str]] = [
    ("run_id", "STRING"),
    ("session_id", "STRING"),
    ("written_at", "TIMESTAMP"),
    ("record_json", "STRING"),
]
