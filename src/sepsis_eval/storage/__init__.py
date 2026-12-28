"""Where runs keep their answers and run records.

BigQueryStore is the only store that accepts MIMIC data. LocalStore is a folder on disk for
invented data. Both have the same methods, so the rest of the code does not care which one
it is given.
"""

from .base import RunStore, combine_records, latest_rows, new_session_id, now_iso
from .bigquery import BigQueryStore
from .local import LocalStore
from .schema import ROW_COLUMNS, ROW_SCHEMA, RUN_SCHEMA, TEXT_COLUMNS

__all__ = [
    "BigQueryStore",
    "LocalStore",
    "ROW_COLUMNS",
    "ROW_SCHEMA",
    "RUN_SCHEMA",
    "RunStore",
    "TEXT_COLUMNS",
    "combine_records",
    "latest_rows",
    "new_session_id",
    "now_iso",
]
