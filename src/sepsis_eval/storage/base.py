"""The methods every store has, and helpers for the rows it returns."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pandas as pd

from ..config import SUMMARY_OUTCOME
from ..llm.parsing import final_channel_text
from .schema import ROW_COLUMNS


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def new_session_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


def table_rows(rows: list[dict]) -> list[dict]:
    """Rows with exactly the table's columns."""
    return [{c: r.get(c) for c in ROW_COLUMNS} for r in rows]


def clean_summary(v) -> str:
    """The final answer only, without reasoning."""
    return (final_channel_text(v or "") or "").strip()


def latest_rows(rows: pd.DataFrame, by=("run_id", "cache_key")) -> pd.DataFrame:
    """One row per key: the newest answer, or the newest error if there is no answer.

    An error written after an answer, for example by a second tab, never hides the answer.
    """
    if rows.empty:
        return rows
    r = rows.assign(
        _ok=(rows["status"] != "error").astype(int),
        _t=pd.to_datetime(rows["created_at"], utc=True, format="ISO8601"),
    )
    r = r.sort_values(["_ok", "_t"], kind="mergesort")
    return r.drop_duplicates(list(by), keep="last").drop(columns=["_ok", "_t"])


def combine_records(run_id: str, records: list[dict]) -> dict | None:
    """Fold a run's session records into one: the settings, plus the latest record per session."""
    if not records:
        return None
    by_session: dict[str, dict] = {}
    for rec in sorted(records, key=lambda r: r.get("written_at", "")):
        by_session[rec["session_id"]] = rec
    sessions = sorted(by_session.values(), key=lambda r: r.get("started_at", ""))
    first = sessions[0]
    return {
        "run_id": run_id,
        "config": first.get("config", {}),
        "expected_keys": first.get("expected_keys"),
        "sessions": [{k: v for k, v in s.items() if k not in ("config",)} for s in sessions],
    }


class RunStore:
    """Keeps answers and run records, both keyed by run id.

    An answer with status "error" is not done, so a resumed run asks it again. An answer that could
    not be parsed is done (status "unparsed") and is scored as wrong.
    """

    approved_for_mimic = False

    def write_session(self, run_id: str, record: dict) -> None: ...
    def read_manifest(self, run_id: str) -> dict | None: ...
    def list_runs(self) -> list[str]: ...
    def append_rows(self, run_id: str, rows: list[dict]) -> None: ...
    def done_keys(self, run_id: str) -> set[str]: ...
    def read_rows(self, run_ids: list[str], include_text: bool = False) -> pd.DataFrame: ...

    def summaries(self, run_id: str) -> dict[str, str]:
        """Arm B summaries already written in this run: {cache_key: text}."""
        df = self.read_rows([run_id], include_text=True)
        df = df[(df["outcome"] == SUMMARY_OUTCOME) & (df["status"] == "ok")]
        return {k: clean_summary(v) for k, v in zip(df["cache_key"], df["raw_output"])}

    def manifests(self, run_ids: list[str] | None = None) -> dict[str, dict]:
        """Run records by run id, for these runs or for all of them."""
        ids = run_ids if run_ids is not None else self.list_runs()
        out = {}
        for rid in ids:
            m = self.read_manifest(rid)
            if m:
                out[rid] = m
        return out
