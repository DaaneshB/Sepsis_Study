"""A run store on local disk, for invented data only."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path

import pandas as pd

from .base import RunStore, combine_records, new_session_id, now_iso, table_rows
from .schema import ROW_COLUMNS, TEXT_COLUMNS


def _atomic_write(path: Path, text: str) -> None:
    """Write to a temporary file, then rename it, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class LocalStore(RunStore):
    """One folder per run: sessions/<session_id>.json and parts/part-*.jsonl.

    Each checkpoint is a new part file. A run on MIMIC data refuses this store.
    """

    approved_for_mimic = False

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def write_session(self, run_id: str, record: dict) -> None:
        rec = dict(record, run_id=run_id, written_at=now_iso())
        _atomic_write(
            self._run_dir(run_id) / "sessions" / f"{rec['session_id']}.json",
            json.dumps(rec, indent=2, default=str),
        )

    def read_manifest(self, run_id: str) -> dict | None:
        d = self._run_dir(run_id) / "sessions"
        if not d.exists():
            return None
        recs = []
        for p in sorted(d.glob("*.json")):
            try:
                recs.append(json.loads(p.read_text(encoding="utf-8")))
            except json.JSONDecodeError as e:
                raise ValueError(f"corrupt session record {p}: {e}") from None
        return combine_records(run_id, recs)

    def list_runs(self) -> list[str]:
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and (p / "sessions").exists()
        )

    def append_rows(self, run_id: str, rows: list[dict]) -> None:
        if not rows:
            return
        name = f"part-{new_session_id()}-{uuid.uuid4().hex}.jsonl"
        text = "".join(json.dumps(r, default=str) + "\n" for r in table_rows(rows))
        _atomic_write(self._run_dir(run_id) / "parts" / name, text)

    def _iter_rows(self, run_id: str):
        d = self._run_dir(run_id) / "parts"
        if not d.exists():
            return
        for p in sorted(d.glob("part-*.jsonl")):
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"corrupt checkpoint file {p} line {n}: {e}") from None

    def done_keys(self, run_id: str) -> set[str]:
        return {r["cache_key"] for r in self._iter_rows(run_id) if r.get("status") != "error"}

    def read_rows(self, run_ids: list[str], include_text: bool = False) -> pd.DataFrame:
        rows = [r for rid in run_ids for r in self._iter_rows(rid)]
        df = pd.DataFrame(rows, columns=ROW_COLUMNS)
        return df if include_text else df.drop(columns=list(TEXT_COLUMNS))
