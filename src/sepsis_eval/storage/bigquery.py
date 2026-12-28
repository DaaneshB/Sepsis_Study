"""The run store for MIMIC data: two tables in the project's `sepsis` dataset."""

from __future__ import annotations

import json

import pandas as pd

from ..config import SUMMARY_OUTCOME
from .base import RunStore, clean_summary, combine_records, now_iso, table_rows
from .schema import ROW_COLUMNS, ROW_SCHEMA, RUN_SCHEMA, TEXT_COLUMNS


class BigQueryStore(RunStore):
    """Answers in llm_outputs_v1 and run records in llm_runs_v1.

    `client` is a google.cloud.bigquery.Client. Tables are created on first use and only ever
    appended to. Every checkpoint is one load job.
    """

    approved_for_mimic = True

    def __init__(
        self,
        client,
        project: str,
        dataset: str = "sepsis",
        rows_table: str = "llm_outputs_v1",
        runs_table: str = "llm_runs_v1",
    ):
        self.client = client
        self.project = project
        self.dataset = dataset
        self.rows_table = f"{project}.{dataset}.{rows_table}"
        self.runs_table = f"{project}.{dataset}.{runs_table}"
        self._ensured = False

    def _bq(self):
        from google.cloud import bigquery  # the demo does not need this package

        return bigquery

    def _schema(self, spec):
        bq = self._bq()
        return [bq.SchemaField(name, typ, mode="NULLABLE") for name, typ in spec]

    def ensure_tables(self) -> None:
        """Create the tables, or add a column that an older table lacks."""
        if self._ensured:
            return
        bq = self._bq()
        for table_id, spec in ((self.rows_table, ROW_SCHEMA), (self.runs_table, RUN_SCHEMA)):
            wanted = bq.Table(table_id, schema=self._schema(spec))
            table = self.client.create_table(wanted, exists_ok=True) or wanted
            have = {f.name for f in (table.schema or [])}
            missing = [f for f in self._schema(spec) if f.name not in have]
            if missing and table.schema:
                table.schema = list(table.schema) + missing
                self.client.update_table(table, ["schema"])
        self._ensured = True

    def _load(self, table_id: str, spec, rows: list[dict]) -> None:
        bq = self._bq()
        cfg = bq.LoadJobConfig(
            schema=self._schema(spec),
            write_disposition=bq.WriteDisposition.WRITE_APPEND,
            schema_update_options=[bq.SchemaUpdateOption.ALLOW_FIELD_ADDITION],
            source_format=bq.SourceFormat.NEWLINE_DELIMITED_JSON,
        )
        self.client.load_table_from_json(rows, table_id, job_config=cfg).result()

    def _query(self, sql: str, params: dict) -> pd.DataFrame:
        bq = self._bq()
        qp = []
        for name, value in params.items():
            if isinstance(value, (list, tuple)):
                qp.append(bq.ArrayQueryParameter(name, "STRING", list(value)))
            else:
                qp.append(bq.ScalarQueryParameter(name, "STRING", value))
        job = self.client.query(sql, job_config=bq.QueryJobConfig(query_parameters=qp))
        return job.to_dataframe()

    def write_session(self, run_id: str, record: dict) -> None:
        self.ensure_tables()
        rec = dict(record, run_id=run_id, written_at=now_iso())
        self._load(
            self.runs_table,
            RUN_SCHEMA,
            [
                {
                    "run_id": run_id,
                    "session_id": rec["session_id"],
                    "written_at": rec["written_at"],
                    "record_json": json.dumps(rec, default=str),
                }
            ],
        )

    def read_manifest(self, run_id: str) -> dict | None:
        self.ensure_tables()
        df = self._query(
            f"SELECT record_json FROM `{self.runs_table}` WHERE run_id = @run_id",
            {"run_id": run_id},
        )
        return combine_records(run_id, [json.loads(s) for s in df["record_json"]])

    def list_runs(self) -> list[str]:
        self.ensure_tables()
        df = self._query(f"SELECT DISTINCT run_id FROM `{self.runs_table}` ORDER BY run_id", {})
        return list(df["run_id"])

    def append_rows(self, run_id: str, rows: list[dict]) -> None:
        if not rows:
            return
        self.ensure_tables()
        self._load(self.rows_table, ROW_SCHEMA, table_rows(rows))

    def done_keys(self, run_id: str) -> set[str]:
        self.ensure_tables()
        df = self._query(
            f"SELECT DISTINCT cache_key FROM `{self.rows_table}` "
            "WHERE run_id = @run_id AND status != 'error'",
            {"run_id": run_id},
        )
        return set(df["cache_key"])

    def summaries(self, run_id: str) -> dict[str, str]:
        self.ensure_tables()
        df = self._query(
            f"SELECT cache_key, raw_output FROM `{self.rows_table}` "
            f"WHERE run_id = @run_id AND outcome = '{SUMMARY_OUTCOME}' "
            "AND status = 'ok'",
            {"run_id": run_id},
        )
        return {k: clean_summary(v) for k, v in zip(df["cache_key"], df["raw_output"])}

    def read_rows(self, run_ids: list[str], include_text: bool = False) -> pd.DataFrame:
        """Answers for these runs. Text columns stay in BigQuery unless asked for."""
        self.ensure_tables()
        cols = [c for c in ROW_COLUMNS if include_text or c not in TEXT_COLUMNS]
        df = self._query(
            f"SELECT {', '.join(cols)} FROM `{self.rows_table}` WHERE run_id IN UNNEST(@run_ids)",
            {"run_ids": list(run_ids)},
        )
        return df.reindex(columns=cols)
