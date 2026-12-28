"""BigQueryStore against an in-memory stand-in for the BigQuery client."""

from __future__ import annotations

import json

import pandas as pd
import pytest

pytest.importorskip("google.cloud.bigquery")

from google.cloud import bigquery as bq  # noqa: E402

from sepsis_eval import runs  # noqa: E402
from sepsis_eval.config import RunConfig, get_model  # noqa: E402
from sepsis_eval.demo import FakeModel, make_fake_tasks  # noqa: E402
from sepsis_eval.storage import BigQueryStore  # noqa: E402

from .helpers import quiet  # noqa: E402


class _Job:
    def __init__(self, df=None):
        self.df = df

    def result(self):
        return self

    def to_dataframe(self):
        return self.df


class FakeBQ:
    """Keeps appended rows per table and answers the few queries the store makes."""

    def __init__(self):
        self.tables = {}
        self.loads = 0

    def create_table(self, table, exists_ok=False):
        self.tables.setdefault(f"{table.project}.{table.dataset_id}.{table.table_id}", [])

    def load_table_from_json(self, rows, table_id, job_config=None):
        assert job_config.write_disposition == "WRITE_APPEND"
        self.tables[table_id].extend(json.loads(json.dumps(rows, default=str)))
        self.loads += 1
        return _Job()

    def query(self, sql, job_config=None):
        params = {
            p.name: getattr(p, "value", None) or getattr(p, "values", None)
            for p in job_config.query_parameters
        }
        table = sql.split("`")[1]
        df = pd.DataFrame(self.tables[table])
        if df.empty:
            return _Job(pd.DataFrame(columns=["record_json", "run_id", "cache_key", "raw_output"]))
        if "run_id = @run_id" in sql:
            df = df[df["run_id"] == params["run_id"]]
        if "IN UNNEST(@run_ids)" in sql:
            df = df[df["run_id"].isin(params["run_ids"])]
        if "status != 'error'" in sql:
            df = df[df["status"] != "error"]
        if "__summary__" in sql:
            df = df[(df["outcome"] == "__summary__") & (df["status"] == "ok")]
        if "DISTINCT run_id" in sql:
            df = df[["run_id"]].drop_duplicates().sort_values("run_id")
        if "DISTINCT cache_key" in sql:
            df = df[["cache_key"]].drop_duplicates()
        return _Job(df.reset_index(drop=True))


def test_run_resume_and_status_through_bigquery_store():
    client = FakeBQ()
    store = BigQueryStore(client, "proj")
    tasks, _ = make_fake_tasks(30, seed=2)
    spec = get_model("qwen2.5-7b")
    cfg = RunConfig(model_key=spec.key, split="test", checkpoint_every=25)
    with pytest.raises(KeyboardInterrupt):
        runs.run_model(cfg, tasks, store, model=FakeModel(spec, crash_after=60), log=quiet)
    s = runs.run_model(
        RunConfig(model_key=spec.key, split="test", checkpoint_every=25),
        tasks,
        store,
        model=FakeModel(spec),
        log=quiet,
    )
    assert s["status"] == "completed"
    st = runs.run_status(store)
    assert st["complete"].iloc[0] and st["sessions"].iloc[0] == 2
    rows = store.read_rows(store.list_runs())
    assert "raw_output" not in rows.columns  # text stays in BigQuery unless asked
    assert len(client.tables["proj.sepsis.llm_outputs_v1"]) >= s["expected"]


def test_ensure_tables_adds_newer_columns_to_an_existing_table():
    class OldTableBQ(FakeBQ):
        """create_table returns the existing table, made before evidence_found existed."""

        def __init__(self):
            super().__init__()
            self.updates = []

        def create_table(self, table, exists_ok=False):
            super().create_table(table, exists_ok)
            old = bq.Table(
                f"{table.project}.{table.dataset_id}.{table.table_id}",
                schema=[f for f in table.schema if f.name != "evidence_found"],
            )
            return old

        def update_table(self, table, fields):
            self.updates.append((table.table_id, fields, [f.name for f in table.schema]))
            return table

    client = OldTableBQ()
    BigQueryStore(client, "proj").ensure_tables()
    rows_updates = [u for u in client.updates if "evidence_found" in u[2]]
    assert len(rows_updates) == 1 and rows_updates[0][1] == ["schema"]
    assert rows_updates[0][2][-1] == "evidence_found"
