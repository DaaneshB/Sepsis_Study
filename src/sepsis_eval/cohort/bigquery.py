"""BigQuery helpers: run a query, save a table, and load the notes a run needs.

Derived tables are versioned (cohort_v1, cohort_v2) and never overwritten.
"""

from __future__ import annotations

import pandas as pd

from ..config import OUTCOMES

# Column names in sepsis.cohort_v2, as written by sql/05_cohort_v2.sql.
COHORT_COLUMNS = {
    "item_id": "hadm_id",
    "note_text": "note_text",
    "label_bsi": "label_bsi",
    "label_sepsis": "label_sepsis",
    "label_septic_shock": "label_septic_shock",
    "label_death": "label_death",
}


def client(project: str):
    """A BigQuery client that bills queries to `project`."""
    from google.cloud import bigquery

    return bigquery.Client(project=project)


def require_uci_account(bq_client, domain: str = "uci.edu") -> str:
    """Stop unless BigQuery sees a UCI account. Access to MIMIC-IV is tied to that account."""
    account = str(run_sql(bq_client, "SELECT SESSION_USER() AS account")["account"].iloc[0])
    if not account.lower().endswith("@" + domain):
        raise RuntimeError(f"signed in as {account}; sign in with an @{domain} account")
    return account


def connection_test(bq_client) -> pd.DataFrame:
    """Count admissions and discharge notes. Two large numbers mean that MIMIC-IV is connected."""
    return run_sql(
        bq_client,
        """
        SELECT 'Admissions' AS item, COUNT(*) AS n
        FROM `physionet-data.mimiciv_3_1_hosp.admissions`
        UNION ALL
        SELECT 'Discharge notes', COUNT(*) FROM `physionet-data.mimiciv_note.discharge`
        ORDER BY item""",
    )


def run_sql(bq_client, sql: str, params: dict | None = None) -> pd.DataFrame:
    """Run a query and return the result as a DataFrame."""
    from google.cloud import bigquery

    qp = []
    for name, value in (params or {}).items():
        typ = "INT64" if isinstance(value, int) else "STRING"
        qp.append(bigquery.ScalarQueryParameter(name, typ, value))
    job = bq_client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=qp))
    return job.to_dataframe()


def write_table(
    bq_client, df: pd.DataFrame, project: str, table: str, dataset: str = "sepsis"
) -> str:
    """Save a DataFrame as a new table. Fails if the table already exists."""
    from google.cloud import bigquery

    table_id = f"{project}.{dataset}.{table}"
    cfg = bigquery.LoadJobConfig(write_disposition=bigquery.WriteDisposition.WRITE_EMPTY)
    bq_client.load_table_from_dataframe(df, table_id, job_config=cfg).result()
    return table_id


def load_tasks(
    bq_client,
    project: str,
    split: str,
    cohort_table: str = "cohort_v2",
    test_set_table: str = "test_set_v1",
    dataset: str = "sepsis",
    columns: dict | None = None,
) -> pd.DataFrame:
    """One row per question in a split: item_id, outcome, split, label, note_text.

    Labels come from the test-set table, which is frozen. Two checks stop a run whose test set
    no longer matches the cohort: every stay must still exist, and every label must agree.
    """
    c = dict(COHORT_COLUMNS, **(columns or {}))
    label_case = (
        "CASE t.outcome "
        + " ".join(f"WHEN '{o}' THEN c.{c['label_' + o]}" for o in OUTCOMES)
        + " END"
    )
    sql = f"""
    SELECT CAST(t.item_id AS STRING) AS item_id, t.outcome, t.split, t.label,
           c.{c["note_text"]} AS note_text, {label_case} AS cohort_label
    FROM `{project}.{dataset}.{test_set_table}` AS t
    JOIN `{project}.{dataset}.{cohort_table}` AS c
      ON CAST(c.{c["item_id"]} AS STRING) = CAST(t.item_id AS STRING)
    WHERE t.split = @split
    """
    df = run_sql(bq_client, sql, {"split": split})
    n_test = run_sql(
        bq_client,
        f"SELECT COUNT(*) AS n FROM `{project}.{dataset}.{test_set_table}` WHERE split = @split",
        {"split": split},
    )["n"].iloc[0]
    if int(n_test) != len(df):
        raise ValueError(
            f"{int(n_test) - len(df)} test-set rows have no stay in {cohort_table}; "
            "the test set and cohort versions do not match"
        )
    mismatch = int((df["label"].astype(int) != df["cohort_label"].astype(int)).sum())
    if mismatch:
        raise ValueError(
            f"{mismatch} test-set labels no longer match {cohort_table}; "
            "the test set was built from a different cohort version"
        )
    return df.drop(columns=["cohort_label"])


def load_item_attributes(
    bq_client,
    project: str,
    cohort_table: str = "cohort_v2",
    dataset: str = "sepsis",
    columns: dict | None = None,
    group_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Per-stay columns for the merge: the sepsis label and the patient groups."""
    c = dict(COHORT_COLUMNS, **(columns or {}))
    groups = "".join(f", CAST({g} AS STRING) AS {g}" for g in group_columns)
    sql = (
        f"SELECT CAST({c['item_id']} AS STRING) AS item_id, {c['label_sepsis']} AS label_sepsis"
        f"{groups} FROM `{project}.{dataset}.{cohort_table}`"
    )
    return run_sql(bq_client, sql)


def outcome_prevalence(
    bq_client,
    project: str,
    cohort_table: str = "cohort_v2",
    dataset: str = "sepsis",
    columns: dict | None = None,
) -> dict:
    """Each outcome's rate in the whole cohort.

    The test set is balanced by design, so PPV and NPV are also reported at these real rates.
    """
    c = dict(COHORT_COLUMNS, **(columns or {}))
    cols = ", ".join(f"AVG(CAST({c['label_' + o]} AS FLOAT64)) AS {o}" for o in OUTCOMES)
    df = run_sql(bq_client, f"SELECT {cols} FROM `{project}.{dataset}.{cohort_table}`")
    return {k: float(v) for k, v in df.iloc[0].items()}
