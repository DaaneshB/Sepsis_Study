"""The notebook opens in demo mode, and every STEP runs from start to finish.

Cells run in order with exec(), as Run all does. Real steps use invented notes, with stand-ins
for BigQuery, the Colab sign-in, and the model loader.
"""

import ast
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from sepsis_eval import colab, demo, storage
from sepsis_eval.cohort import bigquery, sampling
from sepsis_eval.llm import huggingface

from .test_explore import raw_counts

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "sepsis_eval.ipynb"
REAL_STEPS = [
    "test_connection",
    "check_data",
    "build_test_set",
    "explore",
    "run_models",
    "merge_results",
]


def _code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return [c for c in cells if c["cell_type"] == "code"]


def _run_all(ns, **settings):
    """Run every code cell in `ns`, with these settings changed in the two settings cells."""
    for i, cell in enumerate(_code_cells()):
        exec(compile("".join(cell["source"]), f"cell {i}", "exec"), ns)
        if i < 2:
            ns.update({k: v for k, v in settings.items() if k in ns})
    return ns


@pytest.fixture
def shown(monkeypatch, tmp_path):
    """A stand-in for IPython's display, and an empty working folder."""
    out = []
    display = types.ModuleType("IPython.display")
    display.display = out.append
    display.Markdown = display.Image = lambda x: x
    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: None  # matplotlib asks for these two
    ipython.version_info = (8, 24)
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    monkeypatch.chdir(tmp_path)
    return out


@pytest.fixture
def real(monkeypatch, shown, tmp_path):
    """Real steps on invented data. Records what was asked of BigQuery and the GPU."""
    calls = {"sql": [], "tables": {}, "gpu": None}
    tasks, attributes = demo.make_fake_tasks(n_items=600)

    def setup(use_fake_data, need_gpu, log=print):
        calls["gpu"] = need_gpu
        return {"packages": {"pandas": pd.__version__}}

    class Store(storage.LocalStore):
        approved_for_mimic = True

        def __init__(self, client, project):
            super().__init__(tmp_path / "store")

    def run_sql(client, sql, params=None):
        calls["sql"].append(sql)
        wide = tasks.pivot(index="item_id", columns="outcome", values="label")
        return wide.add_prefix("label_").reset_index()

    def write_table(client, df, project, table, dataset="sepsis"):
        assert table not in calls["tables"], "test set overwritten"
        calls["tables"][table] = df
        return table

    monkeypatch.setattr(colab, "setup", setup)
    monkeypatch.setattr(colab, "hf_login", lambda: None)
    monkeypatch.setattr(bigquery, "client", lambda project: object())
    monkeypatch.setattr(bigquery, "require_uci_account", lambda client: "UCInetID@uci.edu")
    monkeypatch.setattr(bigquery, "run_sql", run_sql)
    monkeypatch.setattr(bigquery, "write_table", write_table)
    monkeypatch.setattr(
        bigquery, "load_tasks", lambda client, project, split, *a: tasks[tasks["split"] == split]
    )
    monkeypatch.setattr(bigquery, "load_item_attributes", lambda *a, **k: attributes)
    monkeypatch.setattr(
        bigquery,
        "outcome_prevalence",
        lambda *a: {"bsi": 0.1, "sepsis": 0.2, "septic_shock": 0.06, "death": 0.08},
    )
    monkeypatch.setattr(storage, "BigQueryStore", Store)
    monkeypatch.setattr(huggingface, "load_model", demo.FakeModel)
    return calls


def test_there_is_one_notebook():
    assert [p.name for p in (ROOT / "notebooks").glob("*.ipynb")] == ["sepsis_eval.ipynb"]


def test_the_notebook_opens_in_demo_mode_with_no_outputs():
    cells = _code_cells()
    assert all(not c["outputs"] and c["execution_count"] is None for c in cells)
    ns = {}
    exec("".join(cells[0]["source"]), ns)
    assert ns["STEP"] == "demo" and ns["SPLIT"] == "dev" and ns["SAVE_TO_DRIVE"] is False


def test_every_cell_is_plain_python():
    """No % or ! commands, so these tests run the same code as Colab."""
    for cell in _code_cells():
        ast.parse("".join(cell["source"]))


def test_unknown_step_is_refused(shown):
    with pytest.raises(ValueError, match="pick one of"):
        _run_all({}, STEP="run_model")


@pytest.mark.parametrize("step", REAL_STEPS)
def test_real_steps_refuse_to_run_outside_colab(shown, step):
    with pytest.raises(RuntimeError, match="Colab only"):
        _run_all({}, STEP=step)


def test_demo_runs_start_to_finish(shown, monkeypatch):
    monkeypatch.setattr(bigquery, "client", lambda project: pytest.fail("the demo used BigQuery"))
    # Settings left over from a real run must not change or break the demo.
    ns = _run_all({}, N_BOOT=50, SPLIT="test", LIMIT=5, RUN_IDS=["x"])
    status = ns["runs"].run_status(ns["store"])
    assert len(status) == 3 and status["complete"].all() and set(status["split"]) == {"dev"}
    assert (ns["result"]["path"] / "README.md").exists() and not ns["result"]["final"]
    assert ns["result"]["fairness"]


def test_connection_step_only_counts(real, shown):
    _run_all({}, STEP="test_connection")
    assert real["gpu"] is False and len(real["sql"]) == 1 and not real["tables"]
    assert "mimiciv_3_1_hosp.admissions" in real["sql"][0]
    assert "mimiciv_note.discharge" in real["sql"][0] and real["sql"][0].count("COUNT(*)") == 2


@pytest.mark.parametrize("account", ["someone@gmail.com", "someone@uci.edu.example.com", "None"])
def test_only_a_uci_account_may_go_on(monkeypatch, account):
    monkeypatch.setattr(bigquery, "run_sql", lambda c, sql: pd.DataFrame({"account": [account]}))
    with pytest.raises(RuntimeError, match="@uci.edu"):
        bigquery.require_uci_account(None)
    monkeypatch.setattr(
        bigquery, "run_sql", lambda c, sql: pd.DataFrame({"account": ["a@UCI.edu"]})
    )
    assert bigquery.require_uci_account(None) == "a@UCI.edu"


def test_check_data_runs_the_two_total_queries_only(real, shown, capsys):
    _run_all({}, STEP="check_data")
    assert real["gpu"] is False
    assert real["sql"] == [
        (ROOT / "sql" / f).read_text(encoding="utf-8")
        for f in ("06_check_all.sql", "07_data_report.sql")
    ]
    assert not real["tables"] and "Skipped" in capsys.readouterr().out


def test_build_test_set_writes_once_with_the_agreed_settings(real, monkeypatch):
    seen = {}
    make = sampling.make_test_set
    tasks, _ = demo.make_fake_tasks(n_items=6000)  # enough stays for 400 of each class
    wide = tasks.pivot(index="item_id", columns="outcome", values="label")
    cohort = wide.add_prefix("label_").reset_index()
    monkeypatch.setattr(bigquery, "run_sql", lambda c, sql: real["sql"].append(sql) or cohort)
    monkeypatch.setattr(sampling, "make_test_set", lambda c, **k: seen.update(k) or make(c, **k))
    _run_all({}, STEP="build_test_set")
    assert seen == {"n_per_class": {"dev": 50, "test": 400}, "dev_frac": 0.30, "seed": 2027}
    assert list(real["tables"]) == ["test_set_v1"] and real["gpu"] is False
    assert "PARTITION BY subject_id" in real["sql"][0] and "cohort_v2" in real["sql"][0]
    assert "CONCAT('2027:', CAST(hadm_id AS STRING))" in real["sql"][0]
    with pytest.raises(AssertionError, match="overwritten"):
        _run_all({}, STEP="build_test_set")


def test_explore_shows_totals_and_never_note_text(real, shown, capsys, monkeypatch):
    monkeypatch.setattr(
        bigquery, "run_sql", lambda client, sql: real["sql"].append(sql) or raw_counts()
    )
    monkeypatch.setattr(
        huggingface, "load_tokenizers", lambda specs: {s.key: OSError() for s in specs}
    )
    _run_all({}, STEP="explore")
    assert real["sql"] == [(ROOT / "sql" / "08_explore.sql").read_text(encoding="utf-8")]
    assert real["gpu"] is False and not real["tables"]
    printed = capsys.readouterr().out
    assert "## Patients and outcomes" in printed and "Invented discharge note" not in printed


def test_pilot_full_run_and_merge_in_one_session(real):
    ns = _run_all({}, N_BOOT=50)  # the demo first, in the same session

    _run_all(ns, STEP="run_models", LIMIT=5)
    assert real["gpu"] is True
    pilot = ns["runs"].run_status(ns["store"])
    assert len(pilot) == 1 and pilot["data_source"].iloc[0] == "mimic"
    _run_all(ns, STEP="run_models", LIMIT=None)
    full = ns["runs"].run_status(ns["store"])
    assert full["run_id"].tolist() == pilot["run_id"].tolist() and full["complete"].all()

    _run_all(ns, STEP="merge_results", N_BOOT=50)
    assert real["gpu"] is False and (ns["result"]["path"] / "README.md").exists()
