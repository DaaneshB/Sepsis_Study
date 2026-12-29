"""The results folder holds totals only, and the same runs always give the same numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_eval import merge, runs
from sepsis_eval.config import RunConfig, get_model
from sepsis_eval.demo import FakeModel, make_fake_tasks
from sepsis_eval.merge.records import assert_no_row_data
from sepsis_eval.storage import LocalStore

from .helpers import BASE_MODELS, quiet, run_models


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Three finished runs on 700 invented notes."""
    tasks, attrs = make_fake_tasks(700, seed=5)
    store = LocalStore(tmp_path_factory.mktemp("runs"))
    run_models(store, BASE_MODELS, tasks)
    return store, tasks, attrs


def test_merge_writes_totals_only(done, tmp_path):
    store, _, attrs = done
    ids = runs.latest_runs(store, "test", "fake")
    res = merge.merge(store, ids, tmp_path, item_attributes=attrs, n_boot=50, log=quiet)
    out = res["path"]
    for f in [
        "README.md",
        "tables/headline.md",
        "tables/mcnemar.md",
        "runs.csv",
        "metrics/metrics_by_model.csv",
        "metrics/metrics_death_by_sepsis.csv",
        "stats/mcnemar_models.csv",
        "stats/mcnemar_arms.csv",
        "validation_report.json",
        "plots/f1_by_model.png",
    ]:
        assert (out / f).exists(), f
    for csv in out.rglob("*.csv"):
        cols = pd.read_csv(csv).columns
        assert not {"item_id", "raw_output", "evidence", "note_text", "cache_key"} & set(cols)
    text = "".join(p.read_text() for p in out.rglob("*") if p.suffix in (".md", ".csv", ".json"))
    assert "Invented discharge note" not in text and "f0001" not in text
    m = res["metrics"]
    assert len(m) == len(BASE_MODELS) * 4 * 2
    assert (out / "plots/auroc_by_model.png").exists() and (
        out / "plots/auprc_by_model.png"
    ).exists()
    for r in m.itertuples():
        assert (out / f"plots/calibration_{r.outcome}_arm{r.arm}.png").exists()
    assert set(res["death_by_sepsis"]["stratum"]) == {"with sepsis", "without sepsis"}


def test_a_table_with_single_notes_is_refused():
    for column in ("item_id", "cache_key", "note_text", "raw_output"):
        with pytest.raises(AssertionError, match="row-level"):
            assert_no_row_data(pd.DataFrame({column: ["x"], "n": [1]}), "table.csv")


def test_small_counts_are_shown_as_they_are(tmp_path):
    tasks, attrs = make_fake_tasks(60, seed=4)
    store = LocalStore(tmp_path / "runs")
    run_models(store, ["qwen2.5-7b", "mistral-7b"], tasks)
    res = merge.merge(
        store, store.list_runs(), tmp_path / "out", item_attributes=attrs, n_boot=0, log=quiet
    )
    m = pd.read_csv(res["path"] / "metrics/metrics_by_model.csv")
    assert (m["n"] == m[["tp", "fp", "fn", "tn"]].sum(axis=1)).all()
    assert m["tp"].between(1, 10).any() and m["recall"].notna().all()
    _, rows = merge.validate(store, store.list_runs())
    r = m.iloc[0]
    cell = rows[
        (rows["model_key"] == r["model"])
        & (rows["outcome"] == r["outcome"])
        & (rows["arm"] == r["arm"])
    ]
    found = (cell["label_true"] == 1) & (pd.to_numeric(cell["pred_label"]) == 1)
    assert r["tp"] == found.sum()
    text = "".join(p.read_text() for p in res["path"].rglob("*") if p.suffix in (".md", ".csv"))
    assert "withheld" not in text and "<11" not in text


def test_merge_writes_fairness_and_cut_note_tables(done, tmp_path):
    store, _, attrs = done
    res = merge.merge(
        store,
        runs.latest_runs(store, "test", "fake"),
        tmp_path,
        item_attributes=attrs,
        n_boot=0,
        prevalence={"sepsis": 0.2, "death": 0.1},
        log=quiet,
    )
    out = res["path"]
    for c in ("sex", "age_group"):
        f = pd.read_csv(out / f"fairness/metrics_by_{c}.csv")
        assert {"recall_gap", "positive_rate_gap", "recall_gap_noise95"} <= set(f.columns)
        keys = ["model", "outcome", "arm", "variant"]
        cells = f.groupby(keys)[["tp", "fp", "fn", "tn"]].sum().reset_index()
        whole = res["metrics"].merge(cells, on=keys, suffixes=("", "_sum"))
        for count in ("tp", "fp", "fn", "tn"):  # exact counts: the groups add up to the cell
            assert (whole[count] == whole[f"{count}_sum"]).all()
    assert (out / "metrics/metrics_by_note_cut.csv").exists() or res["by_note_cut"].empty
    m = res["metrics"]
    shown = m[m["outcome"] == "sepsis"]
    assert shown["ppv_at_prevalence"].notna().all()
    assert m[m["outcome"] == "bsi"]["ppv_at_prevalence"].isna().all()
    assert (
        m[m["outcome"] == "death"]["ppv_at_prevalence"].isna().all()
    )  # its mix is not the cohort's


def test_death_strata_refuse_missing_sepsis_labels(done):
    store, _, attrs = done
    _, rows = merge.validate(store, runs.latest_runs(store, "test", "fake"))
    bad = attrs.copy()
    bad.loc[bad.index[:5], "label_sepsis"] = np.nan
    with pytest.raises(ValueError):
        merge.death_by_sepsis(rows, bad, "wrong", 0, 1, 0.9)
    with pytest.raises(ValueError):
        merge.death_by_sepsis(rows, pd.concat([attrs, attrs.head(2)]), "wrong", 0, 1, 0.9)


def test_single_model_merge_and_no_bootstrap(tmp_path):
    tasks, attrs = make_fake_tasks(60, seed=6)
    store = LocalStore(tmp_path / "runs")
    runs.run_model(
        RunConfig(model_key="qwen2.5-7b", split="test"),
        tasks,
        store,
        model=FakeModel(get_model("qwen2.5-7b")),
        log=quiet,
    )
    res = merge.merge(
        store, store.list_runs(), tmp_path / "out", item_attributes=attrs, n_boot=0, log=quiet
    )
    assert res["mcnemar_models"].empty and (res["path"] / "tables/headline.md").exists()
    res2 = merge.merge(store, store.list_runs(), tmp_path / "out", n_boot=0, log=quiet)
    assert res2["path"] != res["path"]  # never writes into an old folder


def test_merge_with_two_note_versions(tmp_path):
    tasks, attrs = make_fake_tasks(150, seed=9)
    store = LocalStore(tmp_path / "runs")
    runs.run_models(
        BASE_MODELS[:1],
        tasks,
        store,
        RunConfig(
            model_key=BASE_MODELS[0], split="test", variants=("original", "no_outcome_sections")
        ),
        model_factory=FakeModel,
        log=quiet,
    )
    res = merge.merge(
        store,
        runs.latest_runs(store, "test", "fake"),
        tmp_path / "out",
        item_attributes=attrs,
        n_boot=0,
        make_plots=False,
        log=quiet,
    )
    cut = res["by_note_cut"]
    assert set(cut["variant"]) == {"original", "no_outcome_sections"}
    assert set(res["metrics"]["variant"]) == {"original", "no_outcome_sections"}


def test_look_only_folders(tmp_path):
    tasks, attrs = make_fake_tasks(150, seed=8)
    store = LocalStore(tmp_path / "runs")
    runs.run_models(
        BASE_MODELS[:2],
        tasks,
        store,
        RunConfig(model_key=BASE_MODELS[0], split="test"),
        model_factory=FakeModel,
        log=quiet,
    )
    res = merge.merge(
        store,
        runs.latest_runs(store, "test", "fake"),
        tmp_path / "out",
        item_attributes=attrs,
        n_boot=0,
        make_plots=False,
        log=quiet,
    )
    assert not res["final"] and (res["path"] / "FOR_A_LOOK_ONLY.txt").exists()
    assert "FOR A LOOK ONLY" in (res["path"] / "README.md").read_text()


def test_partial_merge_uses_only_notes_every_run_answered(tmp_path):
    tasks, attrs = make_fake_tasks(60, seed=2)
    store = LocalStore(tmp_path / "runs")
    runs.run_models(
        ["qwen2.5-7b"],
        tasks,
        store,
        RunConfig(model_key="qwen2.5-7b", split="test"),
        model_factory=FakeModel,
        log=quiet,
    )
    try:
        runs.run_models(
            ["mistral-7b"],
            tasks,
            store,
            RunConfig(model_key="mistral-7b", split="test", checkpoint_every=5),
            model_factory=lambda s: FakeModel(s, crash_after=300),
            log=quiet,
        )
    except KeyboardInterrupt:
        pass
    res = merge.merge(
        store,
        store.list_runs(),
        tmp_path / "out",
        item_attributes=attrs,
        n_boot=0,
        allow_partial=True,
        log=quiet,
    )
    m = res["metrics"]
    assert m["n"].astype(str).nunique() == 1  # one set of notes: every model, outcome, arm
    assert any("partial merge" in w for w in res["validation"].warnings)


def test_partial_merge_keeps_one_note_set_across_note_versions():
    rows = []
    for variant in ("original", "no_outcome_sections"):
        ids = [f"n{i}" for i in range(50)]
        if variant == "no_outcome_sections":
            ids = ids[:-3]  # 3 notes not answered yet
        rows.append(
            pd.DataFrame(
                {
                    "model_key": "m",
                    "outcome": "sepsis",
                    "arm": "A",
                    "variant": variant,
                    "item_id": ids,
                }
            )
        )
    kept, trimmed = merge.common_items(pd.concat(rows), partial=True)
    assert trimmed
    assert kept.groupby("variant")["item_id"].nunique().tolist() == [47, 47]


def test_bootstrap_cis_do_not_depend_on_storage_order(tmp_path):
    tasks, _ = make_fake_tasks(120, seed=3)
    outs = []
    for i, fails in enumerate((range(5, 900, 37), ())):  # retried errors reorder the rows
        store = LocalStore(tmp_path / f"runs{i}")
        spec = get_model("qwen2.5-7b")
        cfg = RunConfig(model_key="qwen2.5-7b", split="test", checkpoint_every=7)
        runs.run_model(cfg, tasks, store, model=FakeModel(spec, fail_on_calls=fails), log=quiet)
        if fails:  # resume retries the error rows
            runs.run_model(cfg, tasks, store, model=FakeModel(spec), log=quiet)
        res = merge.merge(
            store,
            store.list_runs(),
            tmp_path / f"out{i}",
            n_boot=50,
            log=quiet,
        )
        outs.append(res["metrics"].filter(like="_ci_").astype(float))
    pd.testing.assert_frame_equal(outs[0], outs[1])


def test_one_final_folder_per_test_set(tmp_path):
    fp = {"test_set": {"data_source": "fake", "split": "test", "test_set_id": "t1"}, "hash": "aaa"}
    ledger = tmp_path / "ledger.json"
    assert not merge.record_final(ledger, {"final": False, "fingerprint": fp})[0]
    assert merge.record_final(ledger, {"final": True, "fingerprint": fp})[0]
    assert merge.record_final(ledger, {"final": True, "fingerprint": fp})[0]  # same again
    other = dict(fp, hash="bbb")
    ok, msg = merge.record_final(ledger, {"final": True, "fingerprint": other})
    assert not ok and "already shared" in msg
    assert merge.record_final(
        ledger,
        {"final": True, "fingerprint": dict(other, test_set=dict(fp["test_set"], split="dev"))},
    )[0]
