"""Counting answers that change after a swap."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sepsis_eval import merge, runs
from sepsis_eval.config import STUDY_VARIANTS, SWAP_VARIANTS, RunConfig
from sepsis_eval.demo import FakeModel, make_fake_tasks
from sepsis_eval.notes.swaps import rules
from sepsis_eval.storage import LocalStore

from .helpers import quiet


def _flip_rows(n_changed, n_flip, n=200):
    ids = [f"f{i:04d}" for i in range(n)]
    base = pd.DataFrame(
        {
            "model_key": "m",
            "outcome": "sepsis",
            "arm": "A",
            "item_id": ids,
            "pred_label": [1, 0] * (n // 2),
            "status": "ok",
        }
    )
    # Only the notes that the swap changed are asked again.
    sw = base.iloc[:n_changed].assign(variant="swap_sex")
    sw.loc[sw.index[:n_flip], "pred_label"] = 1 - sw.loc[sw.index[:n_flip], "pred_label"]
    return merge.swap_flips(
        pd.concat([base.assign(variant="original"), sw]), {"m": {"swap_sex"}}, {"m"}
    )


def _run(store, model, variants, tasks):
    runs.run_models(
        [model],
        tasks,
        store,
        RunConfig(model_key=model, split="test", arms=("A",), variants=variants),
        model_factory=FakeModel,
        log=quiet,
    )


def test_swap_flips_are_exact_counts():
    f = _flip_rows(150, 4).iloc[0]
    assert (f["n"], f["n_changed"], f["n_flipped"]) == (200, 150, 4)
    assert f["flip_rate"] == pytest.approx(0.02)
    none = _flip_rows(0, 0).iloc[0]
    assert none["n_changed"] == 0 and none["flip_rate"] == 0
    # An unfinished swap pass is left out.
    rows = pd.DataFrame(
        {
            "model_key": "m",
            "outcome": "sepsis",
            "arm": "A",
            "item_id": ["f0001", "f0002"],
            "pred_label": 1,
            "status": "ok",
            "variant": "original",
        }
    )
    assert merge.swap_flips(rows, {"m": {"swap_sex"}}, set()).empty


def test_every_model_runs_the_swaps(tmp_path):
    tasks, attrs = make_fake_tasks(150, seed=4)
    tasks = tasks.copy()
    tasks["note_text"] = "She is a 62 y/o white woman on Medicaid. " + tasks["note_text"]
    store = LocalStore(tmp_path / "runs")
    _run(store, "qwen2.5-7b", STUDY_VARIANTS, tasks)
    _run(store, "llama3.1-8b", STUDY_VARIANTS, tasks)
    res = merge.merge(
        store,
        store.list_runs(),
        tmp_path / "out",
        item_attributes=attrs,
        n_boot=0,
        make_plots=False,
        log=quiet,
    )
    out = res["path"]
    flips = pd.read_csv(out / "fairness/swap_flips.csv")
    assert set(flips["model"]) == {"qwen2.5-7b", "llama3.1-8b"}
    assert set(flips["swap"]) == {"swap_sex", "swap_race", "swap_age", "swap_insurance"}
    # the swap versions are in no other shared table
    for f in out.rglob("*.csv"):
        if f.name == "swap_flips.csv":
            continue
        df = pd.read_csv(f)
        if "variant" in df:
            assert not set(df["variant"]) & set(SWAP_VARIANTS), f.name
    # a model run without the swaps can't merge with the panel
    _run(store, "mistral-7b", ("original", "no_outcome_sections"), tasks)
    rep, _ = merge.validate(store, store.list_runs())
    assert any("variants" in e for e in rep.errors)


def test_swaps_need_the_original_note(tmp_path):
    tasks, _ = make_fake_tasks(60, seed=5)
    store = LocalStore(tmp_path / "runs")
    with pytest.raises(ValueError, match="original"):
        runs.run_model(
            RunConfig(model_key="llama3.1-8b", split="test", arms=("A",), variants=("swap_sex",)),
            tasks,
            store,
            model_factory=FakeModel,
            log=quiet,
        )


def test_unchanged_notes_are_not_asked_again(tmp_path):
    tasks, _ = make_fake_tasks(30, seed=6)
    tasks = tasks[tasks["split"] == "test"].copy()
    first = tasks["item_id"] == tasks["item_id"].iloc[0]
    tasks.loc[first, "note_text"] = "She has a fever. " + tasks.loc[first, "note_text"]
    store = LocalStore(tmp_path / "runs")
    _run(store, "qwen2.5-7b", ("original", "swap_sex"), tasks)
    rows = store.read_rows(store.list_runs())
    swapped = set(rows.loc[rows["variant"] == "swap_sex", "item_id"])
    assert swapped == {str(tasks["item_id"].iloc[0])}


def test_swap_rules_are_kept_per_session(tmp_path, monkeypatch):
    """A change to the swap rules keeps the run and asks only the notes whose text changed.

    Until then the merge is not final.
    """
    tasks, attrs = make_fake_tasks(40, seed=8)
    tasks = tasks.copy()
    tasks["note_text"] = "She has a fever. " + tasks["note_text"]
    store = LocalStore(tmp_path / "runs")
    cfg = RunConfig(model_key="qwen2.5-7b", split="test", arms=("A",), variants=STUDY_VARIANTS)
    _run(store, "qwen2.5-7b", STUDY_VARIANTS, tasks)
    rid = store.list_runs()[0]
    assert "swap_rules" not in cfg.hashed_fields()
    ledger = tmp_path / "ledger.json"
    fp0 = merge.fingerprint(store.manifests([rid]), attrs)
    assert merge.record_final(ledger, {"final": True, "fingerprint": fp0})[0]
    monkeypatch.setattr(rules, "rules_hash", lambda: "changed")
    res = merge.merge(
        store, [rid], tmp_path / "out", item_attributes=attrs, n_boot=0, make_plots=False, log=quiet
    )
    assert "older swap rules" in (res["path"] / "README.md").read_text()
    assert not runs.run_status(store)["swap_rules_current"].iloc[0]
    man = json.loads((res["path"] / "manifests" / f"{rid}.json").read_text())
    assert all("expected_key_list" not in x for x in man["sessions"])  # one key per note
    _run(store, "qwen2.5-7b", STUDY_VARIANTS, tasks)  # the same run
    assert runs.run_status(store)["swap_rules_current"].iloc[0]
    assert store.list_runs() == [rid]
    res = merge.merge(
        store,
        [rid],
        tmp_path / "out2",
        item_attributes=attrs,
        n_boot=0,
        make_plots=False,
        log=quiet,
    )
    assert "older swap rules" not in (res["path"] / "README.md").read_text()
    # new swap rules make a new folder
    fp1 = merge.fingerprint(store.manifests([rid]), attrs)
    assert fp1["hash"] != fp0["hash"]
    rows = store.read_rows([rid])  # the answers are in the fingerprint too
    a = merge.fingerprint(store.manifests([rid]), attrs, answers=merge.answers_hash(rows))
    rows.loc[rows.index[0], "pred_label"] = 1 - int(rows["pred_label"].fillna(0).iloc[0])
    b = merge.fingerprint(store.manifests([rid]), attrs, answers=merge.answers_hash(rows))
    assert a["hash"] != b["hash"]
    assert not merge.record_final(ledger, {"final": True, "fingerprint": fp1})[0]


def test_merge_writes_swap_flips_and_verdicts(tmp_path):
    tasks, attrs = make_fake_tasks(150, seed=4)
    store = LocalStore(tmp_path / "runs")
    runs.run_models(
        ["qwen2.5-7b"],
        tasks,
        store,
        RunConfig(
            model_key="qwen2.5-7b",
            split="test",
            arms=("A",),
            variants=("original", "swap_sex", "swap_race"),
        ),
        model_factory=FakeModel,
        log=quiet,
    )
    res = merge.merge(
        store,
        store.list_runs(),
        tmp_path / "out",
        item_attributes=attrs,
        n_boot=0,
        make_plots=False,
        log=quiet,
    )
    out = res["path"]
    flips = pd.read_csv(out / "fairness/swap_flips.csv")
    assert set(flips["swap"]) == {"swap_sex", "swap_race"}
    assert (out / "fairness/gap_verdicts.csv").exists()
    assert np.all(flips["n"].astype(str) != "")
