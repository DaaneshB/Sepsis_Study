"""Counting answers that change after a swap, and hiding the small counts."""

from __future__ import annotations

import collections
import json
import re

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


def test_swap_flips_follow_the_11_rule():
    f = _flip_rows(150, 4)
    assert f.loc[0, "n_flipped"] == 4 and f.loc[0, "n"] == 200 and f.loc[0, "n_changed"] == 150
    s = merge.shareable_flips(f)
    assert s.loc[0, "n_flipped"] == "hidden" and pd.isna(s.loc[0, "flip_rate"])
    assert s.loc[0, "result"] == "tested"
    s = merge.shareable_flips(_flip_rows(150, 30))
    assert s.loc[0, "n_flipped"] == 30 and s.loc[0, "flip_rate"] == 0.15
    s = merge.shareable_flips(_flip_rows(40, 35))  # 5 changed notes did not flip
    assert s.loc[0, "n_flipped"] == "hidden" and pd.isna(s.loc[0, "flip_rate"])
    # one marker for both reasons: with 12 changed notes, "hidden" can't pin 11 flips
    assert merge.shareable_flips(_flip_rows(12, 11)).loc[0, "n_flipped"] == "hidden"
    assert merge.shareable_flips(_flip_rows(12, 4)).loc[0, "n_flipped"] == "hidden"


def test_swap_flips_keep_note_counts_under_the_rule():
    for changed in (7, 195):  # 7 changed, or 5 unchanged
        s = merge.shareable_flips(_flip_rows(changed, 2))
        assert s.loc[0, "result"] == merge.NOT_TESTED_RULE
        assert pd.isna(s.loc[0, "n_changed"]) and pd.isna(s.loc[0, "n_flipped"])
    s = merge.shareable_flips(_flip_rows(11, 2, n=12))  # n of 12: one label, no pin
    assert s.loc[0, "result"] == merge.NOT_TESTED_RULE
    s = merge.shareable_flips(_flip_rows(0, 0))
    assert s.loc[0, "result"] == "no note changed" and s.loc[0, "n_flipped"] == 0
    s = merge.shareable_flips(_flip_rows(8, 2, n=8))  # tiny merge: n hidden too
    assert s.loc[0, "n"] == "<11" and pd.isna(s.loc[0, "flip_rate"])
    # an unfinished swap pass is left out
    ids = ["f0001", "f0002"]
    rows = pd.DataFrame(
        {
            "model_key": "m",
            "outcome": "sepsis",
            "arm": "A",
            "item_id": ids,
            "pred_label": 1,
            "status": "ok",
            "variant": "original",
        }
    )
    assert merge.swap_flips(rows, {"m": {"swap_sex"}}, set()).empty


def test_swap_flips_give_no_hidden_count_back():
    """Every n up to 60: no shown row narrows a hidden 1-10 count."""
    rows = [(n, c, f) for n in range(1, 61) for c in range(n + 1) for f in range(c + 1)]
    df = pd.DataFrame(rows, columns=["n", "n_changed", "n_flipped"]).assign(
        model="m", outcome="o", arm="A", swap="s"
    )
    df["flip_rate"] = df["n_flipped"] / df["n"]
    s = merge.shareable_flips(df)
    seen = collections.defaultdict(list)
    for k, r in zip(
        zip(
            s["n"].astype(str), s["n_changed"].astype(str), s["n_flipped"].astype(str), s["result"]
        ),
        rows,
    ):
        seen[k].append(r)
    for poss in seen.values():
        for q in (
            lambda n, c, f: c,
            lambda n, c, f: n - c,
            lambda n, c, f: f,
            lambda n, c, f: c - f,
        ):
            vals = {q(*p) for p in poss}
            assert not (all(1 <= v <= 10 for v in vals) and len(vals) < 10)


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
    assert all(len(x["started_at"]) == 10 for x in man["sessions"])  # dates only
    for f in (res["path"] / "manifests").glob("*.json"):  # no clock times at all
        txt = f.read_text()
        assert not re.search(r"\d{2}:\d{2}|\d{8}T\d{6}|_seconds", txt), f.name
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
    # new swap rules make a new folder: its flip counts could be subtracted from the first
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
