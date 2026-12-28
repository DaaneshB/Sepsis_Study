"""A merge refuses runs that are incomplete or cannot be compared."""

from __future__ import annotations

import pytest

from sepsis_eval import merge, runs
from sepsis_eval.config import RunConfig, get_model
from sepsis_eval.demo import FakeModel, make_fake_tasks
from sepsis_eval.storage import LocalStore

from .helpers import quiet


def test_incomplete_run_is_refused(tmp_path):
    tasks, _ = make_fake_tasks(40, seed=9)
    store = LocalStore(tmp_path)
    runs.run_model(
        RunConfig(model_key="qwen2.5-7b", split="test", limit=2),
        tasks,
        store,
        model=FakeModel(get_model("qwen2.5-7b")),
        log=quiet,
    )
    ids = store.list_runs()
    rep, _ = merge.validate(store, ids)
    assert not rep.ok and "incomplete" in rep.errors[0]
    rep2, _ = merge.validate(store, ids, allow_partial=True)
    assert rep2.ok and any("incomplete" in w for w in rep2.warnings)


def test_incomparable_runs_are_refused(tmp_path):
    tasks, _ = make_fake_tasks(40, seed=9)
    store = LocalStore(tmp_path)
    runs.run_model(
        RunConfig(model_key="qwen2.5-7b", split="test"),
        tasks,
        store,
        model=FakeModel(get_model("qwen2.5-7b")),
        log=quiet,
    )
    runs.run_model(
        RunConfig(model_key="mistral-7b", split="test", max_new_tokens=128),
        tasks,
        store,
        model=FakeModel(get_model("mistral-7b")),
        log=quiet,
    )
    rep, _ = merge.validate(store, store.list_runs())
    assert any("max_new_tokens" in e for e in rep.errors)


def test_two_runs_for_one_model_refused(tmp_path):
    tasks, _ = make_fake_tasks(40, seed=9)
    store = LocalStore(tmp_path)
    for n in (256, 200):
        runs.run_model(
            RunConfig(model_key="qwen2.5-7b", split="test", max_new_tokens=n),
            tasks,
            store,
            model=FakeModel(get_model("qwen2.5-7b")),
            log=quiet,
        )
    rep, _ = merge.validate(store, store.list_runs())
    assert any("more than one run" in e for e in rep.errors)


def test_duplicate_run_id_and_stale_keys(tmp_path):
    tasks, _ = make_fake_tasks(40, seed=9)
    store = LocalStore(tmp_path)
    s = runs.run_model(
        RunConfig(model_key="qwen2.5-7b", split="test", limit=3),
        tasks,
        store,
        model=FakeModel(get_model("qwen2.5-7b")),
        log=quiet,
    )
    rid = s["run_id"]
    rep, _ = merge.validate(store, [rid, rid], allow_partial=True)
    assert any("more than once" in e for e in rep.errors)
    row = store.read_rows([rid]).iloc[0].to_dict()
    stale = [dict(row, cache_key=f"stale{i}") for i in range(500)]  # keys from an old layout
    store.append_rows(rid, stale)
    rep2, rows = merge.validate(store, [rid])
    assert not rep2.ok and not rows["cache_key"].str.startswith("stale").any()


def test_sessions_with_different_weight_types_are_flagged(tmp_path):
    tasks, _ = make_fake_tasks(20, seed=1)
    store = LocalStore(tmp_path / "runs")
    for i, dt in enumerate(("bfloat16", "float16")):
        m = FakeModel(get_model("qwen2.5-7b"))
        m.loaded_dtype = dt
        runs.run_model(
            RunConfig(model_key="qwen2.5-7b", split="test", limit=10 * (i + 1)),
            tasks,
            store,
            model=m,
            log=quiet,
        )
    rep, _ = merge.validate(store, store.list_runs(), allow_partial=True)
    assert any("different types" in w for w in rep.warnings)


def test_models_with_different_number_formats_are_flagged(tmp_path):
    tasks, _ = make_fake_tasks(20, seed=1)
    store = LocalStore(tmp_path)
    for key, number_format in (("qwen2.5-7b", "4bit-bf16"), ("mistral-7b", "4bit-fp16")):
        cfg = RunConfig(model_key=key, split="test", compute_dtype=number_format)
        runs.run_model(cfg, tasks, store, model=FakeModel(cfg.model), log=quiet)
    rep, _ = merge.validate(store, store.list_runs())
    assert rep.ok and any("number formats ['bf16', 'fp16']" in w for w in rep.warnings)


def test_unknown_small_cell_policy_leaves_no_folder(tmp_path):
    tasks, _ = make_fake_tasks(40, seed=9)
    store = LocalStore(tmp_path / "runs")
    runs.run_model(
        RunConfig(model_key="qwen2.5-7b", split="test"),
        tasks,
        store,
        model=FakeModel(get_model("qwen2.5-7b")),
        log=quiet,
    )
    with pytest.raises(ValueError, match="small_cells"):
        merge.merge(store, store.list_runs(), tmp_path / "out", small_cells="nope", log=quiet)
    assert not (tmp_path / "out").exists()
