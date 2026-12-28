"""Small helpers shared by the tests. Every note, label, and answer is invented."""

from __future__ import annotations

from sepsis_eval import merge, runs
from sepsis_eval.config import RunConfig
from sepsis_eval.demo import FakeModel, make_fake_tasks
from sepsis_eval.storage import LocalStore

BASE_MODELS = ["qwen2.5-7b", "llama3.1-8b", "mistral-7b"]


def quiet(*args, **kwargs):
    """A log function that prints nothing."""


def run_models(store, models, tasks, model_factory=FakeModel, **settings):
    """Run stand-in models on the test split."""
    cfg = RunConfig(model_key=models[0], split="test", **settings)
    return runs.run_models(models, tasks, store, cfg, model_factory=model_factory, log=quiet)


def folder_with_small_counts(tmp_path, n, seed, rates):
    """Merge stand-in models that are nearly perfect, so that small counts are common.

    rates: model -> (share of wrong answers, share of unreadable answers).
    Returns the merge result and the scored answers.
    """
    tasks, attributes = make_fake_tasks(n, seed=seed)
    store = LocalStore(tmp_path / "runs")
    for key, (wrong, unreadable) in rates.items():
        run_models(
            store,
            [key],
            tasks,
            lambda spec, e=wrong, b=unreadable: FakeModel(spec, error_rate=e, malformed_rate=b),
        )
    result = merge.merge(
        store, store.list_runs(), tmp_path / "out", item_attributes=attributes, n_boot=0, log=quiet
    )
    _, rows = merge.validate(store, store.list_runs())
    return result, rows[rows["outcome"] != "__summary__"]
