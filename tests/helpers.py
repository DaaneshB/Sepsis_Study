"""Small helpers shared by the tests. Every note, label, and answer is invented."""

from __future__ import annotations

from sepsis_eval import runs
from sepsis_eval.config import RunConfig
from sepsis_eval.demo import FakeModel

BASE_MODELS = ["qwen2.5-7b", "llama3.1-8b", "mistral-7b"]


def quiet(*args, **kwargs):
    """A log function that prints nothing."""


def run_models(store, models, tasks, model_factory=FakeModel, **settings):
    """Run stand-in models on the test split."""
    cfg = RunConfig(model_key=models[0], split="test", **settings)
    return runs.run_models(models, tasks, store, cfg, model_factory=model_factory, log=quiet)
