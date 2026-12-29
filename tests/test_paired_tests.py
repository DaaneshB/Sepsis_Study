"""McNemar and Holm, checked against known values and through a merge."""

from __future__ import annotations

import numpy as np
import pytest

from sepsis_eval import merge, metrics
from sepsis_eval.demo import make_fake_tasks
from sepsis_eval.merge.paired_tests import concordant_counts
from sepsis_eval.storage import LocalStore

from .helpers import BASE_MODELS, run_models


def test_mcnemar_counts_and_p_value():
    a = np.array([1] * 10 + [0] * 2 + [1] * 5)
    b = np.array([0] * 10 + [1] * 2 + [1] * 5)
    assert metrics.mcnemar_counts(a, b) == (10, 2)
    # Exact two-sided binomial: 2 * P(X <= 2) with 12 trials at 0.5 = 2 * 79 / 4096.
    assert metrics.mcnemar(a, b) == pytest.approx(158 / 4096)
    assert metrics.mcnemar(a, a) == 1.0


def test_mcnemar_reports_discordant_counts():
    a = np.array([1, 1, 0, 0])
    b = np.array([1, 0, 1, 0])
    assert metrics.mcnemar_counts(a, b) == (1, 1)


def test_holm_matches_a_worked_example():
    adjusted = metrics.holm_adjusted({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    rejected = metrics.holm_bonferroni({"x": 0.001, "y": 0.9})
    assert rejected["x"] and not rejected["y"]


def test_holm_adjusted_is_monotone_and_capped():
    adj = metrics.holm_adjusted({"a": 0.001, "b": 0.04, "c": 0.9})
    assert adj["a"] <= adj["b"] <= adj["c"] <= 1.0


def test_mcnemar_and_holm_in_the_merge_match_the_functions(tmp_path):
    tasks, _ = make_fake_tasks(200, seed=5)
    store = LocalStore(tmp_path)
    run_models(store, BASE_MODELS, tasks)
    _, rows = merge.validate(store, store.list_runs())
    answers = rows[rows["outcome"] != "__summary__"].copy()
    pairs = merge.mcnemar_models(answers)
    fam = pairs[(pairs["outcome"] == "sepsis") & (pairs["arm"] == "A")]
    assert len(fam) == 3 and (fam["family_size"] == 3).all()
    g = answers[(answers["outcome"] == "sepsis") & (answers["arm"] == "A")]
    va = metrics.correct_vector(g[g["model_key"] == BASE_MODELS[0]])
    vb = metrics.correct_vector(g[g["model_key"] == BASE_MODELS[1]])
    common = va.index.intersection(vb.index)
    row = fam[(fam["model_a"] == BASE_MODELS[0]) & (fam["model_b"] == BASE_MODELS[1])].iloc[0]
    assert row["p_raw"] == pytest.approx(metrics.mcnemar(va[common], vb[common]))
    adj = metrics.holm_adjusted(dict(zip(range(3), fam["p_raw"])))
    assert list(fam["p_holm"]) == pytest.approx([adj[i] for i in range(3)])
    arms = merge.mcnemar_arms(answers)
    assert set(arms["model"]) == set(BASE_MODELS)


def test_pairs_carry_every_count_that_the_p_value_rests_on():
    a = np.array([1] * 100 + [0] * 30 + [1] * 30 + [0] * 4, bool)
    b = np.array([1] * 100 + [1] * 30 + [0] * 30 + [0] * 4, bool)
    assert concordant_counts(a, b) == {"n_both_right": 100, "n_both_wrong": 4}
