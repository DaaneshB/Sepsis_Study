"""McNemar and Holm, checked against known values and through a merge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_eval import merge, metrics
from sepsis_eval.demo import make_fake_tasks
from sepsis_eval.merge.paired_tests import concordant_counts
from sepsis_eval.storage import LocalStore

from .helpers import BASE_MODELS, folder_with_small_counts, run_models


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


def test_holm_p_from_a_hidden_row_is_banded():
    fam = [
        {"p_raw": 0.001, "a_right_b_wrong": 0, "a_wrong_b_right": 9},  # hidden, smallest p
        {"p_raw": 0.3, "a_right_b_wrong": 20, "a_wrong_b_right": 30},
        {"p_raw": 0.02, "a_right_b_wrong": 20, "a_wrong_b_right": 40},
    ]
    for i, r in enumerate(fam):
        r.update(
            outcome="bsi",
            arm="A",
            variant="original",
            model_a=f"a{i}",
            model_b=f"b{i}",
            n_pairs=200,
        )
    merge.add_holm(fam)
    out = merge.shareable(pd.DataFrame(fam), "pairs", pd.DataFrame())
    assert out.loc[0, "p_raw"] == "withheld" and out.loc[0, "p_holm"] == "withheld"
    # Holm would give 0.04 (<0.05, significant); Bonferroni gives 0.06
    assert out.loc[2, "p_holm"] == ">=0.05" and out.loc[1, "p_holm"] == ">=0.05"
    assert isinstance(out.loc[1, "p_raw"], float)  # visible rows keep their raw p
    assert list(out["p_adjust"]) == ["withheld", "bonferroni", "bonferroni"]
    assert out.loc[2, "significant_adj_0.05"] == False  # noqa: E712


def test_hidden_mcnemar_row_gives_no_p_to_combine_with_accuracy(tmp_path):
    res, _ = folder_with_small_counts(
        tmp_path,
        400,
        8,
        {"qwen2.5-7b": (0.0, 0.0), "gemma4-12b": (0.01, 0.0), "mistral-7b": (0.15, 0.02)},
    )
    pairs = pd.read_csv(res["path"] / "stats/mcnemar_models.csv", dtype=str)
    hidden = pairs[pairs["reported"] == "False"]
    assert len(hidden) > 0
    assert (hidden[["p_raw", "p_holm", "significant_adj_0.05"]] == "withheld").all().all()
    for fam in hidden.groupby(["outcome", "arm", "variant"]).groups:
        g = pairs.set_index(["outcome", "arm", "variant"]).loc[[fam]]
        shown = g[g["reported"] == "True"]
        assert shown["p_holm"].str.match(r"^[<>]").all()


def test_small_mcnemar_pair_counts_are_banded():
    pairs = pd.DataFrame(
        [
            {
                "outcome": "bsi",
                "arm": "A",
                "variant": "original",
                "model_a": "a",
                "model_b": "b",
                "n_pairs": 7,
                "a_right_b_wrong": 0,
                "a_wrong_b_right": 0,
                "p_raw": 1.0,
                "p_holm": 1.0,
                "family_size": 1,
                "_fam": 0,
            }
        ]
    )
    out = merge.shareable_pairs(pairs, pd.DataFrame())
    assert out.loc[0, "n_pairs"] == "<11"


def test_mcnemar_row_withheld_when_both_wrong_count_is_small():
    a = np.array([1] * 100 + [0] * 30 + [1] * 30 + [0] * 4, bool)  # 4 notes both wrong
    b = np.array([1] * 100 + [1] * 30 + [0] * 30 + [0] * 4, bool)
    c = concordant_counts(a, b)
    assert c == {"n_both_right": 100, "n_both_wrong": 4}
    pairs = pd.DataFrame(
        [
            {
                "outcome": "bsi",
                "arm": "A",
                "variant": "original",
                "model_a": "a",
                "model_b": "b",
                "n_pairs": 164,
                "a_right_b_wrong": 30,
                "a_wrong_b_right": 30,
                **c,
                "p_raw": 1.0,
                "p_holm": 1.0,
                "family_size": 1,
                "_fam": 0,
            }
        ]
    )
    out = merge.shareable_pairs(pairs, pd.DataFrame())
    assert not out.loc[0, "reported"] and out.loc[0, "p_raw"] == "withheld"
    assert "n_both_wrong" not in out.columns
