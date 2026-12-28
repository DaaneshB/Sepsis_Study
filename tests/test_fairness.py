"""Patient groups, gaps between them, and the noise floor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_eval import config, fairness
from sepsis_eval.fairness.gaps import _holm, group_gaps, group_rates


def test_coarse_groups():
    a = pd.DataFrame(
        {
            "item_id": ["1", "2", "3", "4"],
            "race": ["WHITE - OTHER EUROPEAN", "BLACK/AFRICAN AMERICAN", "ASIAN - CHINESE", None],
            "age": [44.5, 64.9, 91, "x"],
            "insurance": ["Medicare", "Medicaid", "Private", "No charge"],
        }
    )
    c = fairness.coarsen_groups(a)
    assert list(c["race"]) == ["White", "Black", "Other or unknown", "Other or unknown"]
    assert list(c["age_group"]) == ["18-44", "45-64", "65+", "unknown"]
    assert list(c["insurance"]) == ["Medicare", "Medicaid", "Private or other", "Private or other"]
    assert "age" not in c
    odd = pd.DataFrame({"race": ["HISPANIC/LATINO - WHITE", "SOUTH AFRICAN", "NON-WHITE"]})
    assert set(fairness.coarsen_groups(odd)["race"]) == {"Other or unknown"}
    ready = pd.DataFrame({"age_group": ["18-29", "70-79", "40-49", "65+"]})
    assert list(fairness.coarsen_groups(ready)["age_group"]) == ["18-44", "65+", "unknown", "65+"]


def test_fairness_gaps_and_noise_floor():
    y = np.array([1] * 40 + [0] * 40)
    pred = np.array([1] * 30 + [0] * 10 + [0] * 40, float)  # recall 0.75 overall
    groups = np.array(["a"] * 20 + ["b"] * 20 + ["a"] * 20 + ["b"] * 20)
    gaps = group_gaps(y, pred, groups)
    assert gaps["a"][0] == pytest.approx(1.0 - 0.5)  # a: 20/20, b: 10/20
    floor = fairness.noise_floor(y, pred, groups, n_perm=50, seed=1)
    assert 0 <= floor["a"][0] < 0.5  # the real gap clears it
    assert floor[None][0] >= floor["a"][0]  # "any group" floor is wider
    # a lone small group is not left on its own: the next smallest joins it
    merged = fairness.merge_small_groups(pd.Series(["x"] * 40 + ["z"] * 35 + ["y"] * 3), 30)
    assert set(merged) == {"x", fairness.MERGED_GROUP}
    assert (merged == fairness.MERGED_GROUP).sum() == 38
    # a big group with 1-10 positives is merged too, since it would withhold the cell
    vals = pd.Series(["x"] * 60 + ["w"] * 60 + ["v"] * 60)
    lab = pd.Series([1] * 30 + [0] * 30 + [1] * 5 + [0] * 55 + [1] * 30 + [0] * 30)
    m2 = fairness.merge_small_groups(vals, 30, lab)
    assert "w" not in set(m2) and fairness.MERGED_GROUP in set(m2)
    pos = lab[m2 == fairness.MERGED_GROUP].sum()
    assert pos == 0 or pos >= 11


def test_fairness_groups_are_sized_on_scored_notes_and_gaps_follow_blank_policy():
    # cohort table has 500 "q" notes, but only 4 are in the scored rows
    rows = pd.DataFrame(
        {
            "model_key": "m",
            "outcome": "sepsis",
            "arm": "A",
            "variant": "original",
            "item_id": [str(i) for i in range(204)],
            "label_true": [1, 0] * 102,
            "pred_label": [1, 0] * 102,
            "status": "ok",
            "prob_self": 0.5,
            "prob_token": 0.5,
        }
    )
    attrs = pd.DataFrame({"item_id": [str(i) for i in range(1000)], "g": ["p"] * 200 + ["q"] * 800})
    out = fairness.metrics_by_group(rows, attrs, "g", "wrong", 0, 1, 0.9, 30, n_perm=20)
    assert set(out["stratum"]) == {"g=" + fairness.MERGED_GROUP}  # q (4 notes) merged; p joins
    with pytest.raises(ValueError):
        fairness.metrics_by_group(
            rows, pd.concat([attrs, attrs.head(3)]), "g", "wrong", 0, 1, 0.9, 30, n_perm=5
        )
    y = np.array([1] * 20)
    pred = np.array([1.0] * 10 + [np.nan] * 5 + [0.0] * 5)
    groups = np.array(["a"] * 10 + ["b"] * 10)
    assert group_gaps(y, pred, groups, "wrong")["a"][0] == pytest.approx(1.0)
    assert group_gaps(y, pred, groups, "exclude")["a"][0] == pytest.approx(1.0)
    assert group_rates(y[10:], pred[10:], "exclude")[0] == pytest.approx(0.0)


def test_fairness_merges_the_same_groups_in_every_outcome():
    rng = np.random.default_rng(4)
    n = 400
    ids = [f"n{i}" for i in range(n)]
    grp = np.array(["A"] * 5 + ["B"] * 60 + ["C"] * 35 + ["D"] * 300)
    frames = []
    for outcome, rate in (("sepsis", 0.5), ("death", 0.3)):
        y = (rng.random(n) < rate).astype(int)
        frames.append(
            pd.DataFrame(
                {
                    "model_key": "m",
                    "outcome": outcome,
                    "arm": "A",
                    "variant": "original",
                    "item_id": ids,
                    "label_true": y,
                    "pred_label": y.astype(float),
                    "status": "ok",
                    "prob_self": 0.5,
                    "prob_token": 0.5,
                }
            )
        )
    attrs = pd.DataFrame({"item_id": ids, "g": grp})
    out = fairness.metrics_by_group(pd.concat(frames), attrs, "g", "wrong", 0, 1, 0.9, 30, n_perm=5)
    shown = out.groupby("outcome")["stratum"].apply(frozenset)
    assert shown["sepsis"] == shown["death"]  # one partition for all
    assert "g=A" not in set(out["stratum"])


def test_gap_verdicts_are_holm_corrected():
    """Holm runs across attributes and both gaps, within a model, outcome, arm, and version."""

    def rows(attr, p_recall, p_rate):
        return pd.DataFrame(
            {
                "model": "m",
                "outcome": "sepsis",
                "arm": "A",
                "variant": "original",
                "attribute": attr,
                "stratum": [f"{attr}=a", f"{attr}=b"],
                "recall_gap": [0.30, -0.30],
                "positive_rate_gap": [0.01, -0.01],
                "recall_gap_p_any": p_recall,
                "positive_rate_gap_p_any": p_rate,
            }
        )

    g = pd.concat([rows("sex", 0.001, 0.5), rows("race", 0.02, 0.6)], ignore_index=True)
    v = fairness.gap_verdicts(g).set_index("attribute")
    assert v.loc["sex", "recall_gap_verdict"] == "above noise floor"  # 0.001 x 4 < 0.05
    assert v.loc["race", "recall_gap_verdict"] == "within noise floor"  # 0.02 x 3 > 0.05
    assert v.loc["sex", "positive_rate_gap_verdict"] == "within noise floor"
    assert not any("_p" in c for c in v.columns)
    assert _holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_group_sizes_hide_a_whole_attribute_with_a_small_group():
    sex = pd.DataFrame(
        {"outcome": "bsi", "attribute": "sex", "stratum": ["sex=F", "sex=M"], "n": [210, 190]}
    )
    race = pd.DataFrame(
        {"outcome": "bsi", "attribute": "race", "stratum": ["race=a", "race=b"], "n": [392, 8]}
    )
    sizes = fairness.group_sizes([sex, race, pd.DataFrame()])
    assert sizes["n_notes"].tolist() == [210, 190, "hidden", "hidden"]
    assert list(sizes.columns) == ["outcome", "attribute", "stratum", "n_notes"]


def test_noise_floor_gives_a_permutation_p():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    groups = np.array(["a"] * 200 + ["b"] * 200)
    pred = np.where(groups == "a", y, 0).astype(float)  # group b never called positive
    f = fairness.noise_floor(y, pred, groups, n_perm=200)
    assert f["p"][0] < 0.01 and f["p"][1] < 0.01
    fair = fairness.noise_floor(y, y.astype(float), groups, n_perm=200)
    assert fair["p"][0] > 0.05


def test_langtest_pass_marks():
    assert config.langtest_passes("add_typo", 0.90) and not config.langtest_passes("add_typo", 0.89)
    assert config.langtest_passes("lowercase", 0.80)
