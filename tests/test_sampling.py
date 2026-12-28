"""The same seed gives the same test set, balanced per outcome, with each stay in one split."""

from __future__ import annotations

import pandas as pd

from sepsis_eval.cohort.sampling import make_test_set


def _cohort(n=400):
    rows = []
    for i in range(n):
        rows.append(
            {
                "item_id": f"s{i:04d}",
                "label_bsi": int(i % 5 == 0),
                "label_sepsis": int(i % 3 == 0),
                "label_septic_shock": int(i % 9 == 0),
                "label_death": int(i % 7 == 0),
            }
        )
    return pd.DataFrame(rows)


def test_same_seed_same_set():
    a = make_test_set(_cohort(), {"dev": 5, "test": 15}, 0.3, seed=11)
    b = make_test_set(
        _cohort().sample(frac=1, random_state=3), {"dev": 5, "test": 15}, 0.3, seed=11
    )
    pd.testing.assert_frame_equal(a, b)
    c = make_test_set(_cohort(), {"dev": 5, "test": 15}, 0.3, seed=12)
    assert not a.equals(c)


def test_balanced_per_outcome_and_split():
    ts = make_test_set(_cohort(), {"dev": 5, "test": 15}, 0.3, seed=11)
    counts = ts.groupby(["split", "outcome", "label"]).size()
    for (split, outcome), g in counts.groupby(level=[0, 1]):
        assert g.nunique() == 1  # positives == negatives


def test_each_stay_in_one_split():
    ts = make_test_set(_cohort(), {"dev": 5, "test": 15}, 0.3, seed=11)
    assert ts.groupby("item_id")["split"].nunique().max() == 1
