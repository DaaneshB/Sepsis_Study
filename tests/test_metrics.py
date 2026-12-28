"""Metrics against hand-computed values and scikit-learn. Blank answers count as wrong."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from sepsis_eval import metrics


def _df(y, pred, ps, pt=None, status=None):
    n = len(y)
    return pd.DataFrame(
        {
            "item_id": [f"f{i}" for i in range(n)],
            "label_true": y,
            "pred_label": pred,
            "prob_self": ps,
            "prob_token": pt if pt is not None else ps,
            "status": status or ["ok" if p is not None else "unparsed" for p in pred],
        }
    )


def test_auroc_and_auprc_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 1)  # ties on purpose
    assert metrics.auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert metrics.auprc(y, s) == pytest.approx(average_precision_score(y, s))


def test_hand_computed_confusion_and_f1():
    # truth 1 1 1 0 0 0 ; pred 1 1 0 1 0 0 -> tp2 fn1 fp1 tn2
    m = metrics.cell_metrics(
        _df([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0], [0.9, 0.8, 0.4, 0.6, 0.2, 0.1]), n_boot=0
    )
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["auroc_self"] == pytest.approx(8 / 9)


def test_blanks_count_as_wrong():
    # one positive and one negative left blank
    m = metrics.cell_metrics(
        _df([1, 1, 0, 0], [1, None, 0, None], [0.9, None, 0.1, None]), n_boot=0
    )
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["parse_rate"] == 0.5 and m["n_unparsed"] == 2
    assert not m["gate_passed"]
    # worst-case scores for blanks: positive blank scored 0, negative blank scored 1
    assert m["auroc_self"] == pytest.approx(roc_auc_score([1, 1, 0, 0], [0.9, 0, 0.1, 1]))
    assert m["auroc_self_answered"] == pytest.approx(1.0)


def test_exclude_policy_scores_answered_only():
    m = metrics.cell_metrics(
        _df([1, 1, 0, 0], [1, None, 0, None], [0.9, None, 0.1, None]),
        n_boot=0,
        blank_policy="exclude",
    )
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 0, 0, 1)


def test_calibration_brier_and_ece():
    cal = metrics.calibration([1, 0, 1, 0], [0.9, 0.1, 0.7, 0.3])
    assert cal["brier"] == pytest.approx((0.01 + 0.01 + 0.09 + 0.09) / 4)
    # bins 0.0-0.1 (0.1, obs 0), 0.2-0.3 (0.3, obs 0), 0.6-0.7 (0.7, obs 1), 0.8-0.9 (0.9, obs 1)
    assert cal["ece"] == pytest.approx((0.1 + 0.3 + 0.3 + 0.1) / 4)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 150)
    p = np.clip(y * 0.6 + rng.random(150) * 0.4, 0, 1)
    m = metrics.cell_metrics(_df(list(y), list((p > 0.5).astype(int)), list(p)), n_boot=200)
    assert m["f1_ci_low"] <= m["f1"] <= m["f1_ci_high"]
    assert m["auroc_self_ci_low"] <= m["auroc_self"] <= m["auroc_self_ci_high"]


def test_correct_vector_blank_is_wrong():
    v = metrics.correct_vector(_df([1, 0, 1], [1, 1, None], [0.9, 0.8, None]))
    assert v.tolist() == [1, 0, 0]


def test_f1_is_zero_when_nothing_is_right():
    m = metrics.label_metrics({"tp": 0, "fp": 2, "fn": 2, "tn": 5})
    assert m["f1"] == 0.0


def test_blank_worst_case_never_ties_real_scores():
    # blank positive next to a negative scored 0.0: worst case is AUROC 0.5 for that pair
    y, s = metrics.score_for_auc([1, 0, 1], [np.nan, 0.0, 0.9], "wrong")
    assert metrics.auroc(y, s) == pytest.approx(0.5)
    y, s = metrics.score_for_auc([0, 1, 0], [np.nan, 1.0, 0.1], "wrong")
    assert metrics.auroc(y, s) == pytest.approx(0.5)


def test_brier_counts_missing_probabilities_as_wrong():
    df = pd.DataFrame(
        {
            "label_true": [1, 1, 0, 0],
            "pred_label": [1, None, 0, 0],
            "prob_self": [0.9, None, 0.1, 0.1],
            "prob_token": [0.9, None, 0.1, 0.1],
            "status": ["ok", "unparsed", "ok", "ok"],
        }
    )
    m = metrics.cell_metrics(df, n_boot=0)
    assert m["brier_self"] == pytest.approx((0.01 + 1.0 + 0.01 + 0.01) / 4)


def test_evidence_flags_read_bigquery_nullable_booleans():
    df = pd.DataFrame(
        {
            "model_key": "m",
            "item_id": ["1", "2", "3", "4"],
            "label_true": [1, 0, 1, 0],
            "pred_label": [1, 0, np.nan, 0],
            "prob_self": 0.5,
            "prob_token": 0.5,
            "status": ["ok", "ok", "unparsed", "ok"],
            "evidence_found": pd.array([True, False, pd.NA, pd.NA], dtype="boolean"),
        }
    )
    m = metrics.cell_metrics(df, n_boot=0)
    assert (m["n_evidence_found"], m["n_evidence_missing"], m["n_no_evidence"]) == (1, 1, 1)
    assert list(metrics.evidence_flags(pd.Series(["True", "false", None, 1.0]))) == [
        True,
        False,
        pd.NA,
        True,
    ]
