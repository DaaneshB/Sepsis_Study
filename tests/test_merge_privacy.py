"""Counts of 1 to 10 are hidden, along with every number that would give one back."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_eval import merge, metrics


def _coarse_cell(noprob=(30, 4, 3, 40), counts=(80, 20, 30, 270), blanks=(0, 0)):
    """One cell whose self-reported probabilities are only 0.9 or 0.1.

    noprob: notes without a probability inside tp, fn, fp, and tn.
    blanks: unreadable answers among the positives and the negatives.
    """
    tp, fn, fp, tn = counts
    y = np.r_[np.ones(tp + fn), np.zeros(fp + tn)].astype(int)
    pred = np.r_[np.ones(tp), np.zeros(fn), np.ones(fp), np.zeros(tn)].astype(float)
    ps = np.where(pred == 1, 0.9, 0.1)
    starts = (0, tp, tp + fn, tp + fn + fp)
    for st, k in zip(starts, noprob):
        ps[st : st + k] = np.nan
    status = np.array(["ok"] * len(y), dtype=object)
    bp, bn = blanks  # unreadable answers count as wrong
    status[tp : tp + bp] = "unparsed"  # inside fn
    status[tp + fn : tp + fn + bn] = "unparsed"  # inside fp
    pred[status == "unparsed"] = np.nan
    ps[status == "unparsed"] = np.nan
    df = pd.DataFrame(
        {
            "label_true": y,
            "pred_label": pred,
            "prob_self": ps,
            "prob_token": np.linspace(0.01, 0.99, len(y)),
            "status": status,
        }
    )
    return dict(
        model="qwen2.5-7b",
        outcome="bsi",
        arm="A",
        variant="original",
        **metrics.cell_metrics(df, n_boot=0),
    )


def test_cell_with_a_small_count_is_withheld_whole():
    df = pd.DataFrame(
        {
            "model": ["m1", "m2"],
            "outcome": ["bsi", "bsi"],
            "arm": ["A", "A"],
            "variant": ["original"] * 2,
            "tp": [95, 40],
            "fn": [5, 12],
            "fp": [50, 20],
            "tn": [60, 70],
            "n_unparsed": [0, 4],
            "n": [210, 142],
            "n_pos": [100, 52],
            "n_neg": [110, 90],
            "recall": [0.95, 0.77],
            "recall_ci_low": [0.9, 0.6],
            "recall_ci_high": [0.99, 0.85],
            "parse_rate": [1.0, 0.97],
            "auroc_self": [0.9, 0.8],
        }
    )
    out = merge.shareable(df, "metrics")
    assert not out.loc[0, "reported"]
    assert (out.loc[0, ["tp", "fn", "fp", "tn", "n_pos", "n_neg"]] == merge.WITHHELD).all()
    assert out.loc[0, ["recall", "recall_ci_low", "auroc_self", "parse_rate"]].isna().all()
    assert out.loc[1, "reported"] and out.loc[1, "recall"] == 0.77
    assert out.loc[1, "n_unparsed"] == "<11" and pd.isna(out.loc[1, "parse_rate"])
    lenient = merge.shareable(df, "metrics", policy="hide_counts")
    assert lenient.loc[0, "fn"] == "<11" and lenient.loc[0, "recall"] == 0.95


def test_parse_gate_is_decided_from_public_values():
    base = dict(
        model="m",
        outcome="bsi",
        arm="A",
        variant="original",
        tp=20,
        fp=20,
        fn=20,
        tn=20,
        n_pos=40,
        n_neg=40,
        n=80,
        parse_rate=0.9,
        gate_passed=False,
        n_unparsed=8,
        n_unparsed_pos=0,
        n_unparsed_neg=0,
    )
    small = merge.shareable(pd.DataFrame([base]), "metrics")
    assert small.loc[0, "gate_passed"] == "hidden"  # 8 of 80 would fail; can't say
    big = merge.shareable(
        pd.DataFrame([dict(base, n=400, tn=340, n_neg=360, gate_passed=True)]), "metrics"
    )
    assert big.loc[0, "gate_passed"] == True  # noqa: E712  10 of 400 passes anyway
    assert "parse gate status hidden" in merge.headline_markdown(small, 0.9)


def test_self_score_hidden_when_no_probability_split_is_small():
    out = merge.shareable(pd.DataFrame([_coarse_cell()]), "metrics").iloc[0]
    assert out["reported"]  # the cell itself is fine
    for c in ("auroc_self", "auprc_self", "brier_self", "ece_self"):
        assert pd.isna(out[c]), c  # 4 of 20 fn had no probability
    assert not out["calibration_plot"]
    clean = merge.shareable(pd.DataFrame([_coarse_cell(noprob=(0, 0, 0, 0))]), "metrics")
    assert clean.loc[0, "brier_self"] == clean.loc[0, "brier_self"]  # shown when nothing small
    assert clean.loc[0, "calibration_plot"]


def test_token_score_hidden_when_its_split_is_small():
    row = _coarse_cell(noprob=(0, 0, 0, 0))
    row["n_fn_noprob_token"], row["n_fn_withprob_token"] = 3, 17
    out = merge.shareable(pd.DataFrame([row]), "metrics").iloc[0]
    assert pd.isna(out["auroc_token"]) and pd.isna(out["brier_token"])
    assert out["auroc_self"] == out["auroc_self"]  # the other score still shows


def test_strata_gate_never_claims_a_pass_for_the_partner_stratum():
    base = dict(
        model="m", outcome="death", arm="A", variant="original", gate_passed=False, parse_rate=0.82
    )
    d = pd.DataFrame(
        [
            dict(
                base,
                stratum="with sepsis",
                n=200,
                n_pos=60,
                n_neg=140,
                tp=40,
                fp=20,
                fn=20,
                tn=120,
                n_unparsed=5,
                n_unparsed_pos=0,
                n_unparsed_neg=0,
                gate_passed=True,
            ),
            dict(
                base,
                stratum="without sepsis",
                n=220,
                n_pos=50,
                n_neg=170,
                tp=25,
                fp=30,
                fn=25,
                tn=140,
                n_unparsed=40,
                n_unparsed_pos=20,
                n_unparsed_neg=20,
            ),
        ]
    )
    out = merge.shareable(d, "strata")
    assert out.loc[1, "gate_passed"] == "hidden"  # 40 of 220 blanks fails the gate


def test_exclude_policy_withholds_cells_with_few_blanks():
    row = dict(
        model="m",
        outcome="bsi",
        arm="A",
        variant="original",
        blank_policy="exclude",
        n=400,
        n_pos=104,
        n_neg=296,
        tp=80,
        fn=20,
        fp=30,
        tn=266,
        n_unparsed=8,
        n_unparsed_pos=4,
        n_unparsed_neg=4,
        recall=0.8,
        gate_passed=True,
    )
    out = merge.shareable(pd.DataFrame([row]), "metrics").iloc[0]
    assert not out["reported"] and out["tp"] == "withheld"  # 104 - 80 - 20 = 4 blanks
    wrong = merge.shareable(pd.DataFrame([dict(row, blank_policy="wrong")]), "metrics")
    assert wrong.loc[0, "reported"]


def test_headline_wording_follows_the_blank_setting():
    df = merge.shareable(pd.DataFrame([_coarse_cell(noprob=(0, 0, 0, 0))]), "metrics")
    assert "left out of every metric" in merge.headline_markdown(df, 0.9, "exclude")
    assert "confidently wrong" in merge.headline_markdown(df, 0.9, "wrong")


def test_evidence_found_rate_is_shared_only_when_both_counts_are_safe():
    base = _coarse_cell(noprob=(0, 0, 0, 0))
    ok = merge.shareable(
        pd.DataFrame(
            [dict(base, n_evidence_found=300, n_evidence_missing=40, evidence_found_rate=300 / 340)]
        ),
        "metrics",
    )
    assert ok.loc[0, "evidence_found_rate"] == pytest.approx(round(300 / 340, 3))
    small = merge.shareable(
        pd.DataFrame(
            [dict(base, n_evidence_found=330, n_evidence_missing=7, evidence_found_rate=330 / 337)]
        ),
        "metrics",
    )
    assert pd.isna(small.loc[0, "evidence_found_rate"])
    assert "n_evidence_missing" not in small.columns


def test_evidence_rate_hidden_when_blanks_or_unquoted_answers_are_small():
    base = _coarse_cell(noprob=(0, 0, 0, 0))
    for extra in ({"n_unparsed": 4}, {"n_no_evidence": 6}):
        row = dict(
            base,
            n_evidence_found=200,
            n_evidence_missing=40,
            evidence_found_rate=200 / 240,
            **extra,
        )
        out = merge.shareable(pd.DataFrame([row]), "metrics")
        assert pd.isna(out.loc[0, "evidence_found_rate"]), extra
        assert "n_no_evidence" not in out.columns


def test_truncation_counts_are_shown_for_one_note_version_only():
    rows = []
    for variant, cut in (("original", 120), ("no_outcome_sections", 114), ("other", 90)):
        rows.append(
            {"model": "m", "outcome": "death", "arm": "A", "variant": variant, "n_truncated": cut}
        )
    marked = merge.mark_truncation_hiding(pd.DataFrame(rows))
    # only the reference version's count: a second one shown when the difference is 0 or
    # 11+ would let a hidden reference count be read back
    assert list(marked["hide_n_truncated"]) == [False, True, True]
    strata = merge.mark_truncation_hiding(pd.DataFrame(rows))
    assert list(strata["hide_n_truncated"]) == [False, True, True]
    ans = pd.DataFrame(
        {
            "model_key": ["m", "m", "k"],
            "outcome": "death",
            "arm": "A",
            "variant": ["original", "no_outcome_sections", "no_outcome_sections"],
        }
    )
    assert list(merge.reference_variants(ans, "model_key")) == [True, False, True]


def test_whole_note_and_parsed_counts_are_not_given_away_by_n():
    base = _coarse_cell(noprob=(0, 0, 0, 0))
    out = merge.shareable(pd.DataFrame([dict(base, n_truncated=393, n_whole=7)]), "metrics")
    assert out.loc[0, "n_truncated"] == "hidden"  # 400 - 393 would give 7 back
    assert "n_whole" not in out.columns and "n_parsed" not in out.columns
    ok = merge.shareable(pd.DataFrame([dict(base, n_truncated=300, n_whole=100)]), "metrics")
    assert ok.loc[0, "n_truncated"] == 300
    few = merge.shareable(pd.DataFrame([dict(base, n_unparsed=394, n_parsed=6)]), "metrics")
    assert few.loc[0, "n_unparsed"] == "hidden" and pd.isna(few.loc[0, "parse_rate"])
    assert few.loc[0, "gate_passed"] is False  # 6 of 400 parsed surely fails
    head = merge.headline_markdown(few, 0.9)
    assert "not validated" in head and "under 11 parsed" in head
    own = merge.shareable(pd.DataFrame([dict(base, n_unparsed=6, n_parsed=394)]), "metrics")
    assert own.loc[0, "n_unparsed"] == "<11"


def test_death_strata_cannot_be_subtracted_from_the_death_cell():
    base = dict(
        model="qwen2.5-7b",
        outcome="death",
        arm="B",
        variant="original",
        gate_passed=True,
        parse_rate=0.9,
        auroc_token_answered=0.8,
    )
    whole = pd.DataFrame(
        [
            dict(
                base,
                n=400,
                n_pos=90,
                n_neg=310,
                tp=64,
                fp=40,
                fn=26,
                tn=270,
                n_unparsed=27,
                n_unparsed_pos=12,
                n_unparsed_neg=15,
                n_truncated=30,
            )
        ]
    )
    strata = pd.DataFrame(
        [
            dict(
                base,
                stratum="with sepsis",
                n=180,
                n_pos=60,
                n_neg=120,
                tp=45,
                fp=20,
                fn=15,
                tn=100,
                n_unparsed=7,
                n_unparsed_pos=3,
                n_unparsed_neg=4,
                n_truncated=6,
            ),
            dict(
                base,
                stratum="without sepsis",
                n=220,
                n_pos=30,
                n_neg=190,
                tp=19,
                fp=20,
                fn=11,
                tn=170,
                n_unparsed=20,
                n_unparsed_pos=9,
                n_unparsed_neg=11,
                n_truncated=24,
            ),
        ]
    )
    m = merge.shareable(whole, "metrics")
    d = merge.shareable(strata, "strata")
    assert m.loc[0, "n_unparsed"] == 27 and m.loc[0, "n_truncated"] == 30
    for col in ("n_unparsed", "n_truncated"):  # 27 - 20 and 30 - 24 must not show
        assert (d[col] == "hidden").all(), col  # same marker on both strata
    assert d["parse_rate"].isna().all()
    # the gate flag must not say which stratum holds the small count: both strata are
    # judged against the cell's 27 blanks, which neither 18 nor 22 allowed blanks clears
    assert list(d["gate_passed"]) == ["hidden", "hidden"]
    big = strata.assign(n=[1800, 2200])
    assert list(merge.shareable(big, "strata")["gate_passed"]) == [True, True]
