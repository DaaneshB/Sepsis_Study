"""Try to work a hidden count back from a whole results folder."""

from __future__ import annotations

import pandas as pd

from sepsis_eval import merge
from sepsis_eval.demo import FakeModel, make_fake_tasks
from sepsis_eval.storage import LocalStore

from .helpers import folder_with_small_counts, quiet, run_models


def _scan_counts(folder):
    """Every value from 1 to 10 in any count column of any CSV."""
    bad = []
    count_cols = set(merge.EXPORT_COUNTS) | {
        "a_right_b_wrong",
        "a_wrong_b_right",
        "expected",
        "answered",
        "errors_pending",
    }
    for csv in folder.rglob("*.csv"):
        df = pd.read_csv(csv, dtype=str)
        for c in count_cols & set(df.columns):
            for v in df[c].dropna():
                if v.isdigit() and 1 <= int(v) <= 10:
                    bad.append((csv.name, c, v))
        assert not {"n_prob_self", "n_prob_token"} & set(df.columns)
    return bad


def _int(v):
    return int(v) if isinstance(v, str) and v.isdigit() else None


def test_small_cells_cannot_be_worked_back(tmp_path):
    tasks, attrs = make_fake_tasks(36, seed=4)  # small on purpose
    store = LocalStore(tmp_path / "runs")
    run_models(store, ["qwen2.5-7b", "mistral-7b"], tasks)
    res = merge.merge(
        store, store.list_runs(), tmp_path / "out", item_attributes=attrs, n_boot=20, log=quiet
    )
    out = res["path"]
    assert _scan_counts(out) == []
    for name in ("metrics_by_model.csv", "metrics_death_by_sepsis.csv"):
        m = pd.read_csv(out / "metrics" / name, dtype=str)
        for _, r in m.iterrows():
            vals = {c: _int(r[c]) for c in ("n", "n_pos", "n_neg", "tp", "fp", "fn", "tn")}
            if r["reported"] == "False":
                assert all(vals[c] is None for c in ("n_pos", "n_neg", "tp", "fp", "fn", "tn"))
                assert pd.isna(r["recall"]) and pd.isna(r["f1"]) and pd.isna(r["auroc_self"])
                continue
            # differences of shown counts never land on 1-10
            for a, b in (
                ("n", "n_neg"),
                ("n", "n_pos"),
                ("n_pos", "tp"),
                ("n_neg", "fp"),
                ("n_pos", "fn"),
                ("n_neg", "tn"),
            ):
                if vals[a] is not None and vals[b] is not None:
                    assert not 1 <= vals[a] - vals[b] <= 10, (name, a, b, vals)
    d = pd.read_csv(out / "metrics/metrics_death_by_sepsis.csv", dtype=str)
    for _, g in d.groupby(["model", "arm"]):
        assert g["reported"].nunique() == 1  # strata withheld together
    for p in (out / "manifests").glob("*.json"):
        text = p.read_text()
        assert '"counts"' not in text and "expected_key_list" not in text
    for csv in ("mcnemar_models.csv", "mcnemar_arms.csv"):
        pairs = pd.read_csv(out / "stats" / csv, dtype=str)
        assert not [c for c in pairs.columns if c.startswith("accuracy")]
        hidden = pairs["reported"] == "False"
        for c in ("a_right_b_wrong", "a_wrong_b_right", "p_raw", "p_holm", "significant_adj_0.05"):
            assert (pairs.loc[hidden, c] == "withheld").all()
    runs = pd.read_csv(out / "runs.csv")
    assert not {"answered", "errors_pending", "expected"} & set(runs.columns)


def test_scores_are_hidden_when_a_class_has_few_blanks(tmp_path):
    res, rows = folder_with_small_counts(
        tmp_path, 1600, 11, {"qwen2.5-7b": (0.15, 0.004), "mistral-7b": (0.2, 0.05)}
    )
    m = pd.read_csv(res["path"] / "metrics/metrics_by_model.csv")
    checked = 0
    for r in m.itertuples():
        g = _answers(rows, r)
        blanks = g[g["status"] != "ok"]
        few = [1 <= int((blanks["label_true"] == label).sum()) <= 10 for label in (1, 0)]
        if any(few):
            checked += 1
            assert not r.calibration_plot and pd.isna(r.auroc_token) and pd.isna(r.auroc_self)
    assert checked > 0
    assert not list(res["path"].glob("plots/roc_*")) + list(res["path"].glob("plots/pr_*"))


def _answers(rows, cell):
    """The scored answers behind one row of the metrics table."""
    return rows[
        (rows["model_key"] == cell.model)
        & (rows["outcome"] == cell.outcome)
        & (rows["arm"] == cell.arm)
    ]


class _NoProbFake(FakeModel):
    """Some answers parse but carry no probability and no 0/1 label token."""

    def generate(self, prompt, max_new_tokens, want_label_prob=False, answer_prefix=""):
        g = super().generate(prompt, max_new_tokens, want_label_prob, answer_prefix)
        if "Question:" in prompt and self._rng(prompt + "np").random() < 0.03:
            lab = "true" if '"label": 1' in g.text else "false"
            return type(g)('{"label": ' + lab + "}", g.n_input_tokens, 4, g.seconds, None)
        return g


def test_answers_without_a_probability_count_as_missing(tmp_path):
    tasks, attrs = make_fake_tasks(400, seed=12)
    store = LocalStore(tmp_path / "runs")
    run_models(
        store, ["qwen2.5-7b", "mistral-7b"], tasks, lambda s: _NoProbFake(s, malformed_rate=0.0)
    )
    res = merge.merge(
        store, store.list_runs(), tmp_path / "out", item_attributes=attrs, n_boot=0, log=quiet
    )
    _, rows = merge.validate(store, store.list_runs())
    m = res["metrics"]
    checked = 0
    for r in m[m["reported"]].itertuples():
        g = _answers(rows, r)
        missing = pd.to_numeric(g["prob_token"], errors="coerce").isna() | (g["status"] != "ok")
        y = g["label_true"].astype(int)
        if any(1 <= int((missing & (y == label)).sum()) <= 10 for label in (1, 0)):
            checked += 1
            assert pd.isna(r.auroc_token) and pd.isna(r.auprc_token) and pd.isna(r.brier_token)
    assert checked > 0
