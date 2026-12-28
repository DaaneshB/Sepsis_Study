"""All metrics for one cell: one model, outcome, arm, and note version.

Two probabilities are scored: the model's own 0-100 number ("self"), and the probability it
put on the label digit ("token"). Some counts are returned only so that the merge can decide
what to hide. They are never shared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import confusion, label_metrics, ratio
from .probabilities import auprc, auroc, calibration, fill_missing, score_for_auc

# A cell with a lower share of readable answers is marked not validated.
PARSE_GATE = 0.90


def evidence_flags(col: pd.Series) -> pd.Series:
    """The evidence_found column as pandas "boolean", with <NA> for no quote.

    BigQuery, the local store, and CSV files each return these values in a different form.
    """

    def one(v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return pd.NA
        if isinstance(v, str):
            return {"true": True, "1": True, "false": False, "0": False}.get(
                v.strip().lower(), pd.NA
            )
        return bool(v)

    return pd.Series([one(v) for v in col.astype("object")], index=col.index, dtype="boolean")


def answer_arrays(df: pd.DataFrame):
    """(label, answer, self probability, token probability, was it readable) as arrays."""
    y = df["label_true"].astype(int).to_numpy()
    pred = pd.to_numeric(df["pred_label"], errors="coerce").to_numpy(dtype=float)
    ps = pd.to_numeric(df["prob_self"], errors="coerce").to_numpy(dtype=float)
    pt = pd.to_numeric(df["prob_token"], errors="coerce").to_numpy(dtype=float)
    parsed = (df["status"] == "ok").to_numpy()
    pred = np.where(parsed, pred, np.nan)
    ps = np.where(parsed, ps, np.nan)
    pt = np.where(parsed, pt, np.nan)
    return y, pred, ps, pt, parsed


def cell_metrics(
    df: pd.DataFrame,
    blank_policy: str = "wrong",
    n_boot: int = 1000,
    seed: int = 42,
    gate: float = PARSE_GATE,
) -> dict:
    """All metrics for one cell. `df` has one row per note."""
    y, pred, ps, pt, parsed = answer_arrays(df)
    n = len(y)
    out = {
        "n": n,
        "n_pos": int(y.sum()),
        "n_neg": int(n - y.sum()),
        "parse_rate": float(parsed.mean()) if n else float("nan"),
        "n_unparsed": int((~parsed).sum()),
        "n_unparsed_pos": int((~parsed & (y == 1)).sum()),
        "n_unparsed_neg": int((~parsed & (y == 0)).sum()),
    }
    counted = parsed if blank_policy == "exclude" else np.ones(n, bool)
    c = confusion(y[counted], pred[counted])
    out.update(c)
    out["blank_policy"] = blank_policy
    out.update(label_metrics(c))
    # Which of tp, fp, fn, and tn each note is in.
    answer = np.where(np.isnan(pred), 1 - y, pred).astype(int)
    masks = {
        "tp": counted & (answer == 1) & (y == 1),
        "fp": counted & (answer == 1) & (y == 0),
        "fn": counted & (answer == 0) & (y == 1),
        "tn": counted & (answer == 0) & (y == 0),
    }
    for name, prob in (("self", ps), ("token", pt)):
        out.update(_probability_metrics(name, y, prob, masks, blank_policy))
    if "evidence_found" in df:
        out.update(_evidence_metrics(df["evidence_found"], parsed))
    if "note_truncated" in df:
        out["n_truncated"] = int(df["note_truncated"].fillna(False).astype(bool).sum())
        out["n_whole"] = n - out["n_truncated"]
    out["n_parsed"] = int(parsed.sum())
    out["gate_passed"] = bool(n) and out["parse_rate"] >= gate
    if n_boot:
        out.update(bootstrap_cis(y, pred, ps, pt, parsed, blank_policy, n_boot, seed))
    return out


def _probability_metrics(name: str, y, prob, masks: dict, blank_policy: str) -> dict:
    out = {}
    ys, ss = score_for_auc(y, prob, blank_policy)
    out[f"auroc_{name}"] = auroc(ys, ss)
    out[f"auprc_{name}"] = auprc(ys, ss)
    answered = ~np.isnan(prob)
    out[f"auroc_{name}_answered"] = auroc(y[answered], prob[answered])
    cal = calibration(y, fill_missing(y, prob) if blank_policy != "exclude" else prob)
    out[f"brier_{name}"] = cal["brier"]
    out[f"ece_{name}"] = cal["ece"]
    out[f"n_prob_{name}"] = int(answered.sum())
    out[f"n_noprob_{name}_pos"] = int((~answered & (y == 1)).sum())
    out[f"n_noprob_{name}_neg"] = int((~answered & (y == 0)).sum())
    # Models often use only a few probability values, such as 90 and 10. AUROC, AUPRC, Brier,
    # and ECE together can then be solved for these counts, so the merge checks each one.
    for cell, mask in masks.items():
        out[f"n_{cell}_noprob_{name}"] = int((mask & ~answered).sum())
        out[f"n_{cell}_withprob_{name}"] = int((mask & answered).sum())
    return out


def _evidence_metrics(column: pd.Series, parsed) -> dict:
    flags = evidence_flags(column)
    found = flags.fillna(False).to_numpy(bool) & parsed
    missing = (~flags).fillna(False).to_numpy(bool) & parsed
    n_found, n_missing = int(found.sum()), int(missing.sum())
    return {
        "n_evidence_found": n_found,
        "n_evidence_missing": n_missing,
        "n_no_evidence": int(parsed.sum() - n_found - n_missing),
        "evidence_found_rate": ratio(n_found, n_found + n_missing),
    }


def bootstrap_cis(y, pred, ps, pt, parsed, blank_policy, n_boot, seed) -> dict:
    """95% bootstrap confidence intervals: notes are drawn again with replacement."""
    rng = np.random.default_rng(seed)
    n = len(y)
    names = [
        "f1",
        "recall",
        "precision",
        "specificity",
        "kappa",
        "auroc_self",
        "auroc_token",
        "auprc_self",
        "auprc_token",
    ]
    draws = {k: [] for k in names}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yy, pp = y[i], pred[i]
        if blank_policy == "exclude":
            keep = parsed[i]
            c = confusion(yy[keep], pp[keep])
        else:
            c = confusion(yy, pp)
        lm = label_metrics(c)
        for k in ("f1", "recall", "precision", "specificity", "kappa"):
            draws[k].append(lm[k])
        for name, prob in (("self", ps[i]), ("token", pt[i])):
            ys, ss = score_for_auc(yy, prob, blank_policy)
            draws[f"auroc_{name}"].append(auroc(ys, ss))
            draws[f"auprc_{name}"].append(auprc(ys, ss))
    out = {}
    for k, v in draws.items():
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
        out[f"{k}_ci_low"], out[f"{k}_ci_high"] = float(lo), float(hi)
    return out


def correct_vector(df: pd.DataFrame) -> pd.Series:
    """1 for a right answer and 0 for a wrong or blank one, by item_id."""
    pred = pd.to_numeric(df["pred_label"], errors="coerce")
    ok = (df["status"] == "ok") & (pred == df["label_true"].astype(int))
    return pd.Series(ok.astype(int).to_numpy(), index=df["item_id"].astype(str).to_numpy())
