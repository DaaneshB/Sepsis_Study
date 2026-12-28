"""Gaps between one patient group and everyone else, and how large a chance gap can be.

recall gap: recall in the group minus recall in the rest (equal opportunity).
positive-rate gap: share answered "yes" in the group minus the share in the rest (demographic
parity).

The noise floor is the gap that random groups of the same sizes produce. A smaller gap cannot
be told apart from chance. The gaps follow Zhou, Di Eugenio, and Cheng.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import confusion, holm_adjusted, label_metrics

GAPS = ("recall_gap", "positive_rate_gap")
VERDICT_FAMILY = ["model", "outcome", "arm", "variant"]


def group_rates(
    y: np.ndarray, pred: np.ndarray, blank_policy: str = "wrong"
) -> tuple[float, float]:
    """Recall and positive rate, with blanks handled as in the rest of the run."""
    if blank_policy == "exclude":
        keep = ~np.isnan(pred)
        y, pred = y[keep], pred[keep]
    c = confusion(y, pred)
    m = label_metrics(c)
    return m["recall"], m["positive_rate"]


def group_gaps(y, pred, groups, blank_policy: str = "wrong") -> dict:
    """{group: (recall gap, positive-rate gap)} against everyone else."""
    out = {}
    for g in pd.unique(groups):
        inside = groups == g
        r_in, p_in = group_rates(y[inside], pred[inside], blank_policy)
        r_out, p_out = group_rates(y[~inside], pred[~inside], blank_policy)
        out[g] = (r_in - r_out, p_in - p_out)
    return out


def noise_floor(
    y, pred, groups, n_perm: int = 200, seed: int = 42, blank_policy: str = "wrong"
) -> dict:
    """The gaps that chance alone produces, from shuffling the groups `n_perm` times.

    Returns a dictionary with one (recall, positive rate) pair per key:
    - each group: the 95th percentile of the gap for a random group of that size;
    - None: the 95th percentile of the largest gap across all groups;
    - "p": the permutation p-value of the largest real gap. It feeds `gap_verdicts` and is never
      shared.
    """
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    names = list(pd.unique(groups))
    if len(names) < 2:
        return {g: (float("nan"), float("nan")) for g in [*names, None, "p"]}
    per = {g: ([], []) for g in names}
    best_r, best_p = [], []
    for _ in range(n_perm):
        gaps = group_gaps(y, pred, rng.permutation(groups), blank_policy)
        for g, (r, p) in gaps.items():
            per[g][0].append(abs(r))
            per[g][1].append(abs(p))
        r = [abs(v[0]) for v in gaps.values() if v[0] == v[0]]
        p = [abs(v[1]) for v in gaps.values() if v[1] == v[1]]
        best_r.append(max(r) if r else np.nan)
        best_p.append(max(p) if p else np.nan)

    def pct(v):
        v = np.asarray(v, float)
        return float(np.nanpercentile(v, 95)) if np.isfinite(v).any() else float("nan")

    def p_value(observed, shuffled):
        v = np.asarray(shuffled, float)
        v = v[np.isfinite(v)]
        if observed != observed or not len(v):
            return float("nan")
        return float((1 + (v >= observed - 1e-12).sum()) / (1 + len(v)))

    real = group_gaps(y, pred, groups, blank_policy)
    obs_r = max((abs(v[0]) for v in real.values() if v[0] == v[0]), default=float("nan"))
    obs_p = max((abs(v[1]) for v in real.values() if v[1] == v[1]), default=float("nan"))
    out = {g: (pct(r), pct(p)) for g, (r, p) in per.items()}
    out[None] = (pct(best_r), pct(best_p))
    out["p"] = (p_value(obs_r, best_r), p_value(obs_p, best_p))
    return out


def gap_verdicts(groups: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Is the largest gap for each attribute more than chance? Yes or no only.

    One row per model, outcome, arm, note version, and attribute. The p-values are Holm-corrected
    across the attributes and both gaps. The answer is shared even where the group table is
    withheld, because it gives no count away.
    """
    if groups is None or groups.empty:
        return pd.DataFrame()
    rows = []
    keys = VERDICT_FAMILY + ["attribute"]
    for k, g in groups.groupby(keys, sort=False):
        row = dict(zip(keys, k))
        for gap in GAPS:
            ok = (
                len(g) >= 2
                and g[gap].abs().notna().any()
                and f"{gap}_p_any" in g
                and g[f"{gap}_p_any"].notna().any()
            )
            row[f"_{gap}_p"] = float(g[f"{gap}_p_any"].dropna().iloc[0]) if ok else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    for _, fam in out.groupby(VERDICT_FAMILY, sort=False):
        cells = [
            (i, gap)
            for i in fam.index
            for gap in GAPS
            if out.at[i, f"_{gap}_p"] == out.at[i, f"_{gap}_p"]
        ]
        adj = _holm([out.at[i, f"_{gap}_p"] for i, gap in cells])
        for (i, gap), a in zip(cells, adj):
            out.at[i, f"{gap}_verdict"] = "above noise floor" if a < alpha else "within noise floor"
    for gap in GAPS:
        col = f"{gap}_verdict"
        out[col] = out[col].fillna("not tested") if col in out else "not tested"
    out["note"] = "Holm-corrected within each model, outcome, arm and note version"
    return out.drop(columns=[c for c in out.columns if c.startswith("_")])


def _holm(ps: list[float]) -> list[float]:
    adjusted = holm_adjusted(dict(enumerate(ps)))
    return [adjusted[i] for i in range(len(ps))]
