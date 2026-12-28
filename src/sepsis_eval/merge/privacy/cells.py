"""Hide small counts in the metric tables.

A cell is one model, outcome, arm, and note version. It is reported only if every count behind
it is 0 or at least 11. Otherwise the whole cell is withheld: a rate next to a count gives the
hidden count back, because recall times positives is the number found.

When a cell is split into groups, the groups add up to the cell. So a small count in one group
hides that count in every group.

Policy "withhold_cell" applies these rules. "hide_counts" keeps the rates, so a hidden count
can be worked out from them. It is for tests only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...config import MIN_CELL
from ...metrics import PARSE_GATE
from ...small_cells import is_small

SMALL_CELL_POLICIES = ("withhold_cell", "hide_counts")
WITHHELD = "withheld"
HIDDEN = "hidden"
UNDER_11 = f"<{MIN_CELL}"
CELL_KEYS = ("model", "outcome", "arm", "variant")
CELL_COUNTS = ("tp", "fp", "fn", "tn", "n_pos", "n_neg")
EXPORT_COUNTS = ("n", "n_pos", "n_neg", "tp", "fp", "fn", "tn", "n_unparsed", "n_truncated")
# Used only to decide what to hide.
DROP_FROM_EXPORT = (
    "n_prob_self",
    "n_prob_token",
    "n_unparsed_pos",
    "n_unparsed_neg",
    "n_noprob_self_pos",
    "n_noprob_self_neg",
    "n_noprob_token_pos",
    "n_noprob_token_neg",
    "n_evidence_found",
    "n_evidence_missing",
    "n_no_evidence",
    "hide_n_truncated",
    "n_whole",
    "n_parsed",
    *[
        f"n_{c}_{w}_{s}"
        for c in ("tp", "fp", "fn", "tn")
        for w in ("noprob", "withprob")
        for s in ("self", "token")
    ],
)


# Next to the scores that include blanks, these would give the number of blanks per class.
ANSWERED_ONLY = ("auroc_self_answered", "auroc_token_answered")
ALL_METRIC_COLUMNS = (
    "precision",
    "recall",
    "specificity",
    "npv",
    "balanced_accuracy",
    "kappa",
    "ppv_at_prevalence",
    "npv_at_prevalence",
    "f1",
    "accuracy",
    "parse_rate",
    "evidence_found_rate",
    "positive_rate",
    "recall_gap",
    "positive_rate_gap",
    "recall_gap_noise95",
    "positive_rate_gap_noise95",
    "recall_gap_noise95_any",
    "positive_rate_gap_noise95_any",
    "auroc_self",
    "auroc_token",
    "auprc_self",
    "auprc_token",
    "auroc_self_answered",
    "auroc_token_answered",
    "brier_self",
    "brier_token",
    "ece_self",
    "ece_token",
)


def reportable(
    df: pd.DataFrame, strata_col: str | None = None, policy: str = "withhold_cell"
) -> pd.Series:
    """True for each row whose counts are all 0 or at least 11."""
    cols = CELL_COUNTS if policy == "withhold_cell" else ("n_pos", "n_neg")
    ok = ~_any_small(df, cols)
    if "blank_policy" in df and {"n_unparsed_pos", "n_unparsed_neg"} <= set(df.columns):
        # Under "exclude", n_pos - tp - fn is the number of blank positives.
        exclude = df["blank_policy"] == "exclude"
        ok &= ~(exclude & _any_small(df, ("n_unparsed_pos", "n_unparsed_neg")))
    if strata_col and strata_col in df and len(df):
        ok = ok.groupby(_cell_keys(df)).transform("all")
    return ok


def shareable_metrics(
    df: pd.DataFrame,
    strata_col: str | None = None,
    policy: str = "withhold_cell",
    gate: float = PARSE_GATE,
) -> pd.DataFrame:
    """The metrics table with small counts hidden.

    strata_col: the column that splits each cell into groups, if the table has one.
    """
    if df.empty:
        return df
    table = _CellTable(df.reset_index(drop=True), strata_col, policy)
    table.withhold_cells()
    blanks_small = table.hide_blanks(gate)
    scores_hidden = table.hide_scores()
    table.hide_evidence_rate()
    table.out["calibration_plot"] = (table.ok & ~scores_hidden["self"]).to_numpy()
    table.hide_truncation()
    table.out["reported"] = table.ok.to_numpy()
    table.add_note(blanks_small, scores_hidden["self"] | scores_hidden["token"])
    return table.out


class _CellTable:
    """A table while its small counts are being hidden: `raw` keeps the true values."""

    def __init__(self, raw: pd.DataFrame, strata_col: str | None, policy: str):
        self.raw = raw
        self.policy = policy
        self.strata = strata_col
        self.split = bool(strata_col) and strata_col in raw
        self.ok = reportable(raw, strata_col, policy)
        self.out = raw.drop(
            columns=[
                c for c in raw.columns if c in DROP_FROM_EXPORT or _is_metric(c, ANSWERED_ONLY)
            ]
        )

    def small(self, *cols) -> pd.Series:
        """Reported rows where any of these counts is 1 to 10, in any group of the cell."""
        hit = _any_small(self.raw, cols)
        if self.split and len(self.raw):
            hit = hit.groupby(_cell_keys(self.raw)).transform("any")
        return self.ok & hit

    def mark(self, col: str, rows: pd.Series) -> None:
        """Hide a count. "<11" only where the count itself is small.

        "hidden" covers a count whose complement is small, and every group of a split cell,
        so the marker does not say which group is small.
        """
        self.out[col] = self.out[col].astype(object)
        if self.split:
            self.out.loc[rows, col] = HIDDEN
            return
        own = self.raw[col].apply(is_small)
        self.out.loc[rows & own, col] = UNDER_11
        self.out.loc[rows & ~own, col] = HIDDEN

    def withhold_cells(self) -> None:
        out, raw, ok = self.out, self.raw, self.ok
        metric_cols = [c for c in out.columns if _is_metric(c, ALL_METRIC_COLUMNS)]
        for c in metric_cols:
            out[c] = out[c].astype(float).round(3)
        for c in [c for c in EXPORT_COUNTS if c in out and c != "n"]:
            out[c] = out[c].astype(object)
            out.loc[~ok, c] = WITHHELD
        out.loc[~ok, metric_cols] = np.nan
        if "n" in out:
            out["n"] = out["n"].astype(object)
            if self.strata:
                out.loc[~ok, "n"] = WITHHELD
            out.loc[raw["n"].apply(is_small) & (out["n"] != WITHHELD), "n"] = UNDER_11
        if self.policy == "hide_counts":
            for c in [c for c in CELL_COUNTS if c in raw]:
                out.loc[ok & raw[c].apply(is_small), c] = UNDER_11

    def hide_blanks(self, gate: float) -> pd.Series:
        """Hide the number of blanks, or of readable answers, when either is small."""
        rows = self.small("n_unparsed", "n_parsed")
        self.mark("n_unparsed", rows)
        self.out.loc[rows, "parse_rate"] = np.nan
        if "gate_passed" in self.out:
            self._hide_gate(rows, gate)
        return rows

    def _hide_gate(self, rows: pd.Series, gate: float) -> None:
        """Show the parse gate only where the visible values already settle it."""
        out, raw = self.out, self.raw
        out["gate_passed"] = out["gate_passed"].astype(object)
        n = pd.to_numeric(raw["n"], errors="coerce")
        if self.split:
            # Judge every group against the cell's total, so that the flag does not say
            # which group holds the small count.
            total = raw["n_unparsed"].groupby(_cell_keys(raw)).transform("sum")
            passes = np.maximum(total.astype(float), MIN_CELL - 1) <= (1 - gate) * n
        else:
            passes = raw["n_unparsed"].apply(is_small) & ((MIN_CELL - 1) <= (1 - gate) * n)
        out.loc[rows & passes, "gate_passed"] = True
        out.loc[rows & ~passes, "gate_passed"] = HIDDEN
        if not self.split and "n_parsed" in raw:
            fails = raw["n_parsed"].apply(is_small) & ((MIN_CELL - 1) < gate * n)
            out.loc[rows & fails, "gate_passed"] = False
        out.loc[~self.ok, "gate_passed"] = WITHHELD

    def hide_scores(self) -> dict[str, pd.Series]:
        """Hide a score's AUROC, AUPRC, Brier, and ECE when they could be solved for a count.

        Models often use only a few probability values, so these four numbers together can give
        back how many notes in each class had no probability.
        """
        hidden = {}
        for name in ("self", "token"):
            hidden[name] = self.small(
                "n_unparsed",
                "n_unparsed_pos",
                "n_unparsed_neg",
                f"n_noprob_{name}_pos",
                f"n_noprob_{name}_neg",
                *[
                    f"n_{c}_{w}_{name}"
                    for c in ("tp", "fp", "fn", "tn")
                    for w in ("noprob", "withprob")
                ],
            )
            scores = [f"{m}_{name}" for m in ("auroc", "auprc", "brier", "ece")]
            cols = [c for c in self.out.columns if _is_metric(c, scores)]
            self.out.loc[hidden[name], cols] = np.nan
        return hidden

    def hide_evidence_rate(self) -> None:
        if "evidence_found_rate" in self.out:
            rows = self.small(
                "n_evidence_found", "n_evidence_missing", "n_unparsed", "n_no_evidence"
            )
            self.out.loc[rows, "evidence_found_rate"] = np.nan

    def hide_truncation(self) -> None:
        """Hide the number of cut notes when it, or the number of whole notes, is small."""
        if "n_truncated" not in self.raw:
            return
        self.mark("n_truncated", self.small("n_truncated", "n_whole"))
        if "hide_n_truncated" in self.raw:  # set by tables.mark_truncation_hiding
            other_version = self.raw["hide_n_truncated"].fillna(False).astype(bool)
            self.out.loc[other_version & self.ok, "n_truncated"] = HIDDEN

    def add_note(self, blanks_small: pd.Series, scores_hidden: pd.Series) -> None:
        """Say in words what was hidden in each row, and why."""
        score_note = (
            "a count of blanks, missing probabilities or answered errors in a class "
            "is between 1 and 10: that score's AUROC, AUPRC, Brier, ECE and plots "
            "left out"
        )
        self.out["small_cell_note"] = np.select(
            [~self.ok, scores_hidden & blanks_small, scores_hidden, blanks_small],
            [
                "withheld: a count behind this cell is between 1 and 10",
                score_note + "; blank count and parse rate hidden",
                score_note,
                "blank or parsed answers (or another stratum's) between 1 and 10: blank count "
                "and parse rate hidden",
            ],
            default="",
        )


def _any_small(df: pd.DataFrame, cols) -> pd.Series:
    hit = pd.Series(False, index=df.index)
    for c in cols:
        if c in df:
            hit |= df[c].apply(is_small)
    return hit


def _cell_keys(df: pd.DataFrame) -> list[pd.Series]:
    return [df[k] for k in CELL_KEYS if k in df]


def _is_metric(col: str, names) -> bool:
    """True for a metric column or one of its confidence limits."""
    return any(col == m or col.startswith(m + "_ci_") for m in names)
