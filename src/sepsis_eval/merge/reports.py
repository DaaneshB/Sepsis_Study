"""The Markdown tables in the results folder."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MIN_CELL
from .privacy import WITHHELD


def headline_markdown(metrics: pd.DataFrame, gate: float, blank_policy: str = "wrong") -> str:
    """The main results: one table per outcome, arm, and note version."""
    blanks = (
        "Blank answers count as wrong, and a missing probability counts as confidently "
        "wrong in Brier and calibration. "
        if blank_policy != "exclude"
        else "Blank answers and missing probabilities are left out of every metric. "
    )
    lines = [
        "# Headline results",
        "",
        "F1 and AUROC with 95% bootstrap CIs. AUROC (token) uses the probability of the "
        "label token; AUROC (self) uses the model's own 0-100 probability. "
        + blanks
        + f"Cells with a parse rate under {gate:.0%} are marked not validated. "
        "A cell with any count from 1 to 10 behind it is withheld.",
        "",
    ]
    for (outcome, arm, variant), g in metrics.groupby(["outcome", "arm", "variant"], sort=False):
        arm_name = "Arm A (full note)" if arm == "A" else "Arm B (model summary)"
        lines += [
            f"## {outcome} · {arm_name}{_version(variant)}",
            "",
            "| Model | F1 | Recall | Precision | AUROC (token) | AUROC (self) | "
            "AUPRC (token) | Brier (self) | Parse rate |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        lines += [_headline_row(r) for r in g.to_dict("records")]
        lines.append("")
    return "\n".join(lines)


def _version(variant: str) -> str:
    return "" if variant == "original" else f" · {variant}"


def _headline_row(r: dict) -> str:
    def with_ci(name: str) -> str:
        return _fmt(r.get(name), r.get(f"{name}_ci_low"), r.get(f"{name}_ci_high"))

    scores = [with_ci(m) for m in ("f1", "recall", "precision", "auroc_token", "auroc_self")]
    cells = [
        _model_name(r),
        *scores,
        _fmt(r.get("auprc_token")),
        _fmt(r.get("brier_self")),
        _parse_rate(r),
    ]
    return "| " + " | ".join(cells) + " |"


def _model_name(r: dict) -> str:
    gate = r.get("gate_passed")
    passed = gate == "True" or (not isinstance(gate, str) and pd.notna(gate) and bool(gate))
    if not r.get("reported", True) or passed:
        return r["model"]
    if gate == "hidden":
        return r["model"] + " (parse gate status hidden)"
    return r["model"] + " (not validated)"


def _parse_rate(r: dict) -> str:
    rate = r.get("parse_rate")
    if not r.get("reported", True):
        return WITHHELD
    if isinstance(rate, float) and pd.notna(rate):
        return f"{rate:.1%}"
    if r.get("n_unparsed") == f"<{MIN_CELL}":
        return f"under {MIN_CELL} blanks"
    if r.get("gate_passed") in (False, "False"):
        return f"under {MIN_CELL} parsed"
    return "hidden"


def mcnemar_markdown(pairs: pd.DataFrame, arms: pd.DataFrame) -> str:
    """The McNemar tests between models, then between arms."""
    lines = [
        "# McNemar tests",
        "",
        "Exact McNemar on paired correct/incorrect answers (blank = incorrect). "
        "Holm correction within each family. A row is withheld (counts and p hidden) "
        "when a discordant count is 1-10 or either side's cell is withheld; the other "
        "rows of that family then use Bonferroni instead of Holm, shown as a band "
        "(column p_adjust in the CSV). Accuracies are in tables/headline.md.",
        "",
    ]
    if not pairs.empty:
        for (outcome, arm, variant), g in pairs.groupby(["outcome", "arm", "variant"], sort=False):
            lines += [
                f"## Models compared · {outcome} · Arm {arm}{_version(variant)}",
                "",
                "| Model A | Model B | A right, B wrong | A wrong, B right | p | p (adj.) | adj. |",
                "|---|---|---|---|---|---|---|",
            ]
            lines += [f"| {r.model_a} | {r.model_b} | {_test_cells(r)} |" for r in g.itertuples()]
            lines.append("")
    if not arms.empty:
        for (outcome, variant), g in arms.groupby(["outcome", "variant"], sort=False):
            lines += [
                f"## Arm A vs Arm B · {outcome}{_version(variant)}",
                "",
                "| Model | A right, B wrong | A wrong, B right | p | p (adj.) | adj. |",
                "|---|---|---|---|---|---|",
            ]
            lines += [f"| {r.model} | {_test_cells(r)} |" for r in g.itertuples()]
            lines.append("")
    return "\n".join(lines)


def _test_cells(r) -> str:
    return (
        f"{r.a_right_b_wrong} | {r.a_wrong_b_right} | {_p(r.p_raw)} | {_p(r.p_holm)} | "
        f"{getattr(r, 'p_adjust', 'holm')}"
    )


def _p(v) -> str:
    return v if isinstance(v, str) else f"{v:.3g}"


def _fmt(v, ci_lo=None, ci_hi=None) -> str:
    """Three decimals, with the confidence interval when there is one."""
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:.3f}"
    if ci_lo is not None and pd.notna(ci_lo) and pd.notna(ci_hi):
        s += f" ({ci_lo:.2f}–{ci_hi:.2f})"
    return s
