"""The Markdown tables in the results folder."""

from __future__ import annotations

import numpy as np
import pandas as pd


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
        + f"Cells with a parse rate under {gate:.0%} are marked not validated.",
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
        f"{r['parse_rate']:.1%}",
    ]
    return "| " + " | ".join(cells) + " |"


def _model_name(r: dict) -> str:
    return r["model"] if r["gate_passed"] else r["model"] + " (not validated)"


def mcnemar_markdown(pairs: pd.DataFrame, arms: pd.DataFrame) -> str:
    """The McNemar tests between models, then between arms."""
    lines = [
        "# McNemar tests",
        "",
        "Exact McNemar on paired correct/incorrect answers (blank = incorrect). "
        "Holm correction within each family.",
        "",
    ]
    if not pairs.empty:
        for (outcome, arm, variant), g in pairs.groupby(["outcome", "arm", "variant"], sort=False):
            lines += [
                f"## Models compared · {outcome} · Arm {arm}{_version(variant)}",
                "",
                "| Model A | Model B | A right, B wrong | A wrong, B right | p | p (Holm) |",
                "|---|---|---|---|---|---|",
            ]
            lines += [f"| {r.model_a} | {r.model_b} | {_test_cells(r)} |" for r in g.itertuples()]
            lines.append("")
    if not arms.empty:
        for (outcome, variant), g in arms.groupby(["outcome", "variant"], sort=False):
            lines += [
                f"## Arm A vs Arm B · {outcome}{_version(variant)}",
                "",
                "| Model | A right, B wrong | A wrong, B right | p | p (Holm) |",
                "|---|---|---|---|---|",
            ]
            lines += [f"| {r.model} | {_test_cells(r)} |" for r in g.itertuples()]
            lines.append("")
    return "\n".join(lines)


def _test_cells(r) -> str:
    return f"{r.a_right_b_wrong} | {r.a_wrong_b_right} | {r.p_raw:.3g} | {r.p_holm:.3g}"


def _fmt(v, ci_lo=None, ci_hi=None) -> str:
    """Three decimals, with the confidence interval when there is one."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:.3f}"
    if ci_lo is not None and pd.notna(ci_lo) and pd.notna(ci_hi):
        s += f" ({ci_lo:.2f}–{ci_hi:.2f})"
    return s
