"""The README that each results folder carries."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LOOK_ONLY_NOTE = (
    "FOR A LOOK ONLY. Do not copy this folder to docs/results, GitHub or anyone else.\n"
    "Each results folder passes the small-cell rule on its own, but two folders on the same "
    "notes can be subtracted (a partial merge minus the complete one gives the labels of "
    "the notes still missing; different model or outcome lists cut notes or merge groups "
    "differently). Only one folder per test set is shared: the final merge with every "
    "model, outcome and arm, from complete runs.\n"
)


FILES = """\
- `tables/headline.md`: F1, recall, precision, AUROC (token and self), AUPRC, Brier, parse rate per outcome and arm
- `tables/mcnemar.md`: pairwise model tests and Arm A vs B tests
- `metrics/metrics_by_model.csv`: every metric with 95% CIs
- `metrics/metrics_death_by_sepsis.csv`: death with vs without sepsis
- `stats/mcnemar_models.csv`, `stats/mcnemar_arms.csv`
- `metrics/metrics_by_note_cut.csv`: notes cut to fit vs whole notes. Each model has its own tokenizer, so each cuts its own notes"""
GROUP_FILE = """\
- `fairness/metrics_by_{group}.csv`: metrics per {group} group, with recall and positive-rate gaps against the rest and their random-split noise floors (`_noise95` for a group of that size, `_noise95_any` for any group); groups under {min_size} scored notes are merged"""
OTHER_FILES = """\
- `fairness/group_sizes.csv`: notes per patient group and outcome
- `fairness/gap_verdicts.csv`: per attribute, whether the largest group gap is above or within the random-split noise floor. Each largest gap's permutation p is Holm-corrected within each model, outcome, arm and note version, so a gap above the group table's `_noise95_any` can still read within
- `fairness/swap_flips.csv`: demographic swap test (every model), how many answers changed when sex, race, age or insurance words in the note were swapped, over every note (n_changed: notes the swap changed). The swapped versions are in no other table
- Groups are the coarser ones fixed in config (race: White, Black, Other or unknown; ethnicity: Hispanic or Latino against everyone else, read from MIMIC's race field, so those patients are also in the race group Other or unknown; age 18-44, 45-64, 65+; insurance: Medicare, Medicaid, Private or other)
- `plots/`: calibration, McNemar p-value maps, and F1, AUROC and AUPRC bars with 95% CIs
- `manifests/`: what each run was (no data)"""


def write_readme(
    folder: Path,
    runs: pd.DataFrame,
    warnings: list[str],
    cfg: dict,
    *,
    gate: float,
    n_boot: int,
    prevalence: dict | None,
    groups: tuple,
    min_group_size: int,
    not_final: list[str],
) -> None:
    """Say what the folder was made from, what each file is, and why it is not final, if so.

    cfg: the settings that every run shares.
    """
    lines = [f"# Combined results · {cfg.get('data_source')} data · {cfg.get('split')} split", ""]
    if not_final:
        first, second = LOOK_ONLY_NOTE.splitlines()[:2]
        lines += [f"**{first}** Why: {'; '.join(not_final)}. {second}", ""]
    lines += [
        f"Made {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from {len(runs)} runs. "
        "Totals and rates only; no note text, model output or item ids. "
        "Counts are exact, small ones included.",
        "",
        "## Settings shared by every run",
        "",
        f"- Test set: {cfg.get('test_set_version')} (id {cfg.get('test_set_id')}), "
        f"cohort {cfg.get('cohort_version')}",
        f"- Prompt: {cfg.get('prompt_version')} (template hash {cfg.get('prompt_hash')})",
        f"- Note cap: {cfg.get('max_input_tokens')} tokens, cut by '{cfg.get('truncation')}'",
        f"- Blank answers: {cfg.get('blank_policy', 'wrong')}; parse-rate gate {gate:.0%}; "
        f"{n_boot} bootstrap resamples",
        "- Multiple comparisons: Holm within each family (model pairs per outcome and arm; "
        "Arm A vs B per outcome)",
        "",
        "## Runs",
        "",
        "| Model | Run id | Revision | Commit | Complete |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.model} | {r.run_id} | {r.revision or 'UNPINNED'} | {r.git_sha} "
        f"{'(dirty)' if r.git_dirty else ''} | {'yes' if r.complete else 'NO'} |"
        for r in runs.itertuples()
    ]
    lines += ["", "## Warnings", ""] + ([f"- {w}" for w in warnings] or ["- none"])
    lines += [
        "",
        "## Files",
        "",
        FILES,
        *[GROUP_FILE.format(group=g, min_size=min_group_size) for g in groups],
        OTHER_FILES,
    ]
    rates = (
        ", ".join(f"{k} {v:.3f}" for k, v in sorted(prevalence.items()))
        if prevalence
        else "not computed (no cohort rates given)"
    )
    lines += [
        "",
        f"PPV and NPV at prevalence: {rates}. Death has none, because half of its notes in each "
        "class have a sepsis code, far more than in the cohort: read the overall death scores as "
        "scores for that mix, and use the table with vs without sepsis. evidence_found_rate: share of quoted "
        "answers whose quote is in the note.",
    ]
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
