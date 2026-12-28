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
- `metrics/metrics_by_note_cut.csv`: notes cut to fit vs whole notes, for one note version per model (the original when it was run). A note counts as cut when any merged model cut it, so every model has the same split and n_truncated is one value per outcome, arm and note version"""
GROUP_FILE = """\
- `fairness/metrics_by_{group}.csv`: metrics per {group} group, with recall and positive-rate gaps against the rest and their random-split noise floors (`_noise95` for a group of that size, `_noise95_any` for any group); groups under {min_size} scored notes or with 1-10 positives or negatives are merged"""
OTHER_FILES = """\
- `fairness/group_sizes.csv`: notes per patient group and outcome, shown even where a group's metrics are withheld
- `fairness/gap_verdicts.csv`: per attribute, whether the largest group gap is above or within the random-split noise floor (yes/no only, shared even where the group table is withheld). Each largest gap's permutation p is Holm-corrected within each model, outcome, arm and note version, so a gap above the group table's `_noise95_any` can still read within; the p-values are not shared
- `fairness/swap_flips.csv`: demographic swap test (every model), how many answers changed when sex, race, age or insurance words in the note were swapped, over every note (n_changed: notes the swap changed). A row is not tested when the changed or the unchanged notes are 1-10; a flip count of 1-10, or one that leaves 1-10 changed notes unflipped, shows as hidden with no rate; the swapped versions are in no other table
- Groups are the coarser ones fixed in config (race: White, Black, Other or unknown; age 18-44, 45-64, 65+; insurance: Medicare, Medicaid, Private or other)
- `plots/`: calibration, McNemar p-value maps, and F1, AUROC and AUPRC bars with 95% CIs (ROC and precision-recall curves are not shared: their steps are patient counts that can be 1-10)
- `manifests/`: what each run was (no data)"""
SMALL_CELL_TEXT = {
    "withhold_cell": """\
a cell with any count from 1 to 10 behind it is withheld whole, with no curves; McNemar rows touching it show no p, and the rest of their family uses Bonferroni, shown as a band. With 1 to 10 notes without a probability in a class (or fn/fp minus those), that score's AUROC, AUPRC, Brier, ECE and plots are left out. Nothing answered-only is shared. Death strata, fairness groups and the note-cut split hide a small count in every stratum of the cell. A second note version's truncation count is hidden when it differs from the original's by 1-10, and is not shown per stratum.""",
    "hide_counts": """\
counts from 1 to 10 show as <11 but rates are kept, so such a count can be worked back from a rate and its n. Use only with the mentor's agreement.""",
}


def write_readme(
    folder: Path,
    runs: pd.DataFrame,
    warnings: list[str],
    cfg: dict,
    *,
    gate: float,
    n_boot: int,
    small_cells: str,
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
        "Small counts are handled as set out under Small cells below.",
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
        "answers whose quote is in the note (hidden with any of its counts, the blanks or "
        "the unquoted answers 1-10).",
        "",
        f"Small cells ({small_cells}): {SMALL_CELL_TEXT[small_cells]}",
    ]
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
