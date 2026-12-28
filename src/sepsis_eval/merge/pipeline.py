"""Run the whole merge: check the runs, score them, hide small counts, write the folder."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .. import fairness
from ..config import (
    FAIRNESS_GROUP_COLUMNS,
    FAIRNESS_MIN_GROUP_SIZE,
    MODELS,
    OUTCOMES,
    STUDY_VARIANTS,
    SUMMARY_OUTCOME,
    SWAP_VARIANTS,
)
from ..metrics import PARSE_GATE
from ..notes import swaps
from ..storage import RunStore
from .figures import write_figures
from .flips import shareable_flips, swap_flips
from .folder_readme import LOOK_ONLY_NOTE, write_readme
from .ledger import answers_hash, fingerprint
from .paired_tests import mcnemar_arms, mcnemar_models
from .privacy import SMALL_CELL_POLICIES, assert_no_row_data, shareable, shareable_manifest
from .reports import headline_markdown, mcnemar_markdown
from .tables import (
    add_prevalence_metrics,
    common_items,
    death_by_sepsis,
    mark_truncation_hiding,
    metrics_table,
    reference_variants,
    shared_cut_flag,
)
from .validation import ValidationReport, validate


@dataclass
class MergeSettings:
    """The choices that change a results folder."""

    blank_policy: str
    n_boot: int
    seed: int
    gate: float
    small_cells: str
    min_group_size: int
    group_columns: tuple[str, ...]
    prevalence: dict | None

    def scoring(self) -> tuple:
        """The arguments that every scoring function takes, in order."""
        return self.blank_policy, self.n_boot, self.seed, self.gate


@dataclass
class Tables:
    """Every table of a merge, with small counts already hidden."""

    metrics: pd.DataFrame
    death: pd.DataFrame
    note_cut: pd.DataFrame
    groups: dict[str, pd.DataFrame]
    group_sizes: pd.DataFrame
    verdicts: pd.DataFrame
    flips: pd.DataFrame
    pairs: pd.DataFrame
    arms: pd.DataFrame
    runs: pd.DataFrame = field(default_factory=pd.DataFrame)

    def files(self) -> dict[str, pd.DataFrame]:
        return {
            "metrics/metrics_by_model.csv": self.metrics,
            "metrics/metrics_death_by_sepsis.csv": self.death,
            "metrics/metrics_by_note_cut.csv": self.note_cut,
            **{f"fairness/metrics_by_{c}.csv": df for c, df in self.groups.items()},
            "fairness/group_sizes.csv": self.group_sizes,
            "fairness/gap_verdicts.csv": self.verdicts,
            "fairness/swap_flips.csv": self.flips,
            "stats/mcnemar_models.csv": self.pairs,
            "stats/mcnemar_arms.csv": self.arms,
            "runs.csv": self.runs,
        }


def merge(
    store: RunStore,
    run_ids: list[str],
    out_root: str | Path,
    item_attributes: pd.DataFrame | None = None,
    allow_partial: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
    gate: float = PARSE_GATE,
    make_plots: bool = True,
    small_cells: str = "withhold_cell",
    prevalence: dict | None = None,
    group_columns: tuple[str, ...] | None = None,
    min_group_size: int = FAIRNESS_MIN_GROUP_SIZE,
    log=print,
) -> dict:
    """Combine finished runs into one results folder. Returns its path and tables.

    item_attributes: per-stay sepsis label and patient groups.
    allow_partial: merge unfinished runs for a private look.
    prevalence: each outcome's rate in the whole cohort, for PPV and NPV.
    """
    if small_cells not in SMALL_CELL_POLICIES:
        raise ValueError(f"small_cells must be one of {SMALL_CELL_POLICIES}")
    report, rows = validate(store, run_ids, allow_partial=allow_partial)
    report.show(log)
    if not report.ok:
        raise ValueError("validation failed; nothing was merged (see the errors above)")
    manifests = store.manifests(run_ids)
    shared_config = next(iter(manifests.values()))["config"]
    attributes = fairness.coarsen_groups(item_attributes)
    if group_columns is None:
        known = set(attributes.columns) if attributes is not None else set()
        group_columns = tuple(c for c in FAIRNESS_GROUP_COLUMNS if c in known)
    settings = MergeSettings(
        shared_config.get("blank_policy", "wrong"),
        n_boot,
        seed,
        gate,
        small_cells,
        min_group_size,
        tuple(group_columns),
        prevalence,
    )

    answers, swapped = _answers_to_score(rows, report)
    tables = _make_tables(answers, swapped, attributes, manifests, report, settings, log)
    not_final = _why_not_final(answers, tables, manifests, report, settings)
    folder_print = fingerprint(
        manifests,
        attributes,
        prevalence=prevalence,
        gate=gate,
        n_boot=n_boot,
        seed=seed,
        small_cells=small_cells,
        answers=answers_hash(rows),
        min_group_size=min_group_size,
        group_columns=settings.group_columns,
    )

    folder = _new_folder(out_root, shared_config)
    _write_tables(folder, tables, settings)
    _write_records(folder, manifests, report, folder_print)
    if make_plots:
        write_figures(
            answers, tables.metrics, tables.pairs, folder / "plots", settings.blank_policy
        )
    write_readme(
        folder,
        tables.runs,
        report.warnings,
        shared_config,
        gate=gate,
        n_boot=n_boot,
        small_cells=small_cells,
        prevalence=prevalence,
        groups=tuple(tables.groups),
        min_group_size=min_group_size,
        not_final=not_final,
    )
    if not_final:
        (folder / "FOR_A_LOOK_ONLY.txt").write_text(LOOK_ONLY_NOTE, encoding="utf-8")
    log(f"Merged {len(run_ids)} runs into {folder}")
    return {
        "path": folder,
        "metrics": tables.metrics,
        "death_by_sepsis": tables.death,
        "fairness": tables.groups,
        "by_note_cut": tables.note_cut,
        "mcnemar_models": tables.pairs,
        "mcnemar_arms": tables.arms,
        "validation": report,
        "final": not not_final,
        "fingerprint": folder_print,
        "group_sizes": tables.group_sizes,
        "gap_verdicts": tables.verdicts,
        "swap_flips": tables.flips,
    }


def _answers_to_score(
    rows: pd.DataFrame, report: ValidationReport
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(answers to score, answers on swapped notes). Only the swap test uses the second."""
    answers = rows[rows["outcome"] != SUMMARY_OUTCOME].copy()
    answers["item_id"] = answers["item_id"].astype(str)
    is_swap = answers["variant"].isin(SWAP_VARIANTS)
    swapped, answers = answers[is_swap].copy(), answers[~is_swap].copy()
    answers, dropped = common_items(answers, partial=not _all_complete(report))
    if answers.empty:
        raise ValueError(
            "no note was answered for every model, outcome, arm and note version; "
            "nothing was merged (finish the runs, or merge fewer of them)"
        )
    swapped = swapped[swapped["item_id"].isin(set(answers["item_id"]))]
    if dropped:
        report.warnings.append(
            "partial merge: every table uses only the notes that every run "
            "answered for every outcome and arm"
        )
    # A fixed order, so bootstrap intervals do not depend on the order of the stored rows.
    answers = shared_cut_flag(answers).sort_values(
        ["model_key", "outcome", "arm", "variant", "item_id"], kind="mergesort"
    )
    return answers.reset_index(drop=True), swapped


def _all_complete(report: ValidationReport) -> bool:
    return bool(report.runs["complete"].all())


def _make_tables(
    answers: pd.DataFrame,
    swapped: pd.DataFrame,
    attributes: pd.DataFrame | None,
    manifests: dict,
    report: ValidationReport,
    settings: MergeSettings,
    log,
) -> Tables:
    """Score the answers, then hide every small count."""
    scoring = settings.scoring()
    metrics = metrics_table(answers, *scoring)
    if settings.prevalence:
        metrics = add_prevalence_metrics(metrics, settings.prevalence)
    metrics = mark_truncation_hiding(metrics)
    death = mark_truncation_hiding(death_by_sepsis(answers, attributes, *scoring))
    groups = {
        c: mark_truncation_hiding(
            fairness.metrics_by_group(answers, attributes, c, *scoring, settings.min_group_size)
        )
        for c in settings.group_columns
    }
    # One note version only. The notes that a shorter version cuts are a subset of the
    # original's, so two versions side by side would differ by a small count.
    one_version = answers[reference_variants(answers, "model_key")]
    note_cut = fairness.metrics_by_row_flag(
        one_version, "note_truncated", {True: "note cut to fit", False: "whole note"}, *scoring
    )
    verdicts = fairness.gap_verdicts(
        pd.concat(list(groups.values()), ignore_index=True) if groups else pd.DataFrame()
    )

    def share(df: pd.DataFrame, kind: str) -> pd.DataFrame:
        return shareable(df, kind, metrics, policy=settings.small_cells, gate=settings.gate)

    return Tables(
        metrics=share(metrics, "metrics"),
        death=share(death, "strata"),
        note_cut=share(note_cut, "strata"),
        groups={
            c: share(df.drop(columns=list(fairness.P_COLUMNS), errors="ignore"), "strata")
            for c, df in groups.items()
        },
        group_sizes=fairness.group_sizes(list(groups.values())),
        verdicts=verdicts,
        flips=_flip_table(answers, swapped, manifests, report, log),
        pairs=share(mcnemar_models(answers), "pairs"),
        arms=share(mcnemar_arms(answers), "pairs"),
        runs=_run_table(report),
    )


def _flip_table(
    answers: pd.DataFrame, swapped: pd.DataFrame, manifests: dict, report: ValidationReport, log
) -> pd.DataFrame:
    asked = {
        m.get("config", {}).get("model_key"): set(m.get("config", {}).get("variants") or ())
        & set(SWAP_VARIANTS)
        for m in manifests.values()
    }
    finished = set(report.runs.loc[report.runs["complete"].astype(bool), "model"])
    if not {model for model, versions in asked.items() if versions} <= finished:
        message = "a swap run is unfinished: its swap-test rows are left out"
        report.warnings.append(message)
        log(f"  warning {message}")
    both = pd.concat([answers, swapped], ignore_index=True)
    return shareable_flips(swap_flips(both, asked, finished))


def _run_table(report: ValidationReport) -> pd.DataFrame:
    """The runs without answer counts, and with dates in place of clock times."""
    runs = report.runs.drop(columns=["answered", "errors_pending", "expected"])
    for c in ("first_started", "last_ended"):
        runs[c] = runs[c].map(lambda v: str(v)[:10] if v else v)
    return runs


def _why_not_final(
    answers: pd.DataFrame,
    tables: Tables,
    manifests: dict,
    report: ValidationReport,
    settings: MergeSettings,
) -> list[str]:
    """Every reason this folder must not be shared. An empty list means it is final."""
    why = []
    if not _all_complete(report):
        why.append("some runs are unfinished")
    for what, have, want in (
        ("model", set(answers["model_key"]), set(MODELS)),
        ("outcome", set(answers["outcome"]), set(OUTCOMES)),
        ("arm", set(answers["arm"]), {"A", "B"}),
    ):
        if not want <= have:
            why.append(f"not every {what} is in it ({', '.join(sorted(want - have))} missing)")
    if any(swaps.stale_rules(m) for m in manifests.values()):
        why.append(
            "a run's swap answers come from older swap rules (run that model "
            "again: only the swap notes whose text changed are asked)"
        )
    if any(
        set(m.get("config", {}).get("variants") or ["original"]) != set(STUDY_VARIANTS)
        for m in manifests.values()
    ):
        why.append("not every run used every note version and swap in config.STUDY_VARIANTS")
    if settings.small_cells != "withhold_cell":
        why.append(f"small cells handled by '{settings.small_cells}', not withhold_cell")
    if "death" in set(answers["outcome"]) and tables.death.empty:
        why.append("no death-by-sepsis strata (no label_sepsis in the attributes)")
    if not all(_is_pinned(v) for v in report.runs["revision"]):
        why.append("a model revision is not pinned")
    if report.runs["git_dirty"].fillna(False).astype(bool).any():
        why.append("a run used code with uncommitted changes")
    if settings.min_group_size != FAIRNESS_MIN_GROUP_SIZE or set(settings.group_columns) != set(
        FAIRNESS_GROUP_COLUMNS
    ):
        why.append(
            "fairness groups differ from the committed settings "
            f"(config: {', '.join(FAIRNESS_GROUP_COLUMNS)}; at least "
            f"{FAIRNESS_MIN_GROUP_SIZE} notes)"
        )
    return why


def _is_pinned(revision) -> bool:
    return isinstance(revision, str) and bool(revision.strip()) and "FILL" not in revision


def _new_folder(out_root: str | Path, cfg: dict) -> Path:
    """A new, empty results folder. An existing one is never written into."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"results_{cfg.get('data_source')}_{cfg.get('split')}_{stamp}_{uuid.uuid4().hex[:4]}"
    folder = Path(out_root) / name
    folder.mkdir(parents=True, exist_ok=False)
    for sub in ("metrics", "stats", "tables", "plots", "manifests", "fairness"):
        (folder / sub).mkdir()
    return folder


def _write_tables(folder: Path, tables: Tables, settings: MergeSettings) -> None:
    for name, df in tables.files().items():
        if df is None or df.empty:
            continue
        assert_no_row_data(df, name)
        df.to_csv(folder / name, index=False)
    (folder / "tables/headline.md").write_text(
        headline_markdown(tables.metrics, settings.gate, settings.blank_policy), encoding="utf-8"
    )
    (folder / "tables/mcnemar.md").write_text(
        mcnemar_markdown(tables.pairs, tables.arms), encoding="utf-8"
    )


def _write_records(
    folder: Path, manifests: dict, report: ValidationReport, folder_print: dict
) -> None:
    def write(name: str, content: dict) -> None:
        (folder / name).write_text(json.dumps(content, indent=2, default=str), encoding="utf-8")

    for rid, manifest in manifests.items():
        write(f"manifests/{rid}.json", shareable_manifest(manifest))
    write("validation_report.json", {"errors": report.errors, "warnings": report.warnings})
    write("fingerprint.json", folder_print)
