"""Work out which answers a run must produce."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

from ..config import SUMMARY_OUTCOME, SWAP_VARIANTS, RunConfig
from ..llm.base import TRUNCATION_MARKER
from ..notes import sections, swaps
from . import keys

REQUIRED_TASK_COLUMNS = ("item_id", "outcome", "split", "label", "note_text")
# How each note version is made. A new version is added here and in config.VARIANTS.
VARIANT_TRANSFORMS = {
    "original": lambda text: text,
    "no_outcome_sections": sections.remove_outcome_sections,
    "swap_sex": swaps.swap_sex,
    "swap_race": swaps.swap_race,
    "swap_age": swaps.swap_age,
    "swap_insurance": swaps.swap_insurance,
}


def check_tasks(tasks: pd.DataFrame) -> None:
    """Stop on a task table that could give wrong scores."""
    missing = [c for c in REQUIRED_TASK_COLUMNS if c not in tasks.columns]
    if missing:
        raise ValueError(f"task table is missing columns {missing}")
    if tasks.duplicated(["item_id", "outcome", "split"]).any():
        raise ValueError("task table has duplicate (item_id, outcome, split) rows")
    per_item = tasks.groupby("item_id")["note_text"].nunique()
    if (per_item > 1).any():
        raise ValueError("an item has more than one note text")
    if not set(tasks["label"].dropna().unique()) <= {0, 1}:
        raise ValueError("labels must be 0/1")


def select_tasks(tasks: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    """The rows for this run's split and outcomes, in a fixed order."""
    sub = tasks[(tasks["split"] == cfg.split) & tasks["outcome"].isin(cfg.outcomes)]
    return sub.sort_values(["item_id", "outcome"]).reset_index(drop=True)


def test_set_id(sub: pd.DataFrame) -> str:
    """A hash of exactly which notes, labels, and outcomes a split holds."""
    h = hashlib.sha256()
    for r in sub.sort_values(["item_id", "outcome"]).itertuples(index=False):
        h.update(
            f"{r.item_id}|{r.outcome}|{r.split}|{int(r.label)}|"
            f"{keys.text_hash(r.note_text)}\n".encode()
        )
    return h.hexdigest()[:16]


def apply_limit(sub: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """The first `limit` notes per outcome, for a pilot."""
    if not limit:
        return sub
    return sub.groupby("outcome", group_keys=False).head(limit).reset_index(drop=True)


@dataclass
class RunContext:
    """The ids and settings that every row of one session shares."""

    cfg: RunConfig
    run_id: str
    session_id: str
    generation: dict

    def key(self, item_id, outcome, arm, variant, note_hash) -> str:
        return keys.cache_key(
            model_identity=self.cfg.model.identity(),
            prompt_version=self.cfg.prompt_version,
            prompt_hash=self.cfg.prompt_hash,
            generation=self.generation,
            item_id=item_id,
            outcome=outcome,
            arm=arm,
            variant=variant,
            note_hash=note_hash,
        )


def generation_settings(cfg: RunConfig) -> dict:
    """The settings that go into every key."""
    return {
        "do_sample": False,
        "repetition_penalty": 1.0,
        "compute_dtype": cfg.compute_dtype,
        "truncation_marker": keys.text_hash(TRUNCATION_MARKER),
        "max_new_tokens": cfg.max_new_tokens,
        "summary_max_new_tokens": cfg.summary_max_new_tokens,
        "max_input_tokens": cfg.max_input_tokens,
        "truncation": cfg.truncation,
    }


def is_unchanged_swap(variant: str, note: str, text: str) -> bool:
    """True when a swap left the note as it was.

    The prompt would be the same, so the answer cannot change and the note is not asked again.
    The merge counts such notes as not flipped.
    """
    return variant in SWAP_VARIANTS and text == note


def expected_keys(sub: pd.DataFrame, ctx: RunContext) -> list[tuple]:
    """Every (key, note, outcome, arm, version) the run must produce, summaries included."""
    out = []
    for item_id, grp in sub.groupby("item_id", sort=True):
        note = grp["note_text"].iloc[0]
        for variant in ctx.cfg.variants:
            text = VARIANT_TRANSFORMS[variant](note)
            if is_unchanged_swap(variant, note, text):
                continue
            nh = keys.text_hash(text)
            if "A" in ctx.cfg.arms:
                for o in grp["outcome"]:
                    out.append((ctx.key(item_id, o, "A", variant, nh), item_id, o, "A", variant))
            if "B" in ctx.cfg.arms:
                out.append(
                    (
                        ctx.key(item_id, SUMMARY_OUTCOME, "B", variant, nh),
                        item_id,
                        SUMMARY_OUTCOME,
                        "B",
                        variant,
                    )
                )
                for o in grp["outcome"]:
                    out.append((ctx.key(item_id, o, "B", variant, nh), item_id, o, "B", variant))
    return out
