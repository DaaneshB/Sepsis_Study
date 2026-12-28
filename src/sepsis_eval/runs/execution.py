"""Ask the model every open question of one session, saving as it goes."""

from __future__ import annotations

import time
import traceback

from ..config import SUMMARY_OUTCOME
from ..llm import parsing, prompts
from ..llm.base import BaseModel
from ..storage import RunStore, now_iso
from . import keys
from .planning import VARIANT_TRANSFORMS, RunContext, is_unchanged_swap


class Session:
    """One pass over the open questions of a run.

    Answers are saved every `checkpoint_every` rows and once more at the end, so a dropped
    Colab session loses at most one checkpoint. An error on one question becomes an "error"
    row and the session goes on. Many errors in a row stop it, because something bigger is
    wrong.
    """

    def __init__(
        self,
        model: BaseModel,
        ctx: RunContext,
        store: RunStore,
        todo: set,
        summary: dict,
        log=print,
    ):
        self.model = model
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.store = store
        self.todo = todo
        self.summary = summary
        self.log = log
        self.buffer: list[dict] = []
        self.stored_summaries: dict[str, str] | None = None
        self.errors_in_a_row = 0
        self.n_done = 0
        self.started = time.perf_counter()

    def run(self, tasks) -> None:
        try:
            for item_id, grp in tasks.groupby("item_id", sort=True):
                note = grp["note_text"].iloc[0]
                labels = dict(zip(grp["outcome"], grp["label"]))
                for variant in self.cfg.variants:
                    self._ask_version(item_id, labels, variant, note)
        finally:
            self._save()

    def _ask_version(self, item_id, labels: dict, variant: str, note: str) -> None:
        text = VARIANT_TRANSFORMS[variant](note)
        if is_unchanged_swap(variant, note, text):
            return
        note_hash = keys.text_hash(text)
        wanted = {
            (o, arm): self.ctx.key(item_id, o, arm, variant, note_hash)
            for arm in self.cfg.arms
            for o in [*labels, SUMMARY_OUTCOME]
        }
        if not any(k in self.todo for k in wanted.values()):
            return
        fitted, truncated = self.model.truncate(
            text, self.cfg.max_input_tokens, self.cfg.truncation
        )
        self.summary["truncated_notes"] += int(truncated)
        if "A" in self.cfg.arms:
            for outcome, label in labels.items():
                self._question(
                    wanted[(outcome, "A")],
                    item_id,
                    outcome,
                    "A",
                    variant,
                    label,
                    fitted,
                    "note",
                    truncated,
                )
        if "B" in self.cfg.arms:
            self._arm_b(wanted, item_id, labels, variant, fitted, truncated)

    def _arm_b(
        self, wanted: dict, item_id, labels: dict, variant: str, note: str, truncated: bool
    ) -> None:
        summary_key = wanted[(SUMMARY_OUTCOME, "B")]
        open_questions = [o for o in labels if wanted[(o, "B")] in self.todo]
        text = None
        if summary_key in self.todo:
            text = self._write_summary(summary_key, item_id, variant, note, truncated)
            if text is None:
                return  # the questions wait for a summary in the next session
        elif open_questions:
            if self.stored_summaries is None:
                self.stored_summaries = self.store.summaries(self.ctx.run_id)
            text = (self.stored_summaries.get(summary_key) or "").strip()
        for outcome in open_questions:
            key, label = wanted[(outcome, "B")], labels[outcome]
            if text:
                self._question(
                    key, item_id, outcome, "B", variant, label, text, "summary", truncated
                )
            else:
                # Without a summary there is nothing to ask about: a blank, scored as wrong.
                self._add(
                    self._row(
                        key,
                        item_id,
                        outcome,
                        "B",
                        variant,
                        label,
                        parse_tier="unparsed",
                        status="unparsed",
                        raw_output="",
                        note_truncated=truncated,
                    )
                )

    def _write_summary(self, key, item_id, variant: str, note: str, truncated: bool) -> str | None:
        """Ask for a summary and save it. None when the model raised an error."""
        about = (key, item_id, SUMMARY_OUTCOME, "B", variant, None)
        try:
            g = self.model.generate(prompts.summary_prompt(note), self.cfg.summary_max_new_tokens)
            text = (g.clean_text or "").strip()
            self._add(
                self._row(
                    *about,
                    status="ok" if text else "unparsed",
                    raw_output=text,
                    n_input_tokens=g.n_input_tokens,
                    n_output_tokens=g.n_output_tokens,
                    note_truncated=truncated,
                    seconds=round(g.seconds, 3),
                )
            )
        except Exception as e:  # noqa: BLE001
            self._add_error(about, e)
            return None
        return text

    def _question(
        self,
        key,
        item_id,
        outcome: str,
        arm: str,
        variant: str,
        label,
        text: str,
        source: str,
        truncated: bool,
    ) -> None:
        if key not in self.todo:
            return
        about = (key, item_id, outcome, arm, variant, label)
        try:
            self._add(self._answer(about, text, source, truncated))
        except Exception as e:  # noqa: BLE001
            self._add_error(about, e)

    def _answer(self, about: tuple, text: str, source: str, truncated: bool) -> dict:
        prefix = prompts.ANSWER_PREFIX if self.cfg.model.answer_prefill else ""
        g = self.model.generate(
            prompts.question_prompt(about[2], text, source),
            self.cfg.max_new_tokens,
            want_label_prob=True,
            answer_prefix=prefix,
        )
        p = parsing.parse_answer(g.text)
        return self._row(
            *about,
            pred_label=p.label,
            prob_self=p.probability,
            prob_token=g.prob_token if p.parsed else None,
            parse_tier=p.tier,
            prob_scale=p.prob_scale,
            inconsistent=p.inconsistent,
            status="ok" if p.parsed else "unparsed",
            raw_output=g.text,
            evidence=p.evidence,
            evidence_found=parsing.evidence_in_source(p.evidence, text) if p.parsed else None,
            n_input_tokens=g.n_input_tokens,
            n_output_tokens=g.n_output_tokens,
            note_truncated=truncated,
            seconds=round(g.seconds, 3),
        )

    def _row(self, key, item_id, outcome, arm, variant, label, **values) -> dict:
        row = {
            "run_id": self.ctx.run_id,
            "session_id": self.ctx.session_id,
            "model_key": self.cfg.model_key,
            "cache_key": key,
            "item_id": str(item_id),
            "outcome": outcome,
            "arm": arm,
            "variant": variant,
            "split": self.cfg.split,
            "label_true": None if label is None else int(label),
            "created_at": now_iso(),
        }
        return row | values  # the store fills the columns that are not set

    def _add(self, row: dict) -> None:
        self.buffer.append(row)
        self.summary[row["status"]] += 1
        self.errors_in_a_row = self.errors_in_a_row + 1 if row["status"] == "error" else 0
        self.n_done += 1
        if len(self.buffer) >= self.cfg.checkpoint_every:
            self._save()

    def _add_error(self, about: tuple, exc: Exception) -> None:
        _after_error(exc)
        message = f"{type(exc).__name__}: {exc}"[:500]
        self._add(self._row(*about, status="error", error=message))
        if self.errors_in_a_row >= self.cfg.max_consecutive_errors:
            raise RuntimeError(
                f"{self.errors_in_a_row} errors in a row; stopping (last: {message})"
            )

    def _save(self) -> None:
        if not self.buffer:
            return
        self.store.append_rows(self.ctx.run_id, list(self.buffer))
        self.buffer.clear()
        rate = self.n_done / max(time.perf_counter() - self.started, 1e-9) * 60
        left = len(self.todo) - self.n_done
        self.log(
            f"[{self.cfg.model_key}] checkpoint: {self.n_done}/{len(self.todo)} this "
            f"session, {rate:.1f}/min, about "
            f"{left / rate if rate else float('nan'):.0f} min left"
        )


def _after_error(exc: BaseException) -> None:
    if "out of memory" not in str(exc).lower():
        traceback.print_exc(limit=1)
        return
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
