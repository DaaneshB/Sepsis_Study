"""A quick check, on an invented note, that a model works before it reads real ones."""

from __future__ import annotations

from . import parsing, prompts
from .base import BaseModel


def health_check(model: BaseModel, max_new_tokens: int = 512) -> dict:
    """Ask one question and one summary. Returns a record for the run.

    Fails on an empty, unreadable, or wrong answer, a missing label probability, or runaway
    repetition. The note has no infection, so the right answer is 0.
    """
    q = model.generate(
        prompts.question_prompt("sepsis", prompts.HEALTH_CHECK_NOTE),
        max_new_tokens,
        want_label_prob=True,
        answer_prefix=prompts.ANSWER_PREFIX if model.spec.answer_prefill else "",
    )
    s = model.generate(prompts.summary_prompt(prompts.HEALTH_CHECK_NOTE), max_new_tokens)
    parsed = parsing.parse_answer(q.text)
    problems = []
    if not q.text.strip():
        problems.append("empty answer")
    if not parsed.parsed:
        problems.append("answer could not be parsed")
    if parsed.parsed and parsed.label != 0:
        problems.append("said yes to sepsis for a note with no infection")
    if q.n_output_tokens >= max_new_tokens and not parsed.parsed:
        problems.append("answer hit the output-token limit before finishing")
    if parsed.parsed and q.prob_token is None:
        problems.append("no label-token probability (token AUROC would be empty)")
    if not s.clean_text.strip():
        problems.append("empty summary (or reasoning never reached a final answer)")
    for name, text in (("answer", q.text), ("summary", s.clean_text)):
        words = text.split()
        if len(words) >= 20 and len(set(words)) / len(words) < 0.2:
            problems.append(f"{name} is mostly repetition")
        if text and sum(ord(c) > 0x2FFF for c in text) / len(text) > 0.3:
            problems.append(f"{name} is mostly non-English characters")
    return {
        "passed": not problems,
        "problems": problems,
        "parse_tier": parsed.tier,
        "label": parsed.label,
        "answer": q.text[:500],  # about the invented note, so it is safe to print and save
        "prob_token": q.prob_token,
        "answer_seconds": round(q.seconds, 2),
        "summary_seconds": round(s.seconds, 2),
    }
