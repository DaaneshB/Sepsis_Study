"""A stand-in model that answers by spotting the invented cue sentences.

Each model key gets its own error rate, so the merge has real differences to test. The same
prompt always gets the same answer.
"""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np

from ..config import ModelSpec
from ..llm.base import BaseModel, Generation
from ..llm.prompts import HEALTH_CHECK_NOTE
from .notes import CUES

# Words that identify which outcome a question asks about.
QUESTION_HINTS = {
    "bsi": "bloodstream infection",
    "sepsis": "patient with sepsis",
    "septic_shock": "septic shock",
    "death": "die during",
}


class FakeModel(BaseModel):
    """Stand-in for a language model.

    fail_on_calls: call numbers, from 1, that raise an error.
    crash_after: raise KeyboardInterrupt after this many calls, like a dropped Colab session.
    """

    def __init__(
        self,
        spec: ModelSpec,
        error_rate: float | None = None,
        malformed_rate: float = 0.04,
        fail_on_calls=(),
        crash_after: int | None = None,
    ):
        self.spec = spec
        h = int(hashlib.sha256(spec.key.encode()).hexdigest(), 16)
        self.error_rate = error_rate if error_rate is not None else 0.05 + (h % 7) * 0.025
        self.malformed_rate = malformed_rate
        self.fail_on_calls = set(fail_on_calls)
        self.crash_after = crash_after
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, max_tokens: int, policy: str) -> tuple[str, bool]:
        words = text.split()
        if len(words) <= max_tokens:
            return text, False
        if policy == "head":
            kept = words[:max_tokens]
        elif policy == "tail":
            kept = words[-max_tokens:]
        else:
            half = max_tokens // 2
            kept = words[:half] + ["[...]"] + words[-(max_tokens - half) :]
        return " ".join(kept), True

    def _rng(self, prompt: str) -> random.Random:
        seed = hashlib.sha256((self.spec.key + prompt).encode()).hexdigest()
        return random.Random(int(seed[:16], 16))

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        want_label_prob: bool = False,
        answer_prefix: str = "",
    ) -> Generation:
        self.calls += 1
        if self.crash_after is not None and self.calls > self.crash_after:
            raise KeyboardInterrupt("simulated disconnect")
        if self.calls in self.fail_on_calls:
            raise RuntimeError("simulated CUDA out of memory")
        rng = self._rng(prompt)
        n_in = self.count_tokens(prompt)
        if prompt.rstrip().endswith("Summary:"):
            body = prompt.split("<<<", 1)[1].split(">>>", 1)[0]
            # A summary drops some cue sentences, so Arm B should score lower.
            kept = [c for c in CUES.values() if c in body and rng.random() > 0.12]
            opening = " ".join(body.split(". ")[1:3])
            text = "Summary of the stay. " + opening + ". " + " ".join(kept or ["No major events."])
            return Generation(text, n_in, self.count_tokens(text), 0.01)
        question = prompt.rsplit("Question:", 1)[1]
        outcome = next(o for o, q in QUESTION_HINTS.items() if q in question)
        body = prompt.split("<<<", 1)[1].split(">>>", 1)[0]
        truth_guess = int(CUES[outcome] in body)
        wrong = rng.random() <= self.error_rate and HEALTH_CHECK_NOTE not in body
        label = 1 - truth_guess if wrong else truth_guess
        confidence = rng.uniform(0.6, 0.97)
        p = confidence if label else 1 - confidence
        prob_token = float(np.clip(p + rng.gauss(0, 0.05), 0.001, 0.999))
        # A made-up quote when the cue is missing gives the evidence check something to catch.
        evidence = CUES[outcome] if CUES[outcome] in body else "invented quote"
        if rng.random() < self.malformed_rate:
            text = (
                answer_prefix + " maybe}"
                if answer_prefix
                else rng.choice(["I think yes, probably.", "", "{label: maybe}"])
            )
            prob_token = None
        else:
            text = json.dumps({"label": label, "probability": round(p * 100), "evidence": evidence})
            if answer_prefix:
                assert text.startswith(answer_prefix)
            elif rng.random() < 0.15:
                text = "```json\n" + text + "\n```"
        return Generation(
            text, n_in, self.count_tokens(text), 0.01, prob_token if want_label_prob else None
        )
