"""The settings of one run, and the run id built from them."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from ..llm import prompts
from .panel import ModelSpec, get_model
from .study import (
    ARMS,
    DATA_SOURCES,
    DEFAULT_VARIANTS,
    OUTCOMES,
    QUANTIZATIONS,
    SPLITS,
    TRUNCATION_POLICIES,
    VARIANTS,
)

PROMPT_ALLOWANCE = 400  # tokens kept free for the question around the note


@dataclass
class RunConfig:
    """Everything that defines one run of one model.

    Every setting that can change an answer is hashed into the run id, so the same settings
    resume the same run. Settings that only change how a run executes are not hashed: a
    pilot with `limit=50` and the full run share one id, and the full run continues it.
    """

    model_key: str
    split: str = "dev"
    data_source: str = "fake"
    outcomes: tuple[str, ...] = OUTCOMES
    arms: tuple[str, ...] = ARMS
    variants: tuple[str, ...] = DEFAULT_VARIANTS
    cohort_version: str = "cohort_v2"
    test_set_version: str = "test_set_v1"
    prompt_version: str = ""  # filled from prompts.PROMPT_VERSION
    prompt_hash: str = ""  # filled from prompts.prompt_hash()
    max_new_tokens: int = 512  # leaves room for gpt-oss reasoning
    summary_max_new_tokens: int = 512
    max_input_tokens: int = 16_384  # note-length cap, the same for every model
    truncation: str = "head_tail"  # a longer note keeps its first and last 8,192 tokens
    blank_policy: str = "wrong"  # blank answers count as wrong
    compute_dtype: str = ""  # filled by the runner: bf16 and fp16 answers can differ
    # Not hashed:
    checkpoint_every: int = 50
    limit: int | None = None
    allow_unpinned: bool = False
    max_consecutive_errors: int = 20
    test_set_id: str = ""  # hashed; filled by the runner from the task list

    _UNHASHED = ("checkpoint_every", "limit", "allow_unpinned", "max_consecutive_errors")

    def __post_init__(self):
        # A fixed order, so the same choices listed in another order are the same run.
        self.outcomes = tuple(o for o in OUTCOMES if o in self.outcomes) + tuple(
            o for o in self.outcomes if o not in OUTCOMES
        )
        self.arms = tuple(sorted(self.arms))
        self.variants = tuple(v for v in VARIANTS if v in self.variants) + tuple(
            v for v in self.variants if v not in VARIANTS
        )
        if not self.prompt_version:
            self.prompt_version = prompts.PROMPT_VERSION
        if not self.prompt_hash:
            self.prompt_hash = prompts.prompt_hash()

    @property
    def model(self) -> ModelSpec:
        return get_model(self.model_key)

    def validate(self) -> None:
        problems = self._unknown_values() + self._context_problems() + self._pin_problems()
        if problems:
            raise ValueError("RunConfig is not valid:\n  - " + "\n  - ".join(problems))

    def _unknown_values(self) -> list[str]:
        problems = []
        if self.split not in SPLITS:
            problems.append(f"split {self.split!r} not in {SPLITS}")
        if self.data_source not in DATA_SOURCES:
            problems.append(f"data_source {self.data_source!r} not in {DATA_SOURCES}")
        for name, values, allowed in (
            ("outcome", self.outcomes, OUTCOMES),
            ("arm", self.arms, ARMS),
            ("variant", self.variants, VARIANTS),
        ):
            problems += [f"{name} {v!r} not in {allowed}" for v in values if v not in allowed]
        if self.model.quant not in QUANTIZATIONS:
            problems.append(f"quant {self.model.quant!r} not in {QUANTIZATIONS}")
        if self.truncation not in TRUNCATION_POLICIES:
            problems.append(f"truncation {self.truncation!r} not in {TRUNCATION_POLICIES}")
        if self.blank_policy not in ("wrong", "exclude"):
            problems.append("blank_policy must be 'wrong' or 'exclude'")
        return problems

    def _context_problems(self) -> list[str]:
        spec = self.model
        budget = (
            self.max_input_tokens
            + PROMPT_ALLOWANCE
            + max(self.max_new_tokens, self.summary_max_new_tokens)
        )
        if budget > spec.max_context_tokens:
            return [
                f"max_input_tokens + prompt + output ({budget}) exceeds "
                f"{spec.key}'s context ({spec.max_context_tokens})"
            ]
        return []

    def _pin_problems(self) -> list[str]:
        spec = self.model
        if self.data_source != "mimic":
            return []
        if not spec.hf_id:
            return [f"{spec.key} has no Hugging Face repo id (config.MODELS)"]
        if not spec.is_pinned() and not self.allow_unpinned:
            return [
                f"{spec.key} has no pinned revision; pin it in config.MODELS "
                "or set allow_unpinned=True for a pilot"
            ]
        return []

    def hashed_fields(self) -> dict:
        d = asdict(self)
        for k in self._UNHASHED:
            d.pop(k, None)
        d["model"] = self.model.identity()
        return d

    def config_hash(self) -> str:
        blob = json.dumps(self.hashed_fields(), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()

    @property
    def run_id(self) -> str:
        """The same settings and the same notes give the same id, so the run resumes."""
        return f"{self.model_key}__{self.split}__{self.config_hash()[:10]}"

    def with_model(self, model_key: str) -> "RunConfig":
        return replace(self, model_key=model_key)
