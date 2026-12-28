"""What every model backend provides, and what it returns."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import ModelSpec
from .parsing import final_channel_text

TRUNCATION_MARKER = "\n[... part of the note removed to fit the length limit ...]\n"


@dataclass
class Generation:
    text: str
    n_input_tokens: int
    n_output_tokens: int
    seconds: float
    prob_token: float | None = None  # P("1") / (P("0") + P("1")) at the label digit
    clean_text: str | None = None  # the final answer, without reasoning or markers

    def __post_init__(self):
        if self.clean_text is None:
            self.clean_text = final_channel_text(self.text) or ""


class BaseModel:
    """A model that can count tokens, shorten a note, and answer a prompt."""

    spec: ModelSpec

    def count_tokens(self, text: str) -> int:
        raise NotImplementedError

    def truncate(self, text: str, max_tokens: int, policy: str) -> tuple[str, bool]:
        """Shorten text to max_tokens. Returns (text, whether it was cut)."""
        raise NotImplementedError

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        want_label_prob: bool = False,
        answer_prefix: str = "",
    ) -> Generation:
        """Answer a prompt.

        `answer_prefix` is written at the start of the model's turn, and the returned text
        begins with it.
        """
        raise NotImplementedError

    def unload(self) -> None:
        pass
