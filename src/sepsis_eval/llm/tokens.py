"""Token-level helpers: the label-token probability, and cutting a long note."""

from __future__ import annotations

import math
import re

_LABEL_VALUE = re.compile(r"""["']?label["']?\s*:\s*["']?\s*([01])""")


def label_token_probability(decode, token_ids, step_logits, zero_ids, one_ids):
    """P(label = 1), read from the logits at the step that wrote the label digit.

    decode: turns a list of token ids into text.
    token_ids: the generated ids. step_logits[i] is the logit vector that produced token_ids[i].
    zero_ids, one_ids: the vocabulary ids that spell "0" and "1".

    The last label in the output counts, so a reasoning model's draft answers are ignored.
    Returns None when the output has no label.
    """
    if not token_ids:
        return None
    text = decode(list(token_ids))
    matches = list(_LABEL_VALUE.finditer(text))
    if not matches:
        return None
    char_pos = matches[-1].start(1)
    step = None
    for i in range(len(token_ids)):
        if len(decode(list(token_ids[: i + 1]))) > char_pos:
            step = i
            break
    if step is None:
        return None
    logits = [float(x) for x in step_logits[step]]
    peak = max(logits[i] for i in list(zero_ids) + list(one_ids))
    p0 = sum(math.exp(logits[i] - peak) for i in zero_ids)
    p1 = sum(math.exp(logits[i] - peak) for i in one_ids)
    if not (p0 + p1) or not math.isfinite(p0 + p1):
        return None
    p = p1 / (p0 + p1)
    return p if math.isfinite(p) else None


def digit_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """The vocabulary ids that spell "0" and "1", ignoring spaces and quotes."""
    out = {"0": set(), "1": set()}
    for digit in out:
        for prefix in ("", " ", '"', ": ", ":"):
            ids = tokenizer.encode(prefix + digit, add_special_tokens=False)
            if ids:
                tok = tokenizer.decode([ids[-1]]).strip().strip('"').strip()
                if tok == digit:
                    out[digit].add(ids[-1])
    return sorted(out["0"]), sorted(out["1"])


def truncate_ids(ids: list[int], max_tokens: int, policy: str) -> tuple[list[int], bool]:
    """Cut a list of token ids. "head_tail" keeps both ends."""
    if len(ids) <= max_tokens:
        return ids, False
    if policy == "head":
        return ids[:max_tokens], True
    if policy == "tail":
        return ids[-max_tokens:], True
    half = max_tokens // 2
    return ids[:half] + ids[-(max_tokens - half) :], True
