"""Read a model's answer: label, probability, and evidence quote.

Each answer records how it was read:

strict     the whole reply is the JSON object that was asked for
lenient    a JSON object was recovered from code fences, reasoning text, or loose quoting
regex      the label was found with a pattern
unparsed   nothing usable; scored as a wrong answer and counted in the parse rate

The prompt asks for a probability from 0 to 100, so a whole number is a percent. A decimal at
or below 1 is read as a fraction and flagged. A value over 100 is capped and flagged.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

TIERS = ("strict", "lenient", "regex", "unparsed")


@dataclass
class ParseResult:
    """One parsed answer."""

    label: int | None
    probability: float | None  # 0 to 1
    evidence: str | None
    tier: str
    prob_scale: str | None = None  # "percent", "percent_clamped" or "fraction"
    inconsistent: bool = False  # the label and the probability disagree

    @property
    def parsed(self) -> bool:
        return self.tier != "unparsed"

    def to_dict(self) -> dict:
        return asdict(self)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
# gpt-oss writes its reasoning and its answer in separate channels.
_FINAL_CHANNEL = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S
)


_SPECIAL = re.compile(r"<\|[a-z_]+\|>")
_LABEL_RE = re.compile(r"""["']?label["']?\s*[:=]\s*["']?\s*(1|0|yes|no|true|false)\b""", re.I)
_PROB_RE = re.compile(r"""["']?probability["']?\s*[:=]\s*["']?\s*(\d+(?:\.\d+)?)\s*%?""", re.I)
_EVID_RE = re.compile(r"""["']?evidence["']?\s*[:=]\s*["'](.*?)["']\s*[,}]""", re.I | re.S)


def final_channel_text(text: str | None) -> str | None:
    """The final answer of a model that writes channels, without markers.

    None when the model ran out of tokens before its final channel. Plain text is returned
    unchanged.
    """
    if text is None:
        return None
    if "<|channel|>" not in text:
        return text
    m = _FINAL_CHANNEL.search(text)
    if not m:
        return None
    return _SPECIAL.sub("", m.group(1)).strip()


def _clean(text: str) -> str:
    return _THINK.sub("", text).strip()


def _coerce_label(v) -> int | None:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return int(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "yes", "true"):
            return 1
        if s in ("0", "no", "false"):
            return 0
    return None


def _coerce_prob(v) -> tuple[float | None, str | None]:
    """Return (probability from 0 to 1, how the number was read)."""
    if isinstance(v, bool) or v is None:
        return None, None
    raw = str(v).strip().rstrip("%").strip()
    try:
        p = float(raw)
    except ValueError:
        return None, None
    if p != p or p < 0 or p == float("inf"):
        return None, None
    is_whole = isinstance(v, int) or (isinstance(v, str) and "." not in raw)
    if p > 100.0:
        return 1.0, "percent_clamped"
    if is_whole or p > 1.0:
        return p / 100.0, "percent"
    return p, "fraction"


def _from_obj(obj: dict, tier: str, strict: bool) -> ParseResult | None:
    if not isinstance(obj, dict) or "label" not in obj:
        return None
    raw = obj.get("label")
    if strict and not (isinstance(raw, int) and not isinstance(raw, bool) and raw in (0, 1)):
        return None
    label = _coerce_label(raw)
    if label is None:
        return None
    prob, scale = _coerce_prob(obj.get("probability"))
    if strict and prob is None:
        return None
    ev = obj.get("evidence")
    ev = str(ev).strip() if ev is not None else None
    return ParseResult(label, prob, ev, tier, scale, _inconsistent(label, prob))


def _inconsistent(label, prob) -> bool:
    if label is None or prob is None:
        return False
    return (label == 1 and prob < 0.5) or (label == 0 and prob > 0.5)


def _candidate_objects(text: str):
    """Balanced {...} spans that mention "label", last one first."""
    spans, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                spans.append(text[start : i + 1])
    return [s for s in reversed(spans) if "label" in s.lower()]


def _loads_lenient(s: str):
    for attempt in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(re.sub(r"(?<![A-Za-z])'|'(?![A-Za-z])", '"', attempt))
        except json.JSONDecodeError:
            pass
    return None


def parse_answer(text: str | None) -> ParseResult:
    """Read an answer with the strictest tier that works."""
    if not text or not text.strip():
        return ParseResult(None, None, None, "unparsed")
    final = final_channel_text(text)
    if final is None:  # the reasoning never finished
        return ParseResult(None, None, None, "unparsed")
    text = final

    try:
        r = _from_obj(json.loads(text.strip()), "strict", strict=True)
        if r:
            return r
    except json.JSONDecodeError:
        pass

    cleaned = _clean(text)
    blocks = [m.group(1) for m in _FENCE.finditer(cleaned)] or [cleaned]
    for block in blocks:
        for cand in _candidate_objects(block):
            obj = _loads_lenient(cand)
            r = _from_obj(obj, "lenient", strict=False) if obj is not None else None
            if r:
                return r

    labels = list(_LABEL_RE.finditer(cleaned))
    if labels:
        label = _coerce_label(labels[-1].group(1))
        probs = list(_PROB_RE.finditer(cleaned))
        prob, scale = _coerce_prob(probs[-1].group(1)) if probs else (None, None)
        ev = _EVID_RE.search(cleaned)
        return ParseResult(
            label,
            prob,
            ev.group(1).strip() if ev else None,
            "regex",
            scale,
            _inconsistent(label, prob),
        )

    return ParseResult(None, None, None, "unparsed")


def _norm(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", re.sub(r"[\"'`]", "", text)).strip()


def _contains(piece: str, src: str) -> bool:
    """Whole-word match, so "septic" is not found in "aseptic"."""
    piece = piece.strip(" .,;:")
    if not piece:
        return True
    return re.search(r"(?<![a-z0-9])" + re.escape(piece) + r"(?![a-z0-9]|\.[0-9])", src) is not None


def evidence_in_source(evidence: str | None, source: str) -> bool | None:
    """Is the quote really in the text that the model read?

    A quote may skip words with "...". Every piece must be found. None when there is no quote.
    """
    if not evidence or not evidence.strip():
        return None
    src = _norm(source)
    pieces = [
        p
        for p in (_norm(x).strip(" .,;:") for x in re.split(r"\.\.\.|\u2026|\[\.\.\.\]", evidence))
        if p
    ]
    if not pieces:
        return None
    return all(_contains(p, src) for p in pieces)
