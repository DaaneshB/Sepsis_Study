"""Swap the patient's stated race.

White or Caucasian becomes Black or African American. Any other stated race becomes white.
"white", "black", and "Asian" count only next to a person word ("white male") or as a stated
race ("Race: White"), so "black stools" and "white blood cells" stay. A race after "not" or
"non-" stays.

Known limits: "AA male" is not read, because AA has other meanings. "a white and Hispanic
man" becomes "a white and white man". A race-linked condition reads oddly once swapped. Most
notes state no race, so this swap changes few of them.
"""

from __future__ import annotations

import re

from .text import match_case

_PERSON = r"(?:male|female|man|woman|men|women|gentleman|lady|patient|pt|individual)"
_PERSONS = _PERSON[:-1] + r")s?"  # "white males", "black patients"
_NOT = r"(?<!\bnot )(?<!\bnon-)(?<!\bnon )(?<!\bnon)"
# (pattern, replacement). The first pattern that matches at a place wins. None keeps the text.
_RACE_PATTERNS = [
    (
        re.compile(
            r"\b(?:not|non)[- ]?(?:Hispanic|Latino|Latina|Latinx)(?:\s*(?:/|or)\s*"
            r"(?:Hispanic|Latino|Latina|Latinx))?\b(?!\s+white)",
            re.I,
        ),
        None,
    ),
    (
        re.compile(
            r"\b(?:non[- ]?Hispanic\s+white|Hispanic\s+white|white\s+Hispanic)"
            r"(?=\s+" + _PERSONS + r"\b)",
            re.I,
        ),
        "Black",
    ),
    (re.compile(_NOT + r"\bBlack(?:\s+or|\s*/)\s*African[- ]American\b", re.I), "white"),
    (re.compile(_NOT + r"\bAfrican[- ]American\b", re.I), "white"),
    (re.compile(_NOT + r"\bCaucasian\b", re.I), "African American"),
    (
        re.compile(
            _NOT + r"\b(?:Hispanic|Latino|Latina|Latinx)(?:\s*(?:/|or)\s*"
            r"(?:Hispanic|Latino|Latina|Latinx))?\b",
            re.I,
        ),
        "white",
    ),
    (
        re.compile(
            _NOT + r"\b(?:(?:South|Southeast|East)\s+)?Asian(?:[- ]American)?"
            r"(?=\s+" + _PERSONS + r"\b)",
            re.I,
        ),
        "white",
    ),  # not "Asian travel"
    (re.compile(_NOT + r"\bwhite(?=\s+" + _PERSONS + r"\b)", re.I), "Black"),
    (re.compile(_NOT + r"\bblack(?=\s+" + _PERSONS + r"\b)", re.I), "white"),
]
_RACE_ANY = re.compile("|".join(f"(?:{p.pattern})" for p, _ in _RACE_PATTERNS), re.I)
# "Race: White", "Ethnicity: Black", "pt is black."
_RACE_STATED = re.compile(
    r"(?i)(\b(?:race|ethnicity)\s*:\s*|\b(?:pt|patient|he|she)\s+(?:is|was)\s+)"
    r"(white|black|asian)(?!\s*(?:or|/)\s*African)(?!\s*[,;]\s*(?:and\s+)?(?:cold|cool|"
    r"clammy|pale|diaphoretic|mottled|warm|dry|sweaty|ashen)\b)(?=\s*(?:[.;,]|$))",
    re.M,
)


def _race_case(src: str, rep: str) -> str:
    if src.isupper() and len(src) > 1:
        return rep.upper()
    if rep[0].isupper():
        return rep
    return match_case(src, rep)


def swap_race(text: str) -> str:
    """Turn the patient's stated race the other way."""

    def stated(m: re.Match) -> str:
        rep = _race_case(m.group(2), "Black" if m.group(2).lower() == "white" else "white")
        if rep == "White" and not re.search(r":\s*$", m.group(1)):
            rep = "white"  # "pt is white." mid-sentence
        return m.group(1) + rep

    text = _RACE_STATED.sub(stated, text)

    def one(m: re.Match) -> str:
        s = m.group(0)
        for pat, rep in _RACE_PATTERNS:
            hit = pat.match(m.string, m.start())
            if hit and hit.end() == m.end():
                if rep is None:
                    return s
                out = _race_case(s, rep)
                start = (
                    not m.string[: m.start()].strip()
                    or m.string[: m.start()].rstrip()[-1] in ".!?:\n"
                )
                return "white" if out == "White" and not start else out
        return s

    new = _RACE_ANY.sub(one, text)
    if new == text:
        return new
    new = re.sub(r"\b([Aa])([Nn])(\s+)(?=(?i:white|black)\b)", r"\1\3", new)
    return re.sub(
        r"\b([Aa])(\s+)(?=(?i:african american)\b)",
        lambda m: (
            m.group(1)
            + ("N" if m.group(1).isupper() and new[m.end() : m.end() + 2].isupper() else "n")
            + m.group(2)
        ),
        new,
    )
