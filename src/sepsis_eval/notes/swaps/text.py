"""Small text helpers that several swaps share."""

from __future__ import annotations

import re

# A number right after one of these is a temperature or a device size, not an age.
NOT_AGE_BEFORE = re.compile(
    r"(?i)\b(?:t|tm|tc|tmax|tcurrent|temp\w*|febrile|afebrile|fever|"
    r"spiked|foley|upsized|downsized|exchanged|size|tube|pigtail|ij|"
    r"the|old|new|"
    r"picc|line|ett|ngt?|ogt?|"
    r"cath\w*|sheath|drain|fr|french)\b[ \t]*,?[ \t]*(?:[:=][ \t]*|"
    r"(?:of|to|at|was|is|max|up to|for a|for)[ \t]+)?\Z"
)


def match_case(src: str, word: str) -> str:
    """Give `word` the capitals of `src`."""
    if src.isupper() and len(src) > 1:
        return word.upper()
    if src[0].isupper():
        return word[0].upper() + word[1:]
    return word
