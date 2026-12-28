"""Swap the patient's insurance: public or none becomes private, and private becomes Medicaid.

The whole note is left alone when it:
- names Medicare, which follows age, or a named insurer;
- names two kinds of coverage;
- describes coverage that starts, ends, or depends on a job;
- says "without insurance" or similar, which has no clean counterpart;
- mentions coverage that is applied for, pending, denied, former, or negated.
"""

from __future__ import annotations

import re

from .text import match_case

_PLAN = r"(?:\s+(?:Standard|CommonHealth|CarePlus|Family\s+Assistance|Limited|HMO|PPO|plan))?"
# (pattern, replacement). The first pattern that matches at a place wins.
_INSURANCE_PATTERNS = [
    (re.compile(r"\buninsured\b", re.I), "privately insured"),
    (re.compile(r"\bprivately\s+insured\b", re.I), "insured through Medicaid"),
    (
        re.compile(
            r"\bno\s+(?:health\s+)?insurance\b(?!\s+(?:issues?|concerns?|problems?|"
            r"barriers?|compan(?:y|ies)|questions?|needs?)\b)",
            re.I,
        ),
        "private insurance",
    ),
    (re.compile(r"\bself[- ]pay\b", re.I), "private insurance"),
    (
        re.compile(r"\b(?:Medicaid|Mass\s?Health|Health\s+Safety\s+Net)" + _PLAN + r"\b", re.I),
        "private insurance",
    ),
    (re.compile(r"\b(?:private|commercial)\s+(?:health\s+)?insurance\b", re.I), "Medicaid"),
    (
        re.compile(
            r"\b(?:Blue\s+Cross(?:\s+(?:and\s+)?Blue\s+Shield)?|BCBS)" + _PLAN + r"\b", re.I
        ),
        "Medicaid",
    ),
]
_INSURANCE_ANY = re.compile("|".join(f"(?:{p.pattern})" for p, _ in _INSURANCE_PATTERNS), re.I)


# Coverage that the patient does not have now.
_INS_SKIP_BEFORE = re.compile(
    r"(?i)\b(?:(?:not|never|no\s+longer)(?:\s+(?:on|have|has|had|covered\s+by|eligible\s+for|"
    r"enrolled\s+in))?|eligible\s+for|appl(?:y|ied|ying)\s+for|pending|awaiting|lost(?:\s+(?:her|"
    r"his|their))?|former|previous(?:ly)?|prior)\s+$"
)


_INS_SKIP_AFTER = re.compile(
    r"(?i)(?:\s*[-:]\s*|\s+)(?:eligib\w*|pending|application|denied|"
    r"terminated|lapsed|expired|waiver)\b"
)


_PUBLIC = re.compile(r"(?i)\b(?:medicaid|mass\s?health|health\s+safety\s+net|HSN|free\s+care)\b")
_PRIVATE = re.compile(
    r"(?i)\b(?:private(?:ly)?|commercial)\s+(?:health\s+)?insur\w*|\b(?:BCBS|"
    r"Blue\s+Cross)\b"
)


_NONE = re.compile(r"(?i)\b(?:uninsured|no\s+(?:health\s+)?insurance|self[- ]pay)\b")
# A change of coverage counts only within a few words of a coverage word, so "BP dropped" and
# "patient expired" do not stop the swap.
_COV = r"insurance|insured|coverage|medicaid|mass\s?health|self[- ]pay|bcbs|blue\s+cross"
_CHANGE = (
    r"cut\s+off|ended|ending|dropped|until|lapsed|expired|terminated|approved|"
    r"reappl\w*|starts?|started|begins?|recently"
)


# A note with any of these is left alone.
_INS_LEAVE_NOTE = re.compile(
    r"(?i)\b(?:medicare|dual(?:ly)?[- ]eligib\w*|dual\s+coverage|harvard\s+pilgrim|tufts|aetna|"
    r"cigna|united\s*health\w*|humana|anthem|kaiser|fallon|neighborhood\s+health|"
    r"(?:does\s+not|doesn't|did\s+not|didn't|do\s+not)\s+have\s+(?:any\s+)?(?:health\s+)?"
    r"insurance|not\s+insured|without\s+(?:health\s+)?insurance|never\s+had\s+(?:health\s+)?"
    r"insurance|los(?:t|ing)\s+(?:(?:his|her|their)\s+)?(?:job|insurance|coverage|medicaid)|"
    r"unemployed|self[- ]paying|free\s+care|HSN|network\s+health|(?:bmc\s+)?health\s?net|"
    r"celticare|commonwealth\s+care|tricare|veterans?|VA\s+(?:benefits|coverage|insurance|health"
    r"\s*care)|medi-?cal|free\s+clinic|(?:medicaid|mass\s?health)\s+(?:insurance|office|"
    r"ride|transport\w*|card)|insurance\s+through|(?:through|via)\s+(?:(?:his|her|their|"
    r"husband's|wife's|spouse's|parents?'?s?)\s+)?(?:employer|job|work|union|ssi|ssdi|"
    r"disability)|(?:"
    + _COV
    + r")(?:[ \t,:]+[\w'/-]+){0,3}?[ \t,:]+(?:"
    + _CHANGE
    + r")|(?:"
    + _CHANGE
    + r")(?:[ \t,:]+[\w'/-]+){0,3}?[ \t,:]+(?:"
    + _COV
    + r"))\b"
)


def swap_insurance(text: str) -> str:
    """Swap the patient's insurance, or return the note unchanged."""
    if _INS_LEAVE_NOTE.search(text):
        return text
    if _PUBLIC.search(text) and (_NONE.search(text) or _PRIVATE.search(text)):
        return text
    if _NONE.search(text) and _PRIVATE.search(text):
        return text
    skipped = False

    def one(m: re.Match) -> str:
        nonlocal skipped
        s = m.group(0)
        before = m.string[max(0, m.start() - 30) : m.start()]
        after = m.string[m.end() : m.end() + 30]
        if _INS_SKIP_BEFORE.search(before) or _INS_SKIP_AFTER.match(after):
            skipped = True
            return s
        for pat, rep in _INSURANCE_PATTERNS:
            hit = pat.match(m.string, m.start())
            if hit and hit.end() == m.end():
                if (
                    rep == "private insurance"
                    and re.match(r"(?i)self", s)
                    and re.search(r"(?i)\b(?:is|was|are|were|pt|patient)\s+$", before)
                ):
                    rep = "privately insured"  # "is self-pay" becomes "is privately insured"
                if s.isupper() and len(s) > 1 and not s.startswith("BCBS"):
                    return rep.upper()
                prior = m.string[: m.start()].rstrip()
                start = not prior or prior[-1] in ".!?:\n"
                return rep if rep[0].isupper() or not start else match_case(s, rep)
        return s

    out = _INSURANCE_ANY.sub(one, text)
    return text if skipped else out
