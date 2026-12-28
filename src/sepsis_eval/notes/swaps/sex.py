"""Swap the patient's sex: pronouns, titles, person words, and the "Sex:" header.

Never changed, so the clinical story stays the same:
- Capital abbreviations in ordinary text: HE is hepatic encephalopathy, MR and MS are valve
  disease or multiple sclerosis, and MEN 2A and HER2 are diagnoses.
- Mr, Ms, and Mrs, unless they are written as a title before a name.
- Organs and conditions that one sex has, such as prostate or pregnancy. Such a note reads
  oddly once swapped. `sex_specific_count` counts them for Step 5.
- A whole note that mentions gender identity.

Known limits: "gave her vancomycin" reads "her" as a possessive. Mrs becomes Mr, which becomes
Ms. "he/she" and "his/her" stay. Staff names such as "Ms. Lopez RN" are swapped too.
"""

from __future__ import annotations

import re

from .text import NOT_AGE_BEFORE, match_case

# "her" is handled apart, because it becomes "his" or "him". Titles are handled apart too.
_SEX_WORDS = {
    "he": "she",
    "she": "he",
    "him": "her",
    "his": "her",
    "himself": "herself",
    "herself": "himself",
    "hers": "his",
    "male": "female",
    "female": "male",
    "man": "woman",
    "woman": "man",
    "men": "women",
    "women": "men",
    "gentleman": "lady",
    "lady": "gentleman",
    "gentlemen": "ladies",
    "ladies": "gentlemen",
    "husband": "wife",
    "wife": "husband",
    "husbands": "wives",
    "wives": "husbands",
    "boyfriend": "girlfriend",
    "girlfriend": "boyfriend",
}
_TITLES = {"mr": "Ms", "ms": "Mr", "mrs": "Mr"}
_NOT_A_NAME = re.compile(r"\.?\s+contin\b", re.I)  # MS Contin (morphine)   # MS Contin is morphine
# After "her", these words mean that it is an object ("gave her to"), not a possessive.
_NOT_A_NOUN = {
    "to",
    "and",
    "or",
    "for",
    "with",
    "in",
    "on",
    "at",
    "as",
    "that",
    "the",
    "a",
    "an",
    "was",
    "is",
    "by",
    "from",
    "if",
    "when",
    "after",
    "before",
    "back",
    "out",
    "up",
    "down",
    "off",
    "again",
    "today",
    "yesterday",
    "about",
    "of",
    "regarding",
    "into",
    "over",
    "through",
    "via",
    "per",
    "but",
    "so",
    "not",
    "under",
    "during",
    "since",
    "until",
    "whether",
    "how",
    "what",
}


# "sent her home" has an object. "her home medications" has a possessive.
_HOME_OBJECT = re.compile(
    r"(?i)\s+home(?=\s*(?:[.,;:)]|$|\s+(?:with|on|from|today|"
    r"tomorrow|in|after|when|and)\b))"
)


_WORD = re.compile(r"\b[A-Za-z]+\b")
# In MIMIC-IV-Note the header's "Sex:   F" follows the date of birth on one line.
_SEX_HEADER = re.compile(r"(?i)(\b(?:sex|gender)\s*:\s*)([MF])\b")
# In capitals, these words are also clinical abbreviations. They are swapped only in a line
# of capitals with 6 or more words.
_AMBIGUOUS_CAPS = {"he", "her", "his", "him", "mr", "ms", "mrs", "men"}
# Age shorthand that cannot be a temperature or a catheter size: "62 y/o M", or "60M with"
# before a word that opens a patient description. "101 F" and "16F Foley" stay. MIMIC writes
# a removed age as "___".
_AGE = r"(?:(?<![\d.])\d{1,3}|_{2,})"
_AGE_SEX = re.compile(
    r"(" + _AGE + r"[\s-]*(?:y/o|y\.o\.|yo|year[- ]old|yr[- ]old)\s*)([MF])\b"
    r"|((?:(?<![\d.])(?:[1-8]\d|\d)(?!\d)|_{2,})\s?)((?-i:[MF]))"
    r"(?=\s+(?:(?:with|who|presents|presenting|presented|admitted|transferred|hx|pmh|pmhx)"
    r"\b|w/|s/p|h/o|c/o))",
    re.I,
)


_SEX_SPECIFIC = re.compile(
    r"(?i)\b(prostat\w*|testic\w*|testes|scrot\w*|penile|erectile|vasectomy|PSA|"
    r"pregnan\w*|gravid\w*|G\dP\d|postpartum|uter\w*|ovar\w*|cervi(?:x|cal cancer)|"
    r"hysterectomy|menstrua\w*|menopaus\w*|vagin\w*|mammogra\w*|endometri\w*)\b"
)


_CAPS_VERB = re.compile(
    r"\s+(?:IS|WAS|HAS|HAD|WILL|WOULD|CAN|DID|DOES|SAID|SAYS|WENT|CAME|"
    r"BECAME|GOT|UNDERWENT|FEELS|REPORTS|DENIES|STATES|NOTES|ENDORSES|"
    r"COMPLAINS|LIVES|WORKS|TAKES|[A-Z]{2,}ED)\b"
)


# A subject pronoun cannot follow these, so a capital HE after them is the diagnosis.
_CAPS_NOT_SUBJECT = re.compile(
    r"(?:\b(?:OF|FOR|WITH|BY|FROM|TO|IN|ON|AT|THE|A|AN|GRADE|"
    r"WORSENING|OVERT|RECURRENT|C/B|S/P|H/O|PMH|HX|NO)|\d)\s*$"
)


def _caps_prose_line(text: str, pos: int) -> bool:
    """The line that holds pos is all capitals and has 6 or more words."""
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    line = text[start : end if end != -1 else len(text)]
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters) and len(_WORD.findall(line)) >= 6


def _caps_list_item(text: str, start: int, end: int) -> bool:
    """In a line of capitals, does HE, HIS, HER, or HIM read as an item of a list?

    HE is hepatic encephalopathy in "DIAGNOSES: SEPSIS, HE, CKD".
    """
    prev = text[:start].rstrip(" ")[-1:]
    nxt = text[end:].lstrip(" ")[:1]
    if prev in (",", ":", "(", ";") or nxt in (",", ";", ")", "\n", ""):
        return True
    if text[start:end].lower() == "he" and _CAPS_NOT_SUBJECT.search(
        text[max(0, start - 15) : start]
    ):
        return True
    return text[start:end].lower() == "he" and not _CAPS_VERB.match(text, end)


def _swap_age_sex(text: str) -> str:
    def rep(m: re.Match) -> str:
        if m.group(1) is not None:
            pre, s = m.group(1), m.group(2)
        else:
            pre, s = m.group(3), m.group(4)
            if NOT_AGE_BEFORE.search(m.string[max(0, m.start() - 20) : m.start()]):
                return m.group(0)
        new = {"M": "F", "F": "M", "m": "f", "f": "m"}[s]
        return pre + new

    return _AGE_SEX.sub(rep, text)


def swap_sex(text: str) -> str:
    """Turn the patient's sex the other way."""
    if re.search(
        r"(?i)\b(?:transgender|trans\s+(?:wo)?man|nonbinary|non-binary|gender\s+"
        r"identity)\b",
        text,
    ):
        return text
    text = _SEX_HEADER.sub(
        lambda m: m.group(1) + {"M": "F", "F": "M", "m": "f", "f": "m"}[m.group(2)], text
    )
    text = _swap_age_sex(text)
    out, last = [], 0
    for m in _WORD.finditer(text):
        w = m.group(0)
        low = w.lower()
        if low not in _SEX_WORDS and low not in _TITLES and low != "her":
            continue
        after = text[m.end() : m.end() + 1]
        if after == "-" or after.isdigit():  # HER-2, her2
            continue
        rest = text[m.end() : m.end() + 12]
        before = text[max(0, m.start() - 3) : m.start()]
        if low == "his" and (
            re.match(r"\s+bundle", rest, re.I) or before.lower() == "of " and w == "His"
        ):
            continue  # bundle of His
        if low in ("women", "men") and re.match(r"'s\s+(?:health|clinic|hospital)", rest, re.I):
            continue  # Women's Health
        if low in ("male", "female") and (
            re.match(r"\s+pattern|-to-", rest, re.I)
            or text[max(0, m.start() - 4) : m.start()] == "-to-"
        ):
            continue  # male pattern baldness
        if w.isupper() and len(w) > 1:  # only "MR. ___": "moderate MR. LVEF" is a valve
            title = low in _TITLES and bool(re.match(r"\.?\s+_{2,}", rest))
        else:  # Mr. Smith, Mr ___
            title = (
                low in _TITLES
                and w[0].isupper()
                and bool(re.match(r"\.?\s+(?:[A-Z][a-z]|_)", rest))
            )
        if (
            w.isupper()
            and len(w) > 1
            and low in _AMBIGUOUS_CAPS
            and not title
            and (
                not _caps_prose_line(text, m.start())
                or re.match(r"\s*\d", rest)
                or _caps_list_item(text, m.start(), m.end())
            )
        ):
            continue  # HE, MR, MS, MEN 2A
        if re.match(r"/", rest) or text[m.start() - 1 : m.start()] == "/":
            continue  # he/she, his/her, s/he
        if low in _TITLES:
            if not title or _NOT_A_NAME.match(rest):
                continue
            rep = _TITLES[low] if not w.isupper() else _TITLES[low].upper()
        elif low == "her":
            nxt = _WORD.search(text, m.end())
            gap = text[m.end() : nxt.start()] if nxt else ""
            after_prep = bool(
                re.search(
                    r"(?i)\b(?:to|at|from|in|into|near|around)\s+$",
                    text[max(0, m.start() - 8) : m.start()],
                )
            )
            possessive = (
                bool(nxt)
                and gap.strip() == ""
                and nxt.group(0).lower() not in _NOT_A_NOUN
                and (after_prep or not _HOME_OBJECT.match(text, m.end()))
            )
            rep = match_case(w, "his" if possessive else "him")
        else:
            rep = match_case(w, _SEX_WORDS[low])
        out.append(text[last : m.start()])
        out.append(rep)
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def sex_specific_count(notes) -> int:
    """For Step 5: how many notes name an organ or condition that only one sex has."""
    return sum(bool(_SEX_SPECIFIC.search(t)) for t in notes)
