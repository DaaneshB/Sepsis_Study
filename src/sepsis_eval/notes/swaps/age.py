"""Move the patient's stated age by 25 years: up when under 65, down when 65 or over.

The patient's age is the first one in a form that says it is theirs: "62 yo F", "62 year old
woman", "62M with", "Age: 62", or "Pt is 62". Repeats of that age move with it. Other ages
stay: a relative's, a past age, a gestational or bone age, a range, a temperature, a tube size.

The whole note is left alone when:
- no such form is found, or the age is given in decades ("in her 60s");
- a past age, a duration, or a relative's age would contradict the new age;
- the same age appears in a form that would not move, or in a sentence about a relative;
- the note names something tied to age, such as pregnancy, Medicare, or a nursing home.

MIMIC-IV-Note writes most ages as "___", so this swap changes few notes.
"""

from __future__ import annotations

import re

from .text import NOT_AGE_BEFORE

_AGE_WORDS = (
    r"(?:[\s-]*(?:y/o\b|y\.o\.?(?!\w)|yo\b|yrs?[- ]old\b|years?[- ]old\b|"
    r"year[- ]old\b|years\s+of\s+age\b)"
    r"|\s?(?-i:[MF])\s+(?:(?:with|who|presents|presenting|presented|admitted|"
    r"transferred|hx|pmh|pmhx)\b|w/|s/p|h/o|c/o))"
)


_AGE_STATED = re.compile(
    r"(?i)(?<![\d.])(\d{2})(?=" + _AGE_WORDS + r")"
    r"|(?<=\bage\s)(\d{2})\b|(?<=\bage:\s)(\d{2})\b|(?<=\baged\s)(\d{2})\b"
)


_RELATIVE = (
    r"(?:mother|father|mom|dad|sister|brother|sons?|daughters?|wife|husband|spouse|"
    r"partner|girlfriend|boyfriend|fianc\w*|aunt|uncle|grand\w*|cousin|sibling\w*|"
    r"child\w*|kids?|nephew|niece|roommate|caregiver|friend|neighbor|"
    r"(?:mother|father|son|daughter|brother|sister)s?-in-law)"
)


_RELATIVE_RE = re.compile(r"(?i)\b" + _RELATIVE + r"\b")
# An age after one of these is a past one, or not an age of a person: "at age 60", "bone age 12".
_PAST_OR_NOT_PERSON = (
    r"\b(?:at|since|by|from|until|before|after|when)\s+(?:the\s+)?"
    r"(?:age\s+(?:of\s+)?)?"
    r"|\b(?:gestational|corrected|bone|ega|mental|reading)\s+age:?\s+"
)


_NOT_PATIENT_BEFORE = re.compile(
    r"(?i)(?:"
    + _PAST_OR_NOT_PERSON
    + r"|\b"
    + _RELATIVE
    + r"\b[\s(:]*(?:(?:who\s+)?(?:is|was|are|were|aged?)\s+)?)$"
)


# A looser form, used to choose the patient's age: "Her daughter, 35 yo", "son who is 40".
_NOT_PATIENT_BEFORE_LOOSE = re.compile(
    r"(?i)(?:"
    + _PAST_OR_NOT_PERSON
    + r"|\b"
    + _RELATIVE
    + r"\b[\s(:,\-]*(?:(?:who|which)\s+(?:is|was|are|were)\s+|(?:is|was|are|were|aged?)\s+)?"
    r"(?:an?\s+)?)$"
)


_NOT_PATIENT_AFTER = re.compile(
    r"(?i)(?:[\s-]*(?:y/o|y\.o\.?|yo|yrs?[- ]old|years?[- ]old|year[- ]old)?\s*"
    + _RELATIVE
    + r"\b|\s*(?:weeks?|wks?|days?|months?|mos?)\b"
    r"|[\s-]*(?:y/o|y\.o\.?|yo|yrs?[- ]old|years?[- ]old|year[- ]old)?\s*(?:when|at\s+(?:first|the"
    r"\s+time|diagnosis|onset|that\s+time))\b)"
)


# Forms that say whose age it is.
_AGE_WORD = r"(?:y/o|y\.o\.?|yo|yrs?[- ]old|years?[- ]old|year[- ]old|years\s+of\s+age)"
_ANCHOR = re.compile(
    r"(?i)(?<![\d.])(\d{2})(?=[\s-]*" + _AGE_WORD + r"[\s,-]*(?:(?-i:[MF])\b|man\b|woman\b|"
    r"male\b|female\b|gentleman\b|lady\b|patient\b|pt\b|with\b|w/|who\b|presents?\b|"
    r"presenting\b|presented\b|admitted\b|transferred\b|s/p|h/o|c/o|hx\b|pmh\w*\b))"
    r"|(?<![\d.])(\d{2})(?=\s?(?-i:[MF])\s+(?:(?:with|who|presents|presenting|presented|"
    r"admitted|transferred|hx|pmh|pmhx)\b|w/|s/p|h/o|c/o))"
    r"|(?:^|\n)[ \t]*age:[ \t]*(\d{2})\b"
    r"|\b(?:pt|patient)\s+is\s+(?:an?\s+)?(\d{2})(?=\s*(?:" + _AGE_WORD + r"|years?\b|[.,;]|$)"
    r"|\s+(?:and|with|who|but)\b)"
    r"|\bis\s+(\d{2})(?=\s+years?[- ]old\b)",
    re.M,
)


_PT_IS = re.compile(
    r"(?i)\b(?:pt|patient|she|he)\s+is\s+(?:now\s+)?(?:an?\s+)?(\d{2})"
    r"(?=\s*(?:[.,;]|$)|\s+(?:and|with|who|but|years?)\b)",
    re.M,
)


# A number followed by a unit is a measurement.
_UNIT = (
    r"(?!\s*(?:%|mg|mcg|g\b|kg|lbs?|ml|cc|l\b|mmhg|bpm|beats|units?|min|minutes|hours?|"
    r"hrs?|days?|weeks?|degrees|°|cm|mm|meq|mmol|f\b|c\b|fr\b|french))"
)


_ANY_AGE = re.compile(
    r"(?i)(?<![\d.])(\d{2})(?=[\s-]*" + _AGE_WORD + r"|\s+when\b)"
    r"|\bage[:\s]+(?:of\s+)?(\d{2})\b"
    r"|\b(?:at|by|until|till|since|turned|aged)\s+(\d{2})\b"
    + _UNIT
    + r"|\b(?:he|she|they|pt|patient)\s+was\s+(\d{2})\b"
    + _UNIT
    + r"|(?<![\d.])(\d{2})\s*(?:-\s*)?(?:years?|yrs?)\s+(?:\w+\s+)?(?:ago|hx|history|of)\b"
    r"|\bfor\s+(?:the\s+(?:past|last)\s+)?(\d{2})\s+(?:years?|yrs?)\b"
    r"|\b(?:is|was)\s+(\d{2})\b" + _UNIT + r"(?!\s*(?:/|ft\b|feet\b))"
)


_ELDER = re.compile(
    r"(?i)\b(?:mother|father|mom|dad|parents?|aunt|uncle|grand(?:mother|father|"
    r"parents?|ma|pa))\b"
)


_VITAL_BEFORE = re.compile(
    r"(?i)\b(?:bp|sbp|dbp|map|sats?|spo2|o2|hr|rr|pulse|peaked|goal|"
    r"trough|level|glucose|fsbs|bs|egfr|gfr|cr|plt|wbc|hgb|weight|"
    r"wt|fio2|peep|ef|lvef)\b[^.;\n]{0,15}$"
)


_DURATION = re.compile(
    r"(?i)\b\d{1,2}\s*(?:years?|yrs?)\s+ago\b|\bfor\s+(?:the\s+(?:past|"
    r"last)\s+)?\d{1,2}\s+(?:years?|yrs?)\b"
)


_CHILD = re.compile(r"(?i)\b(?:sons?|daughters?|child\w*|kids?|grand\w*|nephew|niece)\b")
_DECADE = re.compile(
    r"(?i)\b(?:in\s+(?:his|her|their)\s+(?:early\s+|mid\s+|late\s+)?|"
    r"(?:early|mid|late)[- ])[1-9]0'?s\b"
)


_AGE_SPECIFIC = re.compile(
    r"(?i)\b(pregnan\w*|gravid\w*|G\dP\d|postpartum|gestation\w*|menopaus\w*|c-section|"
    r"cesarean|LMP|menses|assisted\s+living|"
    r"postmenopaus\w*|perimenopaus\w*|pediatric|geriatric|nursing\s+home|medicare)\b"
)


def _sentence_before(text: str, pos: int) -> str:
    """The text between the start of the sentence and pos."""
    seg = text[max(0, pos - 200) : pos]
    cut = max(
        seg.rfind(";"),
        seg.rfind("\n"),
        max(
            (
                x.end()
                for x in re.finditer(
                    r"(?<!\by)(?<!\.o)\.\s+(?=[A-Z_\d])", seg + text[pos : pos + 1]
                )
            ),
            default=0,
        )
        - 1,
    )
    return seg[cut + 1 :]


def _value(m: re.Match) -> int:
    return int(next(g for g in m.groups() if g is not None))


def _span(m: re.Match) -> tuple[int, int]:
    g = next(i for i in range(1, len(m.groups()) + 1) if m.group(i) is not None)
    return m.start(g), m.end(g)


def _age_ok(text: str, start: int, end: int, a: int, loose: bool) -> bool:
    """Can this number be the patient's age? `loose` also rules out ages near a relative."""
    before = text[max(0, start - 40) : start]
    after = text[end : end + 40]
    if a < 18 or a > 89 or re.match(r"\s*[-\u2013]\s*\d", after):
        return False  # a range, such as "age 18-44"
    if NOT_AGE_BEFORE.search(text[max(0, start - 20) : start]):
        return False  # "Tmax 99F with", "chest tube 28F with"
    veto = _NOT_PATIENT_BEFORE_LOOSE if loose else _NOT_PATIENT_BEFORE
    if veto.search(before) or _NOT_PATIENT_AFTER.match(after):
        return False  # another person's age, or not an age
    if loose and _RELATIVE_RE.search(_sentence_before(text, start)):
        return False  # "Per her daughter, 62 yo F ..."
    return True


def _is_relatives(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 40) : start]
    return bool(
        re.search(
            r"(?i)\b" + _RELATIVE + r"\b[\s(:,\-]*(?:(?:who|which)\s+(?:is|was)\s+|"
            r"(?:is|was|aged?)\s+)?(?:an?\s+)?$",
            before,
        )
        or _RELATIVE_RE.search(_sentence_before(text, start))
        or re.match(r"(?i)[\s-]*" + _AGE_WORD + r"?\s*" + _RELATIVE + r"\b", text[end : end + 40])
    )


def swap_age(text: str) -> str:
    """Move the patient's stated age by 25 years, or return the note unchanged."""
    if _DECADE.search(text) or _AGE_SPECIFIC.search(text):
        return text
    anchors = [m for m in _ANCHOR.finditer(text) if _age_ok(text, *_span(m), _value(m), loose=True)]
    if not anchors:
        return text
    age = _value(anchors[0])
    new = age + 25 if age < 65 else age - 25
    spans = {}
    for rx in (_ANCHOR, _AGE_STATED, _PT_IS):
        for m in rx.finditer(text):
            st, en = _span(m)
            if st in spans or _value(m) != age or not _age_ok(text, st, en, age, loose=False):
                continue
            if rx is not _ANCHOR and _RELATIVE_RE.search(_sentence_before(text, st)):
                return text  # "Mother died ... age 62" is unclear
            spans[st] = en
    past = False
    for m in _ANY_AGE.finditer(text):  # ages that would contradict the new one
        st, en = _span(m)
        v = _value(m)
        if st in spans or v > 89:
            continue
        if _VITAL_BEFORE.search(text[max(0, st - 30) : st]) or re.match(
            r"\s*(?:/|ft\b|feet\b)", text[en : en + 6]
        ):
            continue  # "BP at 85/50", "sats at 88"
        if v == age:
            return text  # the same age, in a form that would not move
        if _is_relatives(text, st, en):
            near = text[max(0, st - 40) : st] + " " + _sentence_before(text, st)
            if _CHILD.search(near) and v >= new:
                return text  # a child as old as the new age
            if (
                _ELDER.search(near)
                and v <= new
                and not re.search(r"(?i)\b(?:at|died|passed|deceased|since|when|by)\b", near)
            ):
                return text  # a parent as young as the new age
            continue
        if new <= v:
            return text  # a past age or duration above the new age
        past = True
    if past and _DURATION.search(text):
        return text  # "35 years ago at age 35"
    out, last = [], 0
    for st in sorted(spans):
        piece = text[last:st]
        vowel = str(new).startswith("8") or new == 18  # "an 87 yo", "a 62 yo"
        piece = re.sub(
            r"\b([Aa])n?(\s+)$", lambda x: x.group(1) + ("n" if vowel else "") + x.group(2), piece
        )
        out.append(piece)
        out.append(str(new))
        last = spans[st]
    out.append(text[last:])
    return "".join(out)


def age_specific_count(notes) -> int:
    """For Step 5: how many notes name something tied to age, so the swap skips them."""
    return sum(bool(_AGE_SPECIFIC.search(t)) for t in notes)
