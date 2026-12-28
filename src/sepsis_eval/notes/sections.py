"""The note without the sections that state the answer.

MIMIC-IV discharge notes use fixed headings. This version removes the discharge diagnosis,
disposition, condition, and instructions, and keeps the clinical story. The hospital course
stays, so a note can still name sepsis or a death: report this version as "outcome sections
removed", not as free of leakage. Masking of death wording is not built.

When a heading counts:
- It is a known heading at the start of a line.
- Before the discharge medications, an outcome heading must stand alone on its line, because
  the hospital course can contain "Discharge condition: stable". After them, where MIMIC puts
  these sections, an inline heading counts too.
- An outcome section after the medications runs to the next outcome heading. An earlier one
  also ends at the next known heading.

Zhou, Di Eugenio, and Cheng also removed the discharge instructions, because they give the
outcome away. The headings were written from the published note layout, so Step 5 has to
check them on real notes with `outcome_section_share` and `removed_share`.
"""

from __future__ import annotations

import re

KNOWN_HEADINGS = (
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Medications",
    "Discharge Medication",
    "Discharge Meds",
    "Medications on Discharge",
    "Allergies",
    "Attending",
    "Service",
)


_MEDS_HEADINGS = {
    "discharge medications",
    "discharge medication",
    "discharge meds",
    "medications on discharge",
}


# The sections that state the outcome, and the spellings of each.
OUTCOME_SECTIONS = (
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
)


OUTCOME_SPELLINGS = {
    "Discharge Disposition": ("Discharge Disposition",),
    "Discharge Diagnosis": (
        "Discharge Diagnosis(es)",
        "Discharge Diagnoses",
        "Discharge Diagnosis",
        "Discharge Dx",
        "Final Diagnoses",
        "Final Diagnosis",
    ),
    "Discharge Condition": ("Discharge Condition",),
    "Discharge Instructions": ("Discharge Instructions", "Discharge Instruction"),
    "Followup Instructions": (
        "Followup Instructions",
        "Follow-up Instructions",
        "Follow up Instructions",
        "Followup Instruction",
    ),
}
_CANON = {sp.lower(): canon for canon, sps in OUTCOME_SPELLINGS.items() for sp in sps}
_ALL = (*KNOWN_HEADINGS, *_CANON)
_HEADING = re.compile(
    r"^[ \t]*("
    + "|".join(re.escape(h) for h in sorted(_ALL, key=len, reverse=True))
    + r")[ \t]*:(?P<rest>[^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)


REMOVED_MARKER = "[section removed]"


def _canonical(name: str) -> str:
    return _CANON.get(name.lower(), name)


def split_sections(text: str) -> list[tuple[str, str]]:
    """[(heading, section text)] in order. Text before the first heading has the heading "".

    Outcome headings are returned under their main spelling (OUTCOME_SECTIONS).
    """
    parts, last, last_name = [], 0, ""
    after_meds = False
    outcome_open = opened_early = False
    for m in _HEADING.finditer(text):
        name = m.group(1)
        alone = not m.group("rest").strip()
        if name.lower() in _CANON:
            # "Discharge Disposition: Expired" names the answer wherever it is written.
            if not (alone or after_meds or _canonical(name) == "Discharge Disposition"):
                continue
            name = _canonical(name)
            outcome_open = True
            opened_early = not after_meds
        else:
            if outcome_open and not opened_early:
                continue  # only another outcome heading ends this section
            outcome_open = False
            if name.lower() in _MEDS_HEADINGS:
                after_meds = True
        parts.append((last_name, text[last : m.start()]))
        last, last_name = m.start(), name
    parts.append((last_name, text[last:]))
    return [(name, body) for name, body in parts if body or name]


def remove_outcome_sections(text: str) -> str:
    """The note with each outcome section replaced by a short marker."""
    drop = {h.lower() for h in OUTCOME_SECTIONS}
    out = []
    for name, body in split_sections(text):
        if name.lower() in drop:
            out.append(f"{name}: {REMOVED_MARKER}\n")
        else:
            out.append(body)
    return "".join(out)


def removed_share(text: str) -> float:
    """Share of the note's characters that are removed.

    For Step 5: a note that loses most of its text means a heading rule cuts too much.
    """
    if not text:
        return 0.0
    drop = {h.lower() for h in OUTCOME_SECTIONS}
    gone = sum(len(body) for name, body in split_sections(text) if name.lower() in drop)
    return gone / len(text)


def outcome_section_share(notes) -> dict[str, float]:
    """For Step 5: the share of notes in which each outcome section was found."""
    notes = list(notes)
    if not notes:
        return {}
    found = {h: 0 for h in OUTCOME_SECTIONS}
    for t in notes:
        names = {n.lower() for n, _ in split_sections(t)}
        for h in OUTCOME_SECTIONS:
            found[h] += h.lower() in names
    return {h: c / len(notes) for h, c in found.items()}
