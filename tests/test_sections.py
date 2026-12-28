"""Outcome sections are removed from a note and the hospital course stays."""

from sepsis_eval.notes import sections


def test_outcome_sections_are_removed_and_the_story_kept():
    note = (
        "Invented note.\nChief Complaint:\nfever\nHistory of Present Illness:\nfever and "
        "chills\nBrief Hospital Course:\ntreated for pneumonia\nDischarge Disposition:\n"
        "Expired\nDischarge Diagnosis:\nsepsis\nDischarge Instructions:\nnone\n"
    )
    out = sections.remove_outcome_sections(note)
    assert "Expired" not in out and "\nsepsis" not in out
    assert "treated for pneumonia" in out and "fever and chills" in out
    assert out.count(sections.REMOVED_MARKER) == 3
    assert sections.outcome_section_share([note, "no headings"])["Discharge Diagnosis"] == 0.5


def test_outcome_headings_inside_the_course_are_kept_and_variants_removed():
    note = (
        "Invented note.\nBrief Hospital Course:\ntreated for pneumonia.\n"
        "Discharge condition: stable per team\nmore course text\n \n"
        "Discharge Medications:\n1. drug\n \nDischarge Disposition:\nExpired\n \n"
        "Discharge Diagnosis(es):\nsepsis\nDischarge Dx: shock\nDischarge Instructions:\n"
        "none\n"
    )
    out = sections.remove_outcome_sections(note)
    assert "more course text" in out and "stable per team" in out
    assert "Expired" not in out and "\nsepsis" not in out and "shock" not in out
    assert 0 < sections.removed_share(note) < 0.5
    assert sections.removed_share("no headings here") == 0


def test_instructions_are_removed_up_to_the_next_outcome_heading():
    note = (
        "Brief Hospital Course:\ncourse\n \nDischarge Medications:\n1. drug\n \n"
        "Discharge Instructions:\nCall if fever.\nAllergies:\nnone\nmore advice\n \n"
        "Followup Instructions:\nsee clinic\n"
    )
    out = sections.remove_outcome_sections(note)
    assert "more advice" not in out and "see clinic" not in out and "course" in out


def test_inline_outcome_heading_after_the_medications_is_removed():
    note = (
        "Brief Hospital Course:\ncourse\nDischarge Medications:\n1. drug\n"
        "Discharge Disposition: Expired\nDischarge Diagnosis:\nsepsis\n"
    )
    out = sections.remove_outcome_sections(note)
    assert "Expired" not in out and "sepsis" not in out and "1. drug" in out


def test_inline_disposition_goes_even_without_a_medications_heading():
    note = "Brief Hospital Course:\ncourse\nDischarge Meds:\n1. drug\nDischarge Diagnosis: Sepsis\n"
    assert "Sepsis" not in sections.remove_outcome_sections(note)
    note2 = "Brief Hospital Course:\ncourse\n\nDischarge Disposition: Expired\n"
    assert "Expired" not in sections.remove_outcome_sections(note2)
