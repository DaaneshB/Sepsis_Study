"""The race swap changes stated race only, never a color or a lab value."""

from sepsis_eval.notes import swaps


def test_swap_race_only_touches_stated_race():
    t = "Caucasian woman with black stools; African-American male roommate."
    out = swaps.swap_race(t)
    assert out.startswith("African American woman") and "black stools" in out
    assert "white male" in out
    assert swaps.changed_count([t, "no race here"], swaps.swap_race) == 1


def test_swap_race_person_words_and_mimic_forms():
    t = "white woman, Black man, 70 yo white male, black pt, black stools, white blood cells"
    assert swaps.swap_race(t) == (
        "Black woman, white man, 70 yo Black male, white pt, black stools, white blood cells"
    )
    assert swaps.swap_race("Race: Black or African American") == "Race: White"
    assert swaps.swap_race("Hispanic/Latino patient") == "White patient"
    assert swaps.swap_race("Race: White. pt is black. white males, WHITE MALE") == (
        "Race: Black. pt is white. Black males, BLACK MALE"
    )
    t = (
        "not Hispanic or Latino, non-Hispanic patient, Southeast Asian travel, Asian flush, "
        "white count, black eschar. Stool was black, guaiac positive. Wound base is black. "
        "Sputum was white. The urine was white. Patient was white, cold and clammy."
    )
    assert swaps.swap_race(t) == t
    assert swaps.swap_race("non-Hispanic white male; South Asian woman") == (
        "Black male; white woman"
    )
    assert swaps.swap_race("She is a Hispanic woman. A Caucasian man.") == (
        "She is a white woman. An African American man."
    )
    assert swaps.swap_race("She is Asian. AN AFRICAN AMERICAN MAN.") == "She is white. A WHITE MAN."


def test_counts_of_changed_notes_hide_small_numbers():
    assert swaps.eda_count(1) == "<11" and swaps.eda_count(0) == "0"
    assert swaps.eda_count(95, total=100) == "<11" and swaps.eda_count(50, 100) == "50"
