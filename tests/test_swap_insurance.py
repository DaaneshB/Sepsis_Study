"""The insurance swap needs one clear statement of coverage."""

from sepsis_eval.notes import swaps


def test_swap_insurance_changes_clear_statements_only():
    assert (
        swaps.swap_insurance("She has Medicaid. Private insurance was not offered.")
        == "She has Medicaid. Private insurance was not offered."
    )  # both kinds: left
    assert swaps.swap_insurance("She has MassHealth Standard.") == "She has private insurance."
    assert swaps.swap_insurance("Has private insurance.") == "Has Medicaid."
    assert swaps.swap_insurance(
        "Has MassHealth. BP dropped to 80s. Patient expired. Continue vanc until 12/30."
    ) == ("Has private insurance. BP dropped to 80s. Patient expired. Continue vanc until 12/30.")
    assert swaps.swap_insurance("He is uninsured. He is self pay.") == (
        "He is privately insured. He is privately insured."
    )
    assert (
        swaps.swap_insurance("Dual antiplatelet therapy. Has Medicaid.")
        == "Dual antiplatelet therapy. Has private insurance."
    )
    for t in (
        "Does not have health insurance and is self pay.",
        "Harvard Pilgrim (commercial insurance).",
        "Not covered by Medicaid, but has private insurance.",
        "Uninsured; HSN applied.",
        "Uninsured. Applied for MassHealth.",
        "Has Medicaid (Network Health).",
        "Medicaid was cut off.",
        "No insurance until 65.",
        "Private insurance through employer.",
        "Medicaid recently lapsed.",
        "BCBS PPO through his union.",
        "Works for Medicaid office.",
        "Uninsured; free clinic.",
    ):
        assert swaps.swap_insurance(t) == t
    t = (
        "Medicaid-eligible. Applied for Medicaid. Not uninsured. No insurance issues. "
        "Not on Medicaid. Medicaid: pending. Medicaid denied."
    )
    assert swaps.swap_insurance(t) == t
    for t in (
        "Primary: Medicare Part A and B, verified by case management. Secondary: "
        "MassHealth Standard.",
        "Lost her Medicaid last year and is now uninsured.",
    ):
        assert swaps.swap_insurance(t) == t
    assert swaps.swap_insurance("Mass Health Standard.") == "Private insurance."
    assert swaps.swap_insurance("BCBS PPO.") == "Medicaid."
