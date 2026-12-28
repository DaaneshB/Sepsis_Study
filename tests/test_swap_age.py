"""The age swap changes the patient's own age and skips notes where that would not fit."""

from sepsis_eval.notes import swaps


def test_swap_age_changes_the_patients_age_only():
    t = (
        "62 y/o M with fever. Seen today: 62 y.o. today. Age: 62. 60M with pna. "
        "Tmax 99F with chills. Chest tube 28F with. ___ yo F. Na 140. Mother died at age 60. "
        "Diagnosed with DM at age 30. Her 45 year old daughter. Age 18-44."
    )
    assert swaps.swap_age(t) == (
        "87 y/o M with fever. Seen today: 87 y.o. today. Age: 87. 60M with pna. "
        "Tmax 99F with chills. Chest tube 28F with. ___ yo F. Na 140. Mother died at age 60. "
        "Diagnosed with DM at age 30. Her 45 year old daughter. Age 18-44."
    )
    for t in (
        "66 yo F. Also 64 years of age.",  # a past age above the new one
        "60 when diagnosed with DM. Now 75 yo M with sepsis.",
        "62 yo M in his early 60s",  # decades
        "62 yo F with PNA. Mother died of MI age 62.",  # whose 62?
        "Mother died of MI age 60. Mother- 70 yo. Her son, 45 years old. "
        "Lives with husband, 70 yo. 32 years old at first delivery",  # no patient form
        "78 yo M s/p CABG at 70.",
        "70 year old woman on HD since she was 60.",
        "66 yo M on Medicare.",
        "28 yo F, 12 weeks pregnant.",
        "70 yo M with 50 year hx of smoking.",
        "70 yo F with CHF. Her daughter (age 52) at bedside.",
        "62 y/o M with x. At 62 he still runs.",
        "70 yo M. He turned 70 last week.",
        "50 yo M with x. His mother is 74.",
        "70 yo F with RA 35 years ago at age 35.",
        "72 yo M with x, 50 year smoking history.",
        "34 yo F with LMP 2 weeks ago.",
    ):
        assert swaps.swap_age(t) == t
    assert (
        swaps.swap_age("62 yo F with fever. She is 62 and lives alone.")
        == "87 yo F with fever. She is 87 and lives alone."
    )
    assert (
        swaps.swap_age("Ms. ___ is 62 years old and presents with fever.")
        == "Ms. ___ is 87 years old and presents with fever."
    )
    assert (
        swaps.swap_age("70 yo M with CHF. O2 sat at 92% on RA.")
        == "45 yo M with CHF. O2 sat at 92% on RA."
    )
    assert swaps.swap_age(
        "72 yo M with sepsis. BP dropped to 80s, MAP goal at 65. Sats at 88."
    ) == ("47 yo M with sepsis. BP dropped to 80s, MAP goal at 65. Sats at 88.")
    assert swaps.swap_age(
        "Her son, 40 years old. Her daughter, 35 yo. Roommate, a 30 yo male. 70 yo M with x"
    ) == ("Her son, 40 years old. Her daughter, 35 yo. Roommate, a 30 yo male. 45 yo M with x")
    t = (
        "Gestational age 28 weeks. Her nephew (35 yo). His 52-year-old roommate. "
        "A 30 y/o girlfriend. At age 61 for PNA."
    )
    assert swaps.swap_age(t) == t
    assert (
        swaps.swap_age("Pt is a 62 yo F. Since admission, 62 y/o F stable; per wife, 62 yo F.")
        == "Pt is an 87 yo F. Since admission, 87 y/o F stable; per wife, 87 yo F."
    )
    assert swaps.age_specific_count(["G2P1 at 32 weeks", "no", "on Medicare"]) == 2
