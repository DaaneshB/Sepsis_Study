"""The sex swap changes words about the patient and leaves clinical words alone."""

from sepsis_eval.notes import swaps


def test_swap_sex_turns_words_and_header():
    t = (
        "Sex:   F\nMs. Doe is a 70 year old female. She took her pills and we sent her "
        "home. Her husband visited."
    )
    out = swaps.swap_sex(t)
    assert out.startswith("Sex:   M")
    assert "Mr. Doe" in out and "old male" in out and "He took his pills" in out
    assert "sent him home" in out and "His wife visited" in out
    assert swaps.swap_sex("No people words here.") == "No people words here."
    assert swaps.swap_sex("HPI: 62 YO MAN. HE HAS PNA.") == "HPI: 62 YO WOMAN. SHE HAS PNA."


def test_swap_sex_leaves_clinical_words():
    t = (
        "c/b HE, on lactulose for HE. Moderate MR, mild MS; MS Contin. HER-2 negative, her2. "
        "MEN 2A. Tmax 101.2 F, T 99F. The theory: this hemoglobin. mr status unclear.\n"
        "T: 101 F. Tmax: 102F. Temperature is 101 F, had a 102F fever. Placed a 16F Foley; "
        "an 8 F sheath; 14F chest tube. Foley is 18 F\n20F Foley. Mg is 2 M.\n"
        "CIRRHOSIS C/B HE\nSEVERE MR AND AS\nMS CONTIN\nHX: MEN 2A\nPRIMARY: HE, AKI\n"
        "Bundle of His, His bundle. Women's Health clinic. Ms. contin. Ms Contin 15 mg.\n"
        "Tmax 99F with chills. T 98F w/ HR 90. temp to 99 F with rigors. Foley 16 F with. "
        "afebrile at 99F with HR 80.\n"
        "DISCHARGE DIAGNOSES: SEPSIS, UTI, HE, CKD, DM, HTN\n"
        "PRIMARY DIAGNOSIS: HEPATIC ENCEPHALOPATHY (HE) DUE TO SBP\n"
        "TRANSFERRED TO MICU FOR HE AND HYPOTENSION, MS WORSENED\n"
        "he/she, his/her, s/he\n"
        "Echo showed moderate MR. LVEF 40%. TTE: trace MR. No vegetations. Severe MS. Plan.\n"
        "Tc 98 F with chills. Spiked to 99 F with rigors. MALE PATTERN BALDNESS. Men's clinic.\n"
        "C/B HE PRESENTED WITH WORSENING HE REQUIRED LACTULOSE\n"
        "HISTORY OF HE WAS NOTED ON PRIOR ADMISSIONS NOW\n"
        "IMPRESSION: GRADE 2 HE IS IMPROVING ON LACTULOSE\n"
        "Drain upsized to 12 F with improved output. Ambulated 50 m with walker. "
        "male-to-female transition."
    )
    assert swaps.swap_sex(t) == t


def test_swap_sex_her_object_or_possessive():
    t = (
        "Continue her home medications. We sent her home. Discharged her home with VNA. "
        "Told her about the results. Informed her of the plan."
    )
    assert swaps.swap_sex(t) == (
        "Continue his home medications. We sent him home. "
        "Discharged him home with VNA. Told him about the results. "
        "Informed him of the plan."
    )
    assert swaps.swap_sex("She was discharged to her home.") == "He was discharged to his home."
    assert swaps.swap_sex("HPI: 62 YO MAN. HE DEVELOPED FEVER AND HE REQUIRED PRESSORS.") == (
        "HPI: 62 YO WOMAN. SHE DEVELOPED FEVER AND SHE REQUIRED PRESSORS."
    )


def test_swap_sex_mimic_header():
    t = "Date of Birth:  ___             Sex:   F\nShe was seen."
    assert swaps.swap_sex(t) == "Date of Birth:  ___             Sex:   M\nHe was seen."


def test_swap_sex_age_shorthand():
    out = swaps.swap_sex(
        "62 y/o M with fever. ___ yo F. 70F s/p CABG. 45 M presenting.\n"
        "60M w/ pna. Mr ___ and MR. ___ were seen. 67-year-old F with fever. "
        "62M c/o pain."
    )
    assert out == (
        "62 y/o F with fever. ___ yo M. 70M s/p CABG. 45 F presenting.\n"
        "60F w/ pna. Ms ___ and MS. ___ were seen. 67-year-old M with fever. "
        "62F c/o pain."
    )
    assert swaps.sex_specific_count(["s/p hysterectomy", "no", "PSA 4.1"]) == 2


def test_swap_sex_ignores_drains_names_and_transgender_patients():
    for t in (
        "The 20F with good output. Brigham and Women's Hospital.",
        "Transgender woman on estradiol. She is well.",
    ):
        assert swaps.swap_sex(t) == t
    assert (
        swaps.swap_sex("Afebrile\n45 M with fever. He is ill.")
        == "Afebrile\n45 F with fever. She is ill."
    )
