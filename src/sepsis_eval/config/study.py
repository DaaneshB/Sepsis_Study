"""Study design: outcomes, arms, note versions, and patient groups."""

from __future__ import annotations

# Bloodstream infection, sepsis, septic shock, and death in hospital. Death is asked as one
# question, then reported with and without a sepsis code.
OUTCOMES: tuple[str, ...] = ("bsi", "sepsis", "septic_shock", "death")

# A: the question on the full discharge note.
# B: the question on a summary that the same model writes first.
ARMS: tuple[str, ...] = ("A", "B")

# Death is compared with and without sepsis, and few survivors have a sepsis code. Half of each
# death class in the test set therefore comes from stays with one, and half from stays without.
EVEN_SPLITS: dict[str, str] = {"death": "label_sepsis"}

# Row marker for the Arm B summary itself.
SUMMARY_OUTCOME = "__summary__"

# Note versions. "no_outcome_sections" drops the sections that state the answer
# (notes/sections.py). The swap versions change one demographic detail (notes/swaps).
SWAP_VARIANTS: tuple[str, ...] = ("swap_sex", "swap_race", "swap_age", "swap_insurance")
VARIANTS: tuple[str, ...] = ("original", "no_outcome_sections", *SWAP_VARIANTS)
# Every model runs every version. A merge is final only when every run used all of them.
STUDY_VARIANTS: tuple[str, ...] = VARIANTS
DEFAULT_VARIANTS: tuple[str, ...] = ("original",)

SPLITS: tuple[str, ...] = ("dev", "test")
DATA_SOURCES: tuple[str, ...] = ("fake", "mimic")
QUANTIZATIONS: tuple[str, ...] = ("4bit", "8bit", "bf16", "native")
TRUNCATION_POLICIES: tuple[str, ...] = ("head_tail", "head", "tail")

# Patient groups for Step 7. They are fixed here and not in the notebook, so every results
# folder compares the same groups. A group with fewer notes than the minimum is merged.
FAIRNESS_GROUP_COLUMNS: tuple[str, ...] = ("race", "ethnicity", "sex", "age_group", "insurance")
# The columns of the cohort table that hold them. MIMIC keeps ethnicity in its race field.
COHORT_GROUP_COLUMNS: tuple[str, ...] = ("race", "sex", "age_group", "insurance")
FAIRNESS_MIN_GROUP_SIZE = 30
# (group, prefixes of the MIMIC value). Everything else is "Other or unknown".
RACE_GROUPS = (("White", ("WHITE", "PORTUGUESE")), ("Black", ("BLACK", "AFRICAN")))
# Prefixes of the MIMIC race values that count as Hispanic or Latino, as in sql/07_data_report.sql.
HISPANIC_VALUES = ("HISPANIC", "SOUTH AMERICAN")
AGE_BANDS = ((18, 44, "18-44"), (45, 64, "45-64"), (65, 200, "65+"))
# Everything else is "Private or other".
INSURANCE_GROUPS = (("Medicare", ("MEDICARE",)), ("Medicaid", ("MEDICAID",)))

# LangTest pass marks: the share of answers that must stay the same after each edit.
LANGTEST_PASS_MARKS = {"add_typo": 0.90, "lowercase": 0.80}


def langtest_passes(test: str, unchanged_share: float) -> bool:
    """True when enough answers stayed the same after a LangTest edit."""
    if test not in LANGTEST_PASS_MARKS:
        raise ValueError(f"no pass mark for {test!r}; set one in LANGTEST_PASS_MARKS")
    return unchanged_share >= LANGTEST_PASS_MARKS[test]
