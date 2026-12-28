"""Demographic swap test (Step 7): the same note with its sex, race, age, or insurance changed.

If a model's answer changes with the swap, something other than the clinical story moved it.
The design follows Zhou, Di Eugenio, and Cheng. Each swap leaves a note alone when the change
would be unclear or would contradict the rest of the note. The files below list the rules
and known limits of each swap.
"""

from .age import age_specific_count, swap_age
from .insurance import swap_insurance
from .race import swap_race
from .rules import changed_count, eda_count, rules_hash, stale_rules
from .sex import sex_specific_count, swap_sex

__all__ = [
    "age_specific_count",
    "changed_count",
    "eda_count",
    "rules_hash",
    "sex_specific_count",
    "stale_rules",
    "swap_age",
    "swap_insurance",
    "swap_race",
    "swap_sex",
]
