"""Combine finished runs into one results folder that holds totals only.

validation    check that the runs are complete and comparable
tables        metrics per model, outcome, arm, and note version
paired_tests  McNemar tests between models and between arms
flips         how many answers changed after each demographic swap
privacy       hide every small count, and anything that would reveal one
reports       the Markdown tables and the folder's README
figures       calibration plots, metric bars, and McNemar maps
ledger        allow only one shared results folder per test set
pipeline      run all of the above in order
"""

from .flips import NOT_TESTED_RULE, shareable_flips, swap_flips
from .ledger import answers_hash, fingerprint, record_final
from .paired_tests import add_holm, mcnemar_arms, mcnemar_models
from .pipeline import merge
from .privacy import DROP_FROM_EXPORT, EXPORT_COUNTS, WITHHELD, shareable, shareable_pairs
from .reports import headline_markdown, mcnemar_markdown
from .tables import (
    common_items,
    death_by_sepsis,
    mark_truncation_hiding,
    reference_variants,
    shared_cut_flag,
)
from .validation import ValidationReport, validate

__all__ = [
    "DROP_FROM_EXPORT",
    "EXPORT_COUNTS",
    "NOT_TESTED_RULE",
    "ValidationReport",
    "WITHHELD",
    "add_holm",
    "answers_hash",
    "common_items",
    "death_by_sepsis",
    "fingerprint",
    "headline_markdown",
    "mark_truncation_hiding",
    "mcnemar_arms",
    "mcnemar_markdown",
    "mcnemar_models",
    "merge",
    "record_final",
    "reference_variants",
    "shareable",
    "shareable_flips",
    "shareable_pairs",
    "shared_cut_flag",
    "swap_flips",
    "validate",
]
