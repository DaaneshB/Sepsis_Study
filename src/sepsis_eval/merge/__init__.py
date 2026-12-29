"""Combine finished runs into one results folder that holds totals only.

validation    check that the runs are complete and comparable
tables        metrics per model, outcome, arm, and note version
paired_tests  McNemar tests between models and between arms
flips         how many answers changed after each demographic swap
records       keep single notes out of the folder
reports       the Markdown tables and the folder's README
figures       calibration plots, metric bars, and McNemar maps
ledger        allow only one shared results folder per test set
pipeline      run all of the above in order
"""

from .flips import swap_flips
from .ledger import answers_hash, fingerprint, record_final
from .paired_tests import add_holm, mcnemar_arms, mcnemar_models
from .pipeline import merge
from .records import assert_no_row_data, shareable_manifest
from .reports import headline_markdown, mcnemar_markdown
from .tables import common_items, death_by_sepsis
from .validation import ValidationReport, validate

__all__ = [
    "ValidationReport",
    "add_holm",
    "answers_hash",
    "assert_no_row_data",
    "common_items",
    "death_by_sepsis",
    "fingerprint",
    "headline_markdown",
    "mcnemar_arms",
    "mcnemar_markdown",
    "mcnemar_models",
    "merge",
    "record_final",
    "shareable_manifest",
    "swap_flips",
    "validate",
]
