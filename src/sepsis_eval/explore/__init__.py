"""Describe the notes before any model reads them (Step 5)."""

from .plots import word_histogram
from .tables import as_markdown, make_tables
from .note_checks import check_test_notes

__all__ = ["as_markdown", "check_test_notes", "make_tables", "word_histogram"]
