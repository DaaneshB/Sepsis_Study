"""Track the swap rules, and count swapped notes for Step 5."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from ...small_cells import is_small


def rules_hash() -> str:
    """A hash of this folder's code, without comments and docstrings.

    Each run session records it. After a rule changes, a run is out of date until its model
    runs again. Only the notes whose swapped text changed are asked again.
    """
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                and ast.get_docstring(node, clean=False) is not None
            ):
                node.body = node.body[1:] or [ast.Pass()]
        h.update(ast.unparse(tree).encode())
    return h.hexdigest()[:12]


def stale_rules(manifest: dict) -> bool:
    """True when the run's latest session used other swap rules than this code."""
    for s in reversed(manifest.get("sessions", [])):
        if s.get("expected_key_list"):
            used = s.get("swap_rules")
            return used is not None and used != rules_hash()
    return False


def changed_count(notes, swap) -> int:
    """How many notes a swap changes. Show it with eda_count(n, total=len(notes))."""
    return sum(swap(t) != t for t in notes)


def eda_count(n: int, total: int | None = None) -> str:
    """A note count that is safe to share.

    "<11" when the count, or the rest (total - n), is 1 to 10. One marker covers both cases, so
    it gives neither count away. Count per outcome over the test-set notes only: a wider count
    minus `n_changed` in swap_flips.csv would give back the count for the other notes.
    """
    if is_small(n) or (total is not None and is_small(total - n)):
        return "<11"
    return str(n)
