"""Track the version of the swap rules."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path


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
    """How many notes a swap changes."""
    return sum(swap(t) != t for t in notes)
