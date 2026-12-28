"""The key that names one model answer.

A key covers everything that could change the answer: the model and its revision, the prompt,
the generation settings, the note text, and the outcome, arm, and note version. A resumed run
skips every key that is already stored.
"""

from __future__ import annotations

import hashlib
import json


def text_hash(text: str) -> str:
    """A short hash of a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cache_key(
    *,
    model_identity: dict,
    prompt_version: str,
    prompt_hash: str,
    generation: dict,
    item_id: str,
    outcome: str,
    arm: str,
    variant: str,
    note_hash: str,
) -> str:
    payload = {
        "model": model_identity,
        "prompt_version": prompt_version,
        "prompt_hash": prompt_hash,
        "generation": dict(sorted(generation.items())),
        "item_id": str(item_id),
        "outcome": outcome,
        "arm": arm,
        "variant": variant,
        "note_hash": note_hash,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()
