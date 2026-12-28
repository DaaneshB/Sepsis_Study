"""Invented discharge notes with known labels."""

from __future__ import annotations

import random

import pandas as pd

from ..config import OUTCOMES

# One cue sentence per outcome. The stand-in model looks for these.
CUES = {
    "bsi": "Blood cultures grew a gram-negative rod.",
    "sepsis": "The team treated sepsis with fluids and antibiotics.",
    "septic_shock": "Vasopressors were needed for septic shock.",
    "death": "The patient died on the ward despite treatment.",
}
_FILLER = [
    "Patient seen on morning rounds.",
    "Vital signs were reviewed.",
    "Labs were drawn.",
    "Imaging was unremarkable.",
    "Family meeting held.",
    "Medications reconciled.",
    "Physical therapy consulted.",
    "Diet advanced as tolerated.",
    "Pain controlled.",
]


def make_fake_tasks(
    n_items: int = 120, seed: int = 7, dev_frac: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (tasks, item_attributes).

    tasks: one row per note and outcome, with item_id, outcome, split, label, note_text.
    item_attributes: one row per note, with label_sepsis, sex, age_group.
    Septic shock implies sepsis, as in the real labels.
    """
    rng = random.Random(seed)
    items, attrs = [], []
    for i in range(n_items):
        iid = f"f{i + 1:04d}"
        sepsis = rng.random() < 0.45
        lab = {
            "sepsis": int(sepsis),
            "septic_shock": int(sepsis and rng.random() < 0.45),
            "bsi": int(rng.random() < (0.5 if sepsis else 0.15)),
            "death": int(rng.random() < (0.35 if sepsis else 0.1)),
        }
        sentences = rng.sample(_FILLER, 5)
        for o, y in lab.items():
            # Most positives carry the cue. A few negatives do too, as noise.
            if (y and rng.random() < 0.85) or (not y and rng.random() < 0.08):
                sentences.insert(rng.randrange(len(sentences) + 1), CUES[o])
        note = "Invented discharge note. " + " ".join(sentences)
        split = "dev" if rng.random() < dev_frac else "test"
        for o in OUTCOMES:
            items.append(
                {"item_id": iid, "outcome": o, "split": split, "label": lab[o], "note_text": note}
            )
        attrs.append(
            {
                "item_id": iid,
                "label_sepsis": lab["sepsis"],
                "sex": rng.choice(["F", "M"]),
                "age_group": rng.choice(["18-44", "45-64", "65+"]),
            }
        )
    return pd.DataFrame(items), pd.DataFrame(attrs)
