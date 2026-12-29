"""Two checks on the test-set notes that need Python: token counts and section headings."""

from __future__ import annotations

import pandas as pd

from ..notes.sections import OUTCOME_SECTIONS, removed_share, split_sections
from ..small_cells import is_small
from .tables import SMALL


def check_test_notes(
    dev: pd.Series, test: pd.Series, tokenizers: dict, limits: dict[str, int], cap: int
) -> dict[str, pd.DataFrame]:
    """{title: table}.

    dev, test: the text of each note once. tokenizers: {model key: tokenizer, or the error that
    stopped it from loading}. limits: {model key: the longest input the model takes}.

    The headings are checked on dev only, because the rules that find them may still change.
    """
    return {
        "Notes over a model's limit": _long_notes(pd.concat([dev, test]), tokenizers, limits, cap),
        "Outcome sections found in the dev notes": _sections(dev),
    }


def _long_notes(notes: pd.Series, tokenizers: dict, limits: dict, cap: int) -> pd.DataFrame:
    rows = []
    for key, tokenizer in tokenizers.items():
        row = {"Model": key, "Notes": f"{len(notes):,}"}
        if isinstance(tokenizer, Exception):
            text = f"not counted: {type(tokenizer).__name__}"
            rows.append(row | {"Longest input": f"{limits[key]:,}", "Over it": text, "Cut": text})
            continue
        n = notes.map(lambda t, tok=tokenizer: len(tok.encode(t, add_special_tokens=False)))
        rows.append(
            row
            | {
                "Longest input": f"{limits[key]:,}",
                "Over it": _to_ten(int((n > limits[key]).sum())),
                "Cut": _to_ten(int((n > cap).sum())),
            }
        )
    return pd.DataFrame(rows).rename(columns={"Cut": f"Over the study's {cap:,}-token cap"})


def _to_ten(n: int) -> str:
    """Rounded to 10, so that two models' counts do not differ by a small number of notes."""
    if n == 0:
        return "0"
    return SMALL if is_small(n) else f"about {round(n, -1):,}"


def _sections(notes: pd.Series) -> pd.DataFrame:
    found = [{name for name, _ in split_sections(t)} for t in notes]
    rows = [(h, sum(h in names for names in found)) for h in OUTCOME_SECTIONS]
    shares = notes.map(removed_share)
    rows += [
        ("None of them", sum(not names & set(OUTCOME_SECTIONS) for names in found)),
        ("Over half of the note is removed", int((shares > 0.5).sum())),
    ]
    total = len(notes)
    out = []
    for name, n in rows:
        if is_small(n):
            text = SMALL
        elif is_small(total - n):
            text = f"all but {SMALL}"
        else:
            text = f"{n:,} ({n / total:.1%})"
        out.append((name, text))
    out.append(("Share of a note that is removed, median", f"{shares.median():.1%}"))
    return pd.DataFrame(out, columns=["Section", f"Of {total:,} dev notes"])
