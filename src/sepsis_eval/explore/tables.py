"""The Step 5 tables, from the raw counts of sql/08_explore.sql, with small counts hidden.

A count of 1 to 10 shows as "<11". One that leaves 1 to 10 stays on the other side is withheld.
The rows of a group add up to a known total. When one of them is hidden, the smallest other row is
withheld too, so that subtraction does not give the hidden count back.
"""

from __future__ import annotations

import pandas as pd

from ..config import OUTCOMES
from ..small_cells import is_small

SMALL, WITHHELD = "<11", "withheld"
OUTCOME_NAMES = {
    "bsi": "Bloodstream infection",
    "sepsis": "Sepsis",
    "septic_shock": "Septic shock",
    "death": "Death in hospital",
}
LAST_BIN = 5000
BIN_WIDTH = 250


def make_tables(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{title: table}, ready to show. raw: part, grp, item, metric, value."""
    raw = raw.assign(value=pd.to_numeric(raw["value"]).fillna(0).astype(int))

    def part(name: str) -> pd.DataFrame:
        rows = raw[raw["part"] == name]
        wide = rows.pivot(index=["grp", "item"], columns="metric", values="value")
        return wide.fillna(0).astype(int).reset_index()

    return {
        "Patients and outcomes": _outcomes(part("outcomes")),
        "Note types": _note_types(part("note_types")),
        "Words per note": _histogram(part("histogram")),
        "Note length and structure by first service": _length(part("length")),
        "Data quality": _quality(part("quality")),
        "Give-away words": _giveaways(part("giveaways")),
    }


def hide_small(counts: pd.Series, totals: pd.Series | None = None) -> pd.Series:
    """Counts as text, for rows that add up to a known total.

    totals: the size of each row, when `counts` is a part of it.
    """
    small = counts.map(is_small)
    rest_small = counts.map(lambda n: False)
    if totals is not None:
        rest_small = (totals - counts).map(is_small)
    text = counts.map("{:,}".format).mask(rest_small, WITHHELD).mask(small, SMALL)
    hidden = small | rest_small
    others = counts[~hidden & (counts > 0)]
    if hidden.any() and not others.empty:
        text[others.idxmin()] = WITHHELD
    return text


def with_share(text: pd.Series, counts: pd.Series, totals: pd.Series) -> pd.Series:
    """Add a percentage to each count that is shown."""
    share = (100 * counts / totals.where(totals > 0)).map("{:.1f}%".format)
    shown = ~text.isin([SMALL, WITHHELD])
    return text.where(~shown, text + " (" + share + ")")


def _outcomes(d: pd.DataFrame) -> pd.DataFrame:
    order = ["All", "Age", "Sex", "Race", "Insurance", "First service"]
    d = d.sort_values(["grp", "stays"], key=lambda s: s.map(order.index) if s.name == "grp" else -s)
    out = []
    for _, g in d.groupby("grp", sort=False):
        stays = hide_small(g["stays"])
        row = pd.DataFrame({"Group": g["grp"], "Value": g["item"], "Stays": stays})
        for o in OUTCOMES:
            text = with_share(hide_small(g[o], g["stays"]), g[o], g["stays"])
            row[OUTCOME_NAMES[o]] = text.mask(stays.isin([SMALL, WITHHELD]), WITHHELD)
        out.append(row)
    return pd.concat(out, ignore_index=True)


def _note_types(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"Note type": d["grp"], "Which notes": d["item"], "Notes": d["notes"].map(_one)}
    )


def _histogram(d: pd.DataFrame) -> pd.DataFrame:
    start = d["item"].astype(int)
    d = d.assign(start=start).sort_values("start").reset_index(drop=True)
    words = d["start"].map(
        lambda s: f"{s:,} or more" if s >= LAST_BIN else f"{s:,} to {s + BIN_WIDTH - 1:,}"
    )
    return pd.DataFrame({"Words": words, "Notes": hide_small(d["notes"])})


def _length(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("notes", ascending=False).reset_index(drop=True)
    notes = hide_small(d["notes"])
    out = pd.DataFrame({"First service": d["item"], "Notes": notes})
    out["Words, median"] = d["words_median"].map("{:,}".format)
    out["Words, middle half"] = (
        d["words_p25"].map("{:,}".format) + " to " + d["words_p75"].map("{:,}".format)
    )
    out["Headings, median"] = d["headings_median"].astype(str)
    services = d["item"] != "All stays"
    for column, title in (
        ("has_course", "Has a hospital course"),
        ("has_diagnosis", "Has a discharge diagnosis"),
    ):
        # "All stays" is the total, so it takes no part in hiding one row to protect another.
        text = pd.concat(
            [
                hide_small(d.loc[keep, column], d.loc[keep, "notes"])
                for keep in (~services, services)
            ]
        )
        out[title] = with_share(text.sort_index(), d[column], d["notes"])
    hidden = notes.isin([SMALL, WITHHELD])
    out.loc[hidden, out.columns[2:]] = WITHHELD
    return out


def _quality(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Where": d["grp"], "Check": d["item"], "Count": d["n"].map(_one)})


def _giveaways(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Outcome": d["grp"].map(OUTCOME_NAMES), "Label": d["item"]})
    out["Notes"] = d["notes"].map(_one)
    text = d["says_it"].map("{:,}".format)
    text = text.mask((d["notes"] - d["says_it"]).map(is_small), WITHHELD)
    text = text.mask(d["says_it"].map(is_small), SMALL)
    out["Notes that say it"] = with_share(text, d["says_it"], d["notes"])
    out["_order"] = d["grp"].map(list(OUTCOMES).index)
    out = out.sort_values(["_order", "Label"], ascending=[True, False])
    return out.drop(columns="_order").reset_index(drop=True)


def _one(n: int) -> str:
    """A count that is not part of a sum shown elsewhere."""
    return SMALL if is_small(n) else f"{n:,}"


def as_markdown(tables: dict[str, pd.DataFrame]) -> str:
    """Every table as Markdown, to copy into the report in one piece."""
    lines = []
    for title, df in tables.items():
        lines += [f"## {title}", "", "| " + " | ".join(df.columns) + " |"]
        lines.append("|" + "---|" * len(df.columns))
        lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
        lines.append("")
    return "\n".join(lines)
