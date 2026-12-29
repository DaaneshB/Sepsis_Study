"""The Step 5 tables, from the counts of sql/08_explore.sql."""

from __future__ import annotations

import pandas as pd

from ..config import OUTCOMES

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


def with_share(counts: pd.Series, totals: pd.Series) -> pd.Series:
    """Each count as text, with its percentage of the total."""
    share = (100 * counts / totals.where(totals > 0)).fillna(0)
    return counts.map("{:,}".format) + " (" + share.map("{:.1f}%".format) + ")"


def _outcomes(d: pd.DataFrame) -> pd.DataFrame:
    order = ["All", "Age", "Sex", "Race", "Insurance", "First service"]
    d = d.sort_values(["grp", "stays"], key=lambda s: s.map(order.index) if s.name == "grp" else -s)
    out = pd.DataFrame(
        {"Group": d["grp"], "Value": d["item"], "Stays": d["stays"].map("{:,}".format)}
    )
    for o in OUTCOMES:
        out[OUTCOME_NAMES[o]] = with_share(d[o], d["stays"])
    return out.reset_index(drop=True)


def _note_types(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"Note type": d["grp"], "Which notes": d["item"], "Notes": d["notes"].map("{:,}".format)}
    )


def _histogram(d: pd.DataFrame) -> pd.DataFrame:
    start = d["item"].astype(int)
    d = d.assign(start=start).sort_values("start").reset_index(drop=True)
    words = d["start"].map(
        lambda s: f"{s:,} or more" if s >= LAST_BIN else f"{s:,} to {s + BIN_WIDTH - 1:,}"
    )
    return pd.DataFrame({"Words": words, "Notes": d["notes"].map("{:,}".format)})


def _length(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("notes", ascending=False).reset_index(drop=True)
    out = pd.DataFrame({"First service": d["item"], "Notes": d["notes"].map("{:,}".format)})
    out["Words, median"] = d["words_median"].map("{:,}".format)
    out["Words, middle half"] = (
        d["words_p25"].map("{:,}".format) + " to " + d["words_p75"].map("{:,}".format)
    )
    out["Headings, median"] = d["headings_median"].astype(str)
    out["Has a hospital course"] = with_share(d["has_course"], d["notes"])
    out["Has a discharge diagnosis"] = with_share(d["has_diagnosis"], d["notes"])
    return out


def _quality(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"Where": d["grp"], "Check": d["item"], "Count": d["n"].map("{:,}".format)})


def _giveaways(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Outcome": d["grp"].map(OUTCOME_NAMES), "Label": d["item"]})
    out["Notes"] = d["notes"].map("{:,}".format)
    out["Notes that say it"] = with_share(d["says_it"], d["notes"])
    out["_order"] = d["grp"].map(list(OUTCOMES).index)
    out = out.sort_values(["_order", "Label"], ascending=[True, False])
    return out.drop(columns="_order").reset_index(drop=True)


def as_markdown(tables: dict[str, pd.DataFrame]) -> str:
    """Every table as Markdown, to copy into the report in one piece."""
    lines = []
    for title, df in tables.items():
        lines += [f"## {title}", "", "| " + " | ".join(df.columns) + " |"]
        lines.append("|" + "---|" * len(df.columns))
        lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
        lines.append("")
    return "\n".join(lines)
