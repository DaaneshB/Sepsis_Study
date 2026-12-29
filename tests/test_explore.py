"""Step 5 tables: the numbers are right, small ones included."""

from __future__ import annotations

import pandas as pd

from sepsis_eval import explore

LABELS = ("bsi", "sepsis", "septic_shock", "death")


def raw_counts() -> pd.DataFrame:
    """Rows as sql/08_explore.sql returns them, for 1,000 invented stays."""
    rows = []

    def add(part, grp, item, **metrics):
        rows.extend((part, grp, item, m, v) for m, v in metrics.items())

    add("outcomes", "All", "All stays", stays=1000, bsi=100, sepsis=200, septic_shock=60, death=80)
    add("outcomes", "Sex", "F", stays=600, bsi=60, sepsis=120, septic_shock=55, death=50)
    add("outcomes", "Sex", "M", stays=400, bsi=40, sepsis=80, septic_shock=5, death=30)
    add("outcomes", "Race", "White", stays=700, bsi=70, sepsis=140, septic_shock=30, death=50)
    add("outcomes", "Race", "Black", stays=292, bsi=28, sepsis=55, septic_shock=28, death=28)
    add("outcomes", "Race", "Asian", stays=8, bsi=2, sepsis=5, septic_shock=2, death=2)
    for name, n in (("Discharge", 1005), ("Radiology", 3000)):
        add("note_types", name, "All of MIMIC-IV-Note", notes=n)
    for start, n in ((0, 20), (250, 975), (5000, 5)):
        add("histogram", "words", str(start), notes=n)
    for item, n in (("All stays", 1000), ("MED", 700), ("SURG", 300)):
        add("length", "First service", item, notes=n, words_p25=900, words_median=1200)
        add("length", "First service", item, words_p75=1500, headings_median=14)
        add("length", "First service", item, has_course=n - 4 * (item != "SURG"), has_diagnosis=n)
    add("quality", "Cohort", "Race missing", n=7)
    add("quality", "Cohort", "Age missing", n=0)
    for o in LABELS:
        add("giveaways", o, "positive", notes=100, says_it=80)
        add("giveaways", o, "negative", notes=900, says_it=3)
    return pd.DataFrame(rows, columns=["part", "grp", "item", "metric", "value"])


def test_rates_and_order():
    t = explore.make_tables(raw_counts())["Patients and outcomes"]
    assert t.loc[0, ["Value", "Stays", "Sepsis"]].tolist() == ["All stays", "1,000", "200 (20.0%)"]
    assert t["Group"].drop_duplicates().tolist() == ["All", "Sex", "Race"]


def test_small_counts_are_exact():
    tables = explore.make_tables(raw_counts())
    t = tables["Patients and outcomes"].set_index("Value")
    assert t.loc["M", "Septic shock"] == "5 (1.2%)" and t.loc["Asian", "Stays"] == "8"
    assert t.loc["Asian", "Sepsis"] == "5 (62.5%)"
    assert tables["Words per note"]["Notes"].tolist() == ["20", "975", "5"]
    assert tables["Words per note"]["Words"].tolist()[-1] == "5,000 or more"
    assert tables["Data quality"]["Count"].tolist() == ["0", "7"]
    says = tables["Give-away words"]
    assert says["Notes that say it"].tolist() == ["80 (80.0%)", "3 (0.3%)"] * 4
    course = tables["Note length and structure by first service"]["Has a hospital course"]
    assert course.tolist() == ["996 (99.6%)", "696 (99.4%)", "300 (100.0%)"]
    assert explore.as_markdown(tables).count("## ") == 6


def test_histogram_is_saved(tmp_path):
    table = explore.make_tables(raw_counts())["Words per note"]
    assert explore.word_histogram(table, tmp_path / "h.png").stat().st_size > 5000


class _Words:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_note_checks():
    whole = "Brief Hospital Course:\nstory " * 3 + "\nDischarge Medications:\nx\n"
    ending = "Discharge Disposition:\nHome\nDischarge Diagnosis:\nfever\n"
    dev = pd.Series([whole + ending] * 95 + ["a note with no headings"] * 5)
    test = pd.Series(["w " * 45] * 64 + ["w " * 60] * 4)
    checks = explore.check_test_notes(
        dev, test, {"a": _Words(), "b": OSError("gated")}, {"a": 50, "b": 50}, cap=40
    )
    limits, sections = checks.values()
    assert limits.loc[0].tolist() == ["a", "168", "50", "4", "68"]
    assert limits.loc[1, "Over it"] == "not counted: OSError"
    found = dict(zip(sections["Section"], sections.iloc[:, 1]))
    assert found["Discharge Disposition"] == "95 (95.0%)"
    assert found["Discharge Condition"] == "0 (0.0%)" and found["None of them"] == "5 (5.0%)"
