"""The histogram of note lengths."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def word_histogram(table: pd.DataFrame, path: str | Path) -> Path:
    """Draw the "Words per note" table. A hidden bar stays empty and gets a mark."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = pd.to_numeric(table["Notes"].str.replace(",", ""), errors="coerce")
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.bar(range(len(table)), counts.fillna(0), width=0.92, color="#257de0")
    for i in counts.index[counts.isna()]:
        ax.text(i, 0, "hidden", rotation=90, ha="center", va="bottom", fontsize=7, color="#666666")
    first_words = table["Words"].str.split(" ").str[0]
    labels = [w + "+" if "more" in t else w for w, t in zip(first_words, table["Words"])]
    ax.set_xticks(range(len(table)), labels, rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_title("Words per discharge summary", loc="left", fontsize=11)
    ax.set_xlabel("Words, start of each group of 250")
    ax.set_ylabel("Notes")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
