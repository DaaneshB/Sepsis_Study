"""Drawing functions for the results folder. Each one saves a PNG.

A model keeps the same colour in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import MIN_CELL, MODELS  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PANEL_SIZE = (5.2, 4.6)


def model_color(key: str) -> str:
    keys = list(MODELS)
    i = keys.index(key) if key in keys else len(keys)
    return SERIES[i % len(SERIES)]


def calibration_figure(bins_by_model: dict, title: str, path: Path):
    """Predicted against observed rate, per model. Bins with fewer than 11 notes are left out."""
    fig, ax = plt.subplots(figsize=PANEL_SIZE, dpi=150)
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.5, linestyle="--")
    _style(ax, title, "Predicted probability", "Observed rate")
    for key, bins in bins_by_model.items():
        pts = [b for b in bins if b["n"] >= MIN_CELL]
        if not pts:
            continue
        ax.plot(
            [b["mean_predicted"] for b in pts],
            [b["observed_rate"] for b in pts],
            color=model_color(key),
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=key,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    else:
        ax.text(
            0.5,
            0.5,
            "No bin holds 11 or more notes",
            ha="center",
            color=TEXT2,
            fontsize=9,
            transform=ax.transAxes,
        )
    _save(fig, path)


def metric_bars(metrics: pd.DataFrame, metric: str, path: Path, title: str):
    """One panel per outcome, one bar per model and arm, with 95% CIs. Arm B is drawn lighter."""
    outcomes = list(dict.fromkeys(metrics["outcome"]))
    models = [m for m in MODELS if m in set(metrics["model"])]
    arms = sorted(metrics["arm"].unique())
    fig, axes = plt.subplots(
        1, len(outcomes), figsize=(3.2 * len(outcomes), 3.6), dpi=150, sharey=True, squeeze=False
    )
    width = 0.8 / max(len(arms), 1)
    for ax, outcome in zip(axes[0], outcomes):
        _style(ax, outcome, "", metric.upper() if ax is axes[0][0] else "")
        sub = metrics[metrics["outcome"] == outcome]
        for j, arm in enumerate(arms):
            for i, m in enumerate(models):
                r = sub[(sub["model"] == m) & (sub["arm"] == arm)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + (j - (len(arms) - 1) / 2) * width
                v = r[metric]
                lo, hi = r.get(f"{metric}_ci_low"), r.get(f"{metric}_ci_high")
                ax.bar(
                    x,
                    v,
                    width=width * 0.92,
                    color=model_color(m),
                    alpha=1.0 if j == 0 else 0.45,
                    edgecolor="white",
                    linewidth=1,
                )
                if pd.isna(v):
                    continue
                if pd.notna(lo) and pd.notna(hi):
                    ax.errorbar(
                        x,
                        v,
                        yerr=[[max(v - lo, 0)], [max(hi - v, 0)]],
                        color=TEXT2,
                        linewidth=1,
                        capsize=2,
                    )
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
    axes[0][0].text(
        0,
        1.12,
        f"{title}  (solid = Arm A full note, light = Arm B summary)",
        transform=axes[0][0].transAxes,
        color=TEXT2,
        fontsize=8,
    )
    _save(fig, path)


def pvalue_heatmap(pairs: pd.DataFrame, models: list[str], title: str, path: Path):
    """Adjusted McNemar p-values, model by model. A withheld or banded one shows as text."""
    n = len(models)
    mat = np.full((n, n), np.nan)
    bands = {}
    for r in pairs.itertuples():
        if r.model_a in models and r.model_b in models:
            i, j = models.index(r.model_a), models.index(r.model_b)
            if isinstance(r.p_holm, str):
                bands[(max(i, j), min(i, j))] = r.p_holm
            else:
                mat[max(i, j), min(i, j)] = r.p_holm
    fig, ax = plt.subplots(figsize=(1.0 * n + 2.2, 0.9 * n + 1.6), dpi=150)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "seq", ["#0d4f9e", "#257de0", "#9cc4f2", "#eef4fc"]
    )
    im = ax.imshow(
        np.where(np.isnan(mat), np.nan, np.clip(mat, 1e-4, 1)),
        cmap=cmap,
        norm=matplotlib.colors.LogNorm(vmin=1e-4, vmax=1),
    )
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.3g}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if mat[i, j] < 0.01 else TEXT,
                )
            elif (i, j) in bands:
                ax.text(j, i, bands[(i, j)], ha="center", va="center", fontsize=7, color=TEXT2)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8, color=TEXT2)
    ax.set_yticklabels(models, fontsize=8, color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("Holm-adjusted p (log scale)", color=TEXT2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    _save(fig, path)


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
