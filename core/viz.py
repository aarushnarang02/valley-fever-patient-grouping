"""Shared plotting parameters and helpers.

Colour is assigned by the job it does, not by preference:

* **magnitude** (counts, scores, BIC) uses one hue stepped light to dark;
* **identity** (the three relevance axes) uses a fixed categorical order, never
  cycled, drawn from slots validated for colour vision deficiency separation;
* **polarity** (a group's variables sitting above or below the cohort) uses a
  diverging blue/red pair with a neutral grey midpoint, never a rainbow.

The categorical slots used here pass all-pairs CVD and normal-vision separation
checks on the light surface. Identity is never carried by colour alone: every
figure with more than one series also carries a legend and direct labels.
"""

from __future__ import annotations

from typing import Any

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e5e4df"

# Categorical identity. Fixed order, never cycled; a fourth series folds into
# "other" or becomes a small multiple rather than inventing a hue.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")

# Magnitude. One hue, light to dark.
SEQ = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281")
PRIMARY = "#2a78d6"
PRIMARY_DARK = "#184f95"

# Polarity, with a neutral grey midpoint so "no difference" reads as nothing.
DIVERGING_LOW = "#d03b3b"
DIVERGING_MID = "#e8e7e2"
DIVERGING_HIGH = "#2a78d6"

GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
NEUTRAL = "#b0afa8"


def apply_style() -> None:
    """Recessive axes and grid, so the marks carry the figure."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.size": 9,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "polarity", [DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH]
    )


def caption(fig, text: str, y: float = -0.02) -> None:
    """One line under the figure saying what the reader should take from it."""
    fig.text(0.5, y, text, ha="center", va="top", fontsize=8.5, color=INK_SECONDARY,
             wrap=True)


def bar_labels(ax, bars, values, fmt="{:.0f}", pad=0.01, horizontal=True) -> None:
    """Direct labels on bars, so the value is never colour- or grid-dependent."""
    span = max(abs(v) for v in values) or 1.0
    for bar, value in zip(bars, values):
        if horizontal:
            ax.text(bar.get_width() + pad * span,
                    bar.get_y() + bar.get_height() / 2,
                    fmt.format(value), va="center", ha="left",
                    fontsize=8.5, color=INK_SECONDARY)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + pad * span,
                    fmt.format(value), ha="center", va="bottom",
                    fontsize=8.5, color=INK_SECONDARY)
