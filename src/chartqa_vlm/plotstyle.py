"""Shared matplotlib styling for the report PNGs (light mode, Agg backend).

Colors come from a colorblind-validated categorical palette (fixed slot order,
never cycled): slot 1 blue for the first series (train loss / base variant),
slot 2 orange for the second (eval loss / finetuned variant). Ink and grid
stay neutral so only data wears color.
"""

from __future__ import annotations

#: Categorical slots 1-2 of the validated light-mode palette.
SERIES_COLORS = ("#2a78d6", "#eb6834")

#: Neutral text ink (axis labels, ticks, titles) - not a series color.
INK = "#3d3d3a"

#: Recessive grid / spine color.
GRID = "#d9d8d0"


def style_axes(ax) -> None:
    """Apply recessive axes styling: light grid, quiet spines, neutral ink."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    for artist in (ax.xaxis.label, ax.yaxis.label, ax.title):
        if artist.get_text():
            artist.set_color(INK)
