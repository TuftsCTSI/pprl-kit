"""Write the shapes and text of the final report's figures as SVG.

Every figure has the same width, fonts and grays, and marks the threshold in the same
way.
"""

import html
from typing import TYPE_CHECKING

from . import _messages as msg

if TYPE_CHECKING:
    from collections.abc import Iterable

# In the view box's units. The report shows WIDTH as 7 inches, and SMALL as 7.7 points.
WIDTH = 720
SMALL, MEDIUM, LARGE = 11, 12, 13  # Font sizes
FONT = "DejaVu Sans Mono"
CHARACTER = 0.61  # The width of a character, as a share of the font size
INK, LINE, MUTED = "#222", "#444", "#666"
BOLD = ' font-weight="700"'


def document(height: float, parts: Iterable[str]) -> str:
    """Write a whole figure, on a white background."""
    return "\n".join(
        [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
                f'height="{height:.0f}" viewBox="0 0 {WIDTH} {height:.0f}" '
                f'font-family="{FONT}, monospace">'
            ),
            f'<rect width="{WIDTH}" height="{height:.0f}" fill="white"/>',
            *parts,
            "</svg>",
            "",
        ]
    )


def text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = SMALL,
    fill: str = INK,
    anchor: str = "middle",
    extra: str = "",
) -> str:
    """Write one line of text, with its middle at the height ``y``."""
    return (
        f'<text x="{x:.1f}" y="{y + 0.36 * size:.1f}" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}"{extra}>{html.escape(value)}</text>'
    )


def text_width(value: str, size: int = SMALL) -> float:
    return len(value) * CHARACTER * size


def rect(
    x: float, y: float, width: float, height: float, fill: str, *, extra: str = ""
) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.1f}" width="{width:.2f}" height="{height:.1f}" '
        f'fill="{fill}"{extra}/>'
    )


def threshold_mark(threshold: float, x: float, top: float, bottom: float) -> str:
    """Draw a line at the threshold, with its value above."""
    value = msg.FIGURE_THRESHOLD(threshold=threshold)
    middle = min(x, WIDTH - text_width(value, LARGE) / 2)
    return (
        f'<path d="M{x:.1f} {top:.1f}V{bottom:.1f}" stroke="{INK}" stroke-width="2"/>\n'
        + text(middle, top - 8, value, size=LARGE, extra=BOLD)
    )
