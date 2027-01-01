"""Draw the histogram of a linkage's best scores, as text and as SVG.

It shows the best scores of a sample of each site's records, all sites together, on a
log scale. It is drawn only from the counts of the scores.

pprl link writes the text to the link agent's log, and the receipt carries it to the
coordinator. pprl report draws the SVG from that receipt.
"""

import math
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _quality
from ._shared import paired
from ._svg import LINE, WIDTH, document, rect, text, threshold_mark

if TYPE_CHECKING:
    from ._facts import Linkage

# In the view box's units. The margins are around the axes.
HEIGHT = 338
LEFT, RIGHT, TOP, BOTTOM = 72, 40, 50, 48
BAR_COLOR, BAND_COLOR = "#999", "#f0b46a"
BAND_WORDS = 24  # The least space from the threshold to the middle of a band's name

# The bottom of the log scale. It is below 1, so that a bin with one record has a bar.
FLOOR = 0.5
TEXT_WIDTH = 40  # The longest bar in the text, in columns
# A bar's last column, by how many eighths of it are full.
_EIGHTHS = " ▏▎▍▌▋▊▉"
# How many bins a row of the text holds, away from the review band. In the band, and for
# this many bins on each side of it, a row holds one bin.
_COARSE = 5
THRESHOLD_MARK, BAND_MARK = "»", "·"


def histogram_text(quality: Linkage) -> str:
    """Draw a text histogram of a linkage's best scores, from its ``quality``.

    Each row has its lowest score, a marker, the bar and the count. A key to the markers
    follows the rows.
    """
    counts = [int(count) for count in quality["best"]]
    band_low, band_high = (float(edge) for edge in quality["review_band"])
    threshold = float(quality["threshold"])
    band = range(_index(band_low), _index(band_high))
    at_threshold = min(_index(threshold), len(counts) - 1)
    ranges = _ranges(counts, band)
    totals = [sum(counts[start:end]) for start, end in ranges]
    decades = _decades(totals)
    rows = []
    for (start, end), count in paired(ranges, totals):
        if start <= at_threshold < end:
            mark = THRESHOLD_MARK
        elif start in band:
            mark = BAND_MARK
        else:
            mark = " "
        bar = _bar(count, decades)
        rows.append(
            f"{start * _quality.BIN:.2f}  {mark} {bar:<{TEXT_WIDTH}} {count:>9,}"
        )
    key = msg.HISTOGRAM_TEXT_KEY(
        threshold_mark=THRESHOLD_MARK,
        threshold=threshold,
        band_mark=BAND_MARK,
        low=band_low,
        high=band_high,
    )
    return "\n".join([*rows, key])


def _index(score: float) -> int:
    """Return the bin that ``score`` starts.

    >>> _index(0.85), _index(1.0)
    (85, 100)
    """
    return math.floor(score / _quality.BIN + 1e-9)


def _ranges(counts: list[int], band: range) -> list[tuple[int, int]]:
    """Return each row's (first bin, bin after its last), for the text histogram.

    The rows reach down to the lowest score found, and always to just below the review
    ``band``.

    >>> rows = _ranges([0] * 68 + [1] * 32, range(80, 90))
    >>> rows[:3], rows[-2:], len(rows)
    ([(65, 70), (70, 75), (75, 76)], [(94, 95), (95, 100)], 23)
    """
    bins = len(counts)
    low = max(0, band.start - _COARSE)
    high = min(bins, band.stop + _COARSE)
    lowest = next((i for i, count in enumerate(counts) if count), bins)
    below = []
    start = low
    while start > lowest:
        below.insert(0, (max(0, start - _COARSE), start))
        start -= _COARSE
    above = [(i, min(i + _COARSE, bins)) for i in range(high, bins, _COARSE)]
    return [*below, *((i, i + 1) for i in range(low, high)), *above]


def _decades(counts: list[int]) -> int:
    """Return how many powers of ten the log scale spans, at least 1."""
    return max(1, math.ceil(math.log10(max(counts, default=1) or 1)))


def _bar(count: int, decades: int) -> str:
    """Draw the bar for ``count``, on a log scale up to 10 ** ``decades``.

    Only a count of 0 has no bar.

    >>> _bar(0, 2), _bar(1, 2), _bar(100, 2) == "█" * TEXT_WIDTH
    ('', '█████▎', True)
    """
    if not count:
        return ""
    share = (math.log10(count) - math.log10(FLOOR)) / (decades - math.log10(FLOOR))
    eighths = max(1, round(TEXT_WIDTH * 8 * share))
    return "█" * (eighths // 8) + _EIGHTHS[eighths % 8].strip()


def histogram_svg(quality: Linkage) -> str:
    """Draw an SVG histogram of a linkage's best scores, from its ``quality``."""
    counts = [int(count) for count in quality["best"]]
    band_low, band_high = (float(edge) for edge in quality["review_band"])
    threshold = float(quality["threshold"])
    low = _lowest(band_low, counts)
    left, top = LEFT, TOP
    width, height = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM
    decades = _decades(counts)

    def x(score: float) -> float:
        return left + width * (score - low) / (1.0 - low)

    def y(count: int) -> float:
        share = (math.log10(count) - math.log10(FLOOR)) / (decades - math.log10(FLOOR))
        return top + height * (1 - share)

    bottom = top + height
    band = x(band_low), x(band_high)
    parts = [
        rect(
            band[0],
            top,
            band[1] - band[0],
            height,
            BAND_COLOR,
            extra=' fill-opacity="0.3"',
        )
    ]
    for i, count in enumerate(counts):
        edge = i * _quality.BIN
        if count and edge >= low - _quality.BIN / 2:
            wide = x(edge + _quality.BIN) - x(edge) - 1
            parts.append(
                rect(x(edge) + 0.5, y(count), wide, bottom - y(count), BAR_COLOR)
            )
    mark = x(threshold)
    parts += [
        threshold_mark(threshold, mark, top - 32, bottom),
        *_band_name(msg.HISTOGRAM_NEAR, mark, band[0] - mark),
        *_band_name(msg.HISTOGRAM_WEAK, mark, band[1] - mark),
        (
            f'<path d="M{left},{top}V{bottom}H{left + width}" fill="none" '
            f'stroke="{LINE}"/>'
        ),
        text(left + width / 2, bottom + 36, msg.HISTOGRAM_SCORE),
        (
            f'<g transform="translate(14,{top + height / 2:.1f}) rotate(-90)">'
            f"{text(0, 0, msg.HISTOGRAM_RECORDS(sample=_quality.SAMPLE))}</g>"
        ),
    ]
    parts += [text(x(tick), bottom + 14, f"{tick:.2f}") for tick in _ticks(low)]
    parts += [
        text(left - 6, y(10**decade), f"{10**decade:,}", anchor="end")
        for decade in range(decades + 1)
    ]
    return document(HEIGHT, parts)


def _band_name(name: str, mark: float, width: float) -> list[str]:
    """Write a band's name above it, a word on each line.

    The band goes from the threshold at ``mark`` to ``width`` right of it, or left of it
    if ``width`` is negative. A band with no width has no name.
    """
    if not width:
        return []
    x = mark + math.copysign(max(abs(width) / 2, BAND_WORDS), width)
    return [text(x, TOP - 22 + 12 * n, word) for n, word in enumerate(name.split())]


def _lowest(band_low: float, counts: list[int]) -> float:
    """Return where the axis starts.

    It is just below the lowest score found or the review band, whichever is lower.

    >>> _lowest(0.75, [0] * 60 + [3] + [0] * 39)
    0.58
    """
    first = next((i for i, count in enumerate(counts) if count), 100)
    return max(0.0, round(min(band_low, first * _quality.BIN) - 0.02, 2))


_SHORT_AXIS = 0.3  # The longest axis, in score units, with a tick every 0.05


def _ticks(low: float) -> list:
    """Return the tick marks for an axis from ``low`` to 1.

    >>> _ticks(0.78)
    [0.8, 0.85, 0.9, 0.95, 1.0]
    """
    step = 5 if 1.0 - low <= _SHORT_AXIS else 10
    return [n / 100 for n in range(0, 101, step) if n / 100 >= low - 1e-9]
