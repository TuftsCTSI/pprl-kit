"""Draw a project's linkage settings as SVG, for the final report.

The diagram is drawn only from project.yml, so the same settings always give the same
drawing. A hash is drawn to scale: how much of it is set, and each field's part of that.
In a real hash, the bits that are set are spread over its whole length.
"""

from typing import TYPE_CHECKING, NamedTuple

from . import _messages as msg
from ._encoding import after_folding
from ._svg import (
    BOLD,
    INK,
    LARGE,
    LINE,
    MEDIUM,
    MUTED,
    WIDTH,
    document,
    rect,
    text,
    text_width,
    threshold_mark,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

# In the view box's units.
LEFT = 132  # Where the drawing starts, right of the labels
MARGIN = 12
SALT_WIDTH, SALT_GAP = 100, 8
BOX_HEIGHT, STRIP_HEIGHT = 54, 26
FUNNEL_GAP = 46  # Between the fields and the hash
FOLD_GAP = 30  # Between two strips
AXIS_GAP = 62  # Between the last strip and the axis
NAME_ROW = 14  # The height of a row of names above the fields
MOST_FOLDS = 3  # With more, only the first and the last are drawn

# The fill and outline of each field, in turn. A field has the same fill in the hash.
COLORS = (
    ("#8DB9E8", "#185FA5"),
    ("#F0A27E", "#A8481C"),
    ("#7FCDAE", "#0F6E56"),
    ("#E59DC1", "#993556"),
    ("#EBC25C", "#7A5200"),
    ("#B0A7EE", "#534AB7"),
)


class _Box(NamedTuple):
    """A field's box in the row of fields."""

    name: str
    type: str
    share: str
    left: float
    width: float
    fill: str
    ink: str
    required: bool

    @property
    def label(self) -> str:
        return f"{self.name} ({self.type}) {self.share}"

    @property
    def middle(self) -> float:
        return self.left + self.width / 2


class _Name(NamedTuple):
    """The name of a field, above its box. A line joins it to the box.

    It is ``moved`` if there is no room for it beside its line.
    """

    box: _Box
    left: float
    right: float
    row: int
    moved: bool


def linkage_diagram(project: dict) -> str:
    """Draw the `fields`, `hashing` and `linkage` of ``project``, which are checked."""
    hashing = project["hashing"]
    salt = hashing["record_salt"]
    width = WIDTH - LEFT - MARGIN - (SALT_WIDTH + SALT_GAP if salt else 0)
    boxes = _boxes(project["fields"], width)
    names = _names_above(boxes)
    top = 12.0 + NAME_ROW * max(1, _rows(names))
    parts = [_label(top + BOX_HEIGHT / 2, msg.DIAGRAM_FIELDS, msg.DIAGRAM_SHARES)]
    parts += _drawn_fields(boxes, names, top)

    below, top = top + BOX_HEIGHT + 2, top + BOX_HEIGHT + FUNNEL_GAP
    # The line to the salt goes between the fields and the funnel.
    parts += _funnel(boxes, below + (13 if salt else 0), top, hashing["fill"])
    if salt:
        [salted] = [box for box in boxes if box.name == salt["field"]]
        parts += _salt(salted, salt["length"], below, top, LEFT + width + SALT_GAP)
    strips, top = _strips(boxes, hashing, top, width)
    parts += strips
    axis = top + AXIS_GAP
    parts += _threshold(float(project["linkage"]["threshold"]), axis, width)
    height = axis + 34
    return document(height, parts)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def _label(middle: float, title: str, detail: str, *, strong: bool = False) -> str:
    """Write a row's label, left of the drawing, with its detail bold if ``strong``."""
    x = LEFT - 14
    return "\n".join(
        [
            text(x, middle - 7, title, size=MEDIUM, anchor="end", extra=BOLD),
            text(
                x,
                middle + 8,
                detail,
                fill=INK if strong else MUTED,
                anchor="end",
                extra=BOLD if strong else "",
            ),
        ]
    )


def _percent(share: float) -> str:
    """Write a share as a percentage, with a decimal only if it needs one.

    >>> _percent(0.05), _percent(0.125)
    ('5%', '12.5%')
    """
    return f"{share * 100:.1f}".removesuffix(".0") + "%"


# ---------------------------------------------------------------------------
# Fields
# ---------------------------------------------------------------------------


def _boxes(fields: dict, width: float) -> list[_Box]:
    """Place each field's box, as wide as its share of ``width``."""
    boxes, left = [], float(LEFT)
    for n, (name, field) in enumerate(fields.items()):
        fill, ink = COLORS[n % len(COLORS)]
        wide = field["share"] * width
        boxes.append(
            _Box(
                name=name,
                type=field["type"],
                share=_percent(field["share"]),
                left=left,
                width=wide,
                fill=fill,
                ink=ink,
                required=field["required_for_hashing"],
            )
        )
        left += wide
    return boxes


def _fits_inside(box: _Box) -> bool:
    """Tell whether a box is wide enough for its name, type and share."""
    widest = max(
        text_width(box.name, LARGE), text_width(box.type), text_width(box.share)
    )
    return widest + 6 <= box.width


def _names_above(boxes: Sequence[_Box]) -> list[_Name]:
    """Place the names that do not fit in their boxes."""
    narrow = [box for box in boxes if not _fits_inside(box)]
    splits = [_spread(narrow, split) for split in range(len(narrow) + 1)]
    return min(splits, key=_cost)


def _rows(names: Sequence[_Name]) -> int:
    return max((name.row + 1 for name in names), default=0)


def _cost(names: Sequence[_Name]) -> tuple[int, int]:
    """Prefer names in few rows and beside their lines."""
    moved = sum(name.moved for name in names)
    return _rows(names) + moved, moved


def _spread(boxes: Sequence[_Box], split: int) -> list[_Name]:
    """Place names left of their lines for the first ``split`` boxes, and right after.

    The names nearest the split are highest, so no line crosses another name, unless a
    name is too long to go beside its line.
    """
    names: list[_Name] = []
    for n in [*range(split), *reversed(range(split, len(boxes)))]:
        box = boxes[n]
        width = text_width(box.label) + 8
        beside = box.middle - width if n < split else box.middle
        left = min(max(0, beside), WIDTH - width)
        right = left + width
        under = [name.row for name in names if name.left < right and left < name.right]
        row = max(under, default=-1) + 1
        names.append(_Name(box, left, right, row, moved=left != beside))
    return names


def _drawn_fields(
    boxes: Sequence[_Box], names: Sequence[_Name], top: float
) -> list[str]:
    """Draw the row of fields, each with its name in it or above it."""
    parts = []
    for box in boxes:
        outline = ' stroke-width="2.2"' if box.required else ' stroke-dasharray="4 3"'
        stroke = f' stroke="{box.ink}"{outline}'
        parts.append(rect(box.left, top, box.width, BOX_HEIGHT, box.fill, extra=stroke))
        if _fits_inside(box):
            parts += [
                text(box.middle, top + 14, box.name, size=LARGE, extra=BOLD),
                text(box.middle, top + 29, box.type),
                text(box.middle, top + 43, box.share),
            ]
    parts += [
        f'<path d="M{name.box.middle:.1f} {top:.1f}V{_height(name, top) - 5:.1f}" '
        f'stroke="{name.box.ink}"/>'
        for name in names
    ]
    for name in names:
        middle, y = (name.left + name.right) / 2, _height(name, top)
        if name.moved:
            # Lines pass behind a name that is not beside its own.
            width = name.right - name.left
            parts.append(rect(name.left, y - 6, width, 12, "white"))
        parts.append(text(middle, y, name.box.label, fill=name.box.ink, extra=BOLD))
    return parts


def _height(name: _Name, top: float) -> float:
    """Return the middle of a name's row, above fields drawn at ``top``."""
    return top - 9 - NAME_ROW * name.row


# ---------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------


def _funnel(boxes: Sequence[_Box], start: float, end: float, fill: float) -> list[str]:
    """Narrow the row of fields to the part of the hash that they set."""
    parts = []
    for box in boxes:
        left, right = box.left, box.left + box.width
        to_left, to_right = (LEFT + (x - LEFT) * fill for x in (left, right))
        parts.append(
            f'<path d="M{left:.2f} {start:.1f}H{right:.2f}L{to_right:.2f} {end:.1f}'
            f'H{to_left:.2f}Z" fill="{box.fill}" fill-opacity="0.4"/>'
        )
    return parts


def _salt(
    box: _Box, length: int | None, start: float, end: float, left: float
) -> list[str]:
    """Draw a line from the field that salts to a tag beside the hash."""
    shown = msg.DIAGRAM_SALT_ALL
    if length is not None:
        shown = msg.DIAGRAM_SALT_FIRST(length=length)
    middle = left + SALT_WIDTH / 2
    outline = f' stroke="{box.ink}" rx="13"'
    return [
        (
            f'<path d="M{box.middle:.1f} {start:.1f}V{start + 10:.1f}H{middle:.1f}'
            f'V{end:.1f}" fill="none" stroke="{box.ink}" stroke-width="2.4"/>'
        ),
        rect(left, end, SALT_WIDTH, STRIP_HEIGHT, "white", extra=outline),
        text(middle, end + STRIP_HEIGHT / 2, shown, fill=box.ink),
    ]


def _strip(boxes: Sequence[_Box], top: float, length: float, scale: float) -> list[str]:
    """Draw a hash. ``scale`` is the width of a field in it, as a share of its box."""
    outline = f' stroke="{LINE}" stroke-width="0.8"'
    return [
        *(
            rect(
                LEFT + (box.left - LEFT) * scale,
                top,
                box.width * scale,
                STRIP_HEIGHT,
                box.fill,
            )
            for box in boxes
        ),
        rect(LEFT, top, length, STRIP_HEIGHT, "none", extra=outline),
    ]


def _strips(
    boxes: Sequence[_Box], hashing: dict, top: float, width: float
) -> tuple[list[str], float]:
    """Draw the hash before folding, and after each fold. Return the bottom too.

    If there are too many folds to draw, draw only the first and the last.
    """
    folds = hashing["xor_folds"]
    skipped = folds > MOST_FOLDS
    parts, bottom = [], top
    for fold in (0, 1, folds) if skipped else range(folds + 1):
        if fold:
            top = bottom + FOLD_GAP
            if skipped and fold == folds:
                parts.append(text(LEFT + width / 8, bottom + 15, "…", size=LARGE))
            else:
                parts.append(_fold_mark(bottom, width / 2 ** (fold - 1)))
        bits, share = after_folding(hashing | {"xor_folds": fold})
        detail = (
            msg.DIAGRAM_FOLD(fold=fold, share=_percent(round(share, 2)))
            if fold
            else msg.DIAGRAM_SET(share=_percent(share))
        )
        middle = top + STRIP_HEIGHT / 2
        parts.append(_label(middle, msg.DIAGRAM_BITS(bits=bits), detail, strong=True))
        parts += _strip(boxes, top, width / 2**fold, share / 2**fold)
        bottom = top + STRIP_HEIGHT
    return parts, bottom


def _fold_mark(top: float, length: float) -> str:
    """Draw an arrow from the middle of a strip to the middle of the folded one."""
    start, end = LEFT + length / 2, LEFT + length / 4
    return (
        f'<path d="M{start:.1f} {top + 3:.1f}v4q0 5 -5 5H{end + 5:.1f}q-5 0 -5 5v4" '
        f'fill="none" stroke="{LINE}" stroke-width="1.4"/>\n'
        f'<path d="M{end - 4:.1f} {top + 20:.1f}h8l-4 7Z" fill="{LINE}"/>'
    )


# ---------------------------------------------------------------------------
# Threshold
# ---------------------------------------------------------------------------


def _threshold(threshold: float, y: float, width: float) -> list[str]:
    """Draw the threshold on an axis of similarity from 0 to 1, at the height ``y``.

    It is a thin line, so that it does not look like a hash.
    """
    mark, end = LEFT + threshold * width, LEFT + width
    ticks = "".join(f"M{LEFT + n * width / 10:.1f} {y:.1f}v5" for n in range(11))
    parts = [
        _label(y, msg.DIAGRAM_SIMILARITY, msg.DIAGRAM_COMPARED),
        f'<path d="M{LEFT} {y:.1f}H{end:.1f}{ticks}" fill="none" stroke="{LINE}"/>',
        f'<path d="M{mark:.1f} {y:.1f}H{end:.1f}" stroke="{LINE}" stroke-width="5"/>',
        threshold_mark(threshold, mark, y - 16, y + 12),
        text(LEFT - 7, y, "0", fill=MUTED),
        text(end + 7, y, "1", fill=MUTED),
    ]
    for start, stop, word in (
        (LEFT, mark, msg.DIAGRAM_BELOW),
        (mark, end, msg.DIAGRAM_ABOVE),
    ):
        if start < stop:
            x = min((start + stop) / 2, WIDTH - text_width(word) / 2)
            parts.append(text(x, y + 20, word))
    return parts
