"""Draw the steps of a project as SVG diagrams.

A diagram has one lane for each participant, and one row for each step, from top to
bottom. Each site's name is on a card, and the cards are in a stack that shows every
name. A participant with several roles has one lane, in the place of the first, headed
with each role. If the coordinator is also a site's participant, that site is in the
coordinator's lane, and not in the stack.

These are the marks:

- A pprl command is a pill with a solid outline. Any other action has a dashed outline.
- A step that every site does is one pill across the sites' lanes, because nothing
  passes between them.
- A transfer is an arrow from each sender to each receiver. A secure channel has wide
  arrows, stacked as one. Encrypted email has thin arrows. One label serves them all.

A guide's diagram highlights the lane of its reader, and fades what they take no part
in.

The README's diagram is for developers and reviewers. It highlights no one, and adds
each potentially sensitive item as a coloured line. Each site has its own lines down its
lane. The sites' lines for an item share the part that crosses to another lane:

- A line starts at a ring, under the pill of the step that makes the item.
- It runs down the lane of each participant who can read the item.
- It crosses to another lane with the file that carries the item. If the sender can
  still read the item, the line also continues down the sender's lane. If not, the line
  leaves that lane. This happens if the file is locked to its receiver, and the sender
  has no other copy.
- It ends at a bar, on the pill of the step that deletes the item.

There is one README diagram for each colour scheme, light and dark.
"""

import html
import re
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING

from . import _messages as msg
from ._shared import Role, ordered_roles, paired

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ._process import Protocol, Step

# A site's lane has the site's name.
LANE_NAMES = {
    "coordinator": "Coordinator",
    "link": "Link agent",
    "merge": "Merge agent",
    "recipient": "Recipient",
}
SITES_HEADING = "Site participants"
# This ends an agent's lane name. For agents side by side, only the last has it.
_AGENT = " agent"


def lane_label(roles: Iterable[str], site: str | None = None) -> str:
    """Name the lane of a participant who holds ``roles``, as the diagram heads it.

    >>> lane_label(["recipient", "merge"]), lane_label(["coordinator", "site"], "a")
    ('Merge agent / Recipient', 'Coordinator / a')
    >>> lane_label(["link", "merge"]), lane_label(["site"], "site_a")
    ('Link / Merge agent', 'site_a')
    """
    names = [
        str(site) if role == Role.SITE else LANE_NAMES[role]
        for role in ordered_roles(roles)
    ]
    shortened = [
        name.removesuffix(_AGENT) if after.endswith(_AGENT) else name
        for name, after in pairwise([*names, ""])
    ]
    return " / ".join(shortened)


ROLE_WORDS = msg.ROLE_NAMES | {"site": "each site participant"}
METHOD_WORDS = {
    "email": "by encrypted email",
    "channel": "through the pair's secure channel",
}


# Each sensitive item, with the roles that can read it, and how far right of the middle
# of their lane its line runs. The items are the data itself, and not the files that
# carry it.
ITEM_LANES: dict[str, dict[str, int]] = {
    "secret": {"coordinator": 0, "site": -6},
    "clinical rows": {"site": 6, "merge": -6},
    "identifiers": {"site": 0},
    "hashes": {"site": 18, "link": 0},
    "group ids": {"link": 0, "site": 12},
    "person keys": {"site": 18, "merge": 0},
    "merged tables": {"merge": 12, "recipient": 0},
}
# The furthest that an item's line is from the middle of a lane.
ITEM_REACH = max(abs(x) for lanes in ITEM_LANES.values() for x in lanes.values())


# The layout, in the view box's units.
KEY_WIDTH = 950  # The least width of the diagram, which the key needs
FIRST_LANE = 140  # The middle of the first lane
LANE_GAP = 178  # The least between the middles of two lanes, unless both are sites'
HEADER_GAP = 18  # The least between two headers
SITE_GAP = 32  # Between the middles of two sites' lanes
ITEMS_SITE_GAP = 52  # The same, if the items' lines are drawn
STAGGER = 14  # How far down each site's card is from the one before
HEADER_WIDTH, HEADER_HEIGHT = 160, 32
SITE_CARD_HEIGHT = 24
HEADER_TOP = 2
HEADING_HEIGHT = 16  # Of the sites' heading, above their cards
CARD_PADDING = 10  # The least between a header's text and its card's sides
HEADER_LEADING = 13  # Between the middles of a header's two lines
ROWS_GAP = 8  # Between the headers and the rows
ROW = 40  # The least height of a row. The arrows of many sites need more.
KEY_HEIGHT = 40
PILL_HEIGHT = 18
PILL_PADDING = 8
PILL_REACH = 20  # How far a pill across the sites' lanes reaches past the outer two
NUMBER_X = 28  # The middle of the column of step numbers
FONT_SIZE = 11
# Estimates of a character's width, on the wide side. Headers and wide arrows are bold.
CHAR_WIDTH = 0.6 * FONT_SIZE
BOLD_CHAR_WIDTH = 0.66 * 12
LABEL_PADDING = 5
BASELINE = 4  # How far below the middle of a line of text its baseline is

# Between an arrow and the lane beside it, or that lane's outermost line.
WIDE_MARGIN = 8
THIN_MARGIN = 4
ARROW_HEIGHT = 30
STACK_STEP = 4  # How far above the one in front each wide arrow of a stack is
LABEL_RISE = 7  # How far above the middle of a wide arrow its label is
LINES_DROP = 6  # How far below the middle of a wide arrow the items' lines are
ITEM_GAP = 5  # Between two items' lines in a wide arrow
THIN_GAP = 10  # The most between two thin arrows
MIN_THIN_GAP = 5
THIN_SPAN = 26  # The most between the first and last thin arrows, if they fit
THIN = 3  # The width of a thin arrow
UNDER = 6  # How far below the last thin arrow an item's line is
# The length of an arrowhead, and how far it sticks out on each side.
WIDE_HEAD = (13, 5)
THIN_HEAD = (13, 6.5)
THIN_BREAK = 5  # How far above and below a thin arrow a lane's line is broken
LABEL_OFFSET = 6  # Between the label on thin arrows and their senders' end
CORNER = 5
RING_RADIUS = 4
RING_DROP = 2.5

# Items made from identifiers have warm colours, health data has greens, and the ids
# that link records have violets.
COLOURS = {
    "light": {
        "--text": "#1d1d1f",
        "--muted": "#b0b0ba",
        "--background": "#ffffff",
        "--transfer": "#1f6aa5",
        "--email": "#2a7f62",
        "--command": "#6e6e7a",
        "--command-fill": "#f6f6f9",
        "--shade": "#f0f0f4",
        "--secret": "#1d1d1f",
        "--clinical-rows": "#0b7a75",
        "--identifiers": "#d1420f",
        "--hashes": "#c2185b",
        "--group-ids": "#4a3fd1",
        "--person-keys": "#8e3fb5",
        "--merged-tables": "#2e7d32",
    },
    "dark": {
        "--text": "#e8e8ed",
        "--muted": "#55555f",
        "--background": "#17171a",
        "--transfer": "#7fb2ea",
        "--email": "#72cfa9",
        "--command": "#a5a5b0",
        "--command-fill": "#2a2a31",
        "--shade": "#232329",
        "--secret": "#ffffff",
        "--clinical-rows": "#3fc9c1",
        "--identifiers": "#ff8a5c",
        "--hashes": "#ff7aac",
        "--group-ids": "#a99cff",
        "--person-keys": "#dc9cf5",
        "--merged-tables": "#7bd07f",
    },
}
RULES = """\
.pprl-process .backdrop { fill: var(--background); }
.pprl-process { width: 100%; height: auto; }
.pprl-process text { font: 11px system-ui, sans-serif; fill: var(--text); }
.pprl-process .band.shaded { fill: var(--shade); }
.pprl-process .band { fill: none; }
.pprl-process .number, .pprl-process .number-heading {
  font-size: 12px; font-weight: 600; text-anchor: middle;
}
.pprl-process .sites-heading {
  font-size: 12px; font-weight: 600; text-anchor: middle;
}
.pprl-process .lane rect {
  fill: var(--background); stroke: var(--text); stroke-width: 1;
}
.pprl-process .lane text { font-size: 12px; font-weight: 600; text-anchor: middle; }
.pprl-process .lane.own rect { fill: var(--text); stroke-width: 3; }
.pprl-process .lane.own text { fill: var(--background); }
.pprl-process .lifeline { stroke: var(--muted); stroke-width: 1; }
.pprl-process .lifeline.own { stroke: var(--text); stroke-width: 3; }
.pprl-process .pill rect { fill: var(--background); stroke: var(--command); }
.pprl-process .pill rect { stroke-width: 1.5; }
.pprl-process .pill.command rect { fill: var(--command-fill); }
.pprl-process .pill.action rect { stroke-dasharray: 4 3; }
.pprl-process .pill text, .pprl-process .label { text-anchor: middle; }
.pprl-process .email line { stroke: var(--email); stroke-width: 3; }
.pprl-process .email polygon { fill: var(--email); }
.pprl-process .email path { fill: none; stroke: var(--background); stroke-width: 2.5; }
.pprl-process .email.shaded path { stroke: var(--shade); }
.pprl-process .channel polygon {
  fill: var(--transfer); stroke: var(--background); stroke-width: 1.5;
}
.pprl-process .channel text { font-size: 12px; font-weight: 700; }
.pprl-process .channel text { fill: var(--background); }
.pprl-process .label-back { fill: var(--background); }
.pprl-process .label-back.shaded { fill: var(--shade); }
.pprl-process .faded { opacity: 0.2; }
.pprl-process .item path, .pprl-process .item line { fill: none; stroke-width: 3; }
.pprl-process .item .back { stroke: var(--shade); stroke-width: 6; }
.pprl-process .item .edge { stroke: var(--background); stroke-width: 7; }
.pprl-process .item circle { fill: var(--background); stroke-width: 2.5; }
.pprl-process .item text { font-weight: 700; }"""


def header_lines(label: str) -> list[str]:
    """Split a lane's heading into two lines, as evenly as possible, if it is too wide.

    >>> header_lines("Recipient"), header_lines("Merge agent / Recipient")
    (['Recipient'], ['Merge agent /', 'Recipient'])
    """
    if bold_width(label) + 2 * CARD_PADDING <= HEADER_WIDTH or " / " not in label:
        return [label]
    parts = label.split(" / ")
    splits = [
        [" / ".join(parts[:n]) + " /", " / ".join(parts[n:])]
        for n in range(1, len(parts))
    ]
    return min(splits, key=lambda lines: max(map(len, lines)))


def header_width(label: str) -> float:
    """Return the width of the box that holds a lane's heading, ``label``."""
    widest = max(bold_width(line) for line in header_lines(label))
    return max(HEADER_WIDTH, widest + 2 * CARD_PADDING)


def text_width(text: str) -> float:
    """Estimate how wide a text is, at the diagram's font size."""
    return len(text) * CHAR_WIDTH


def bold_width(text: str) -> float:
    """Estimate how wide the text of a header or a wide arrow is."""
    return len(text) * BOLD_CHAR_WIDTH


def pill_width(text: str) -> float:
    """Return the width of the pill that holds ``text``."""
    return text_width(text) + 2 * PILL_PADDING


def label_gap(text: str) -> float:
    """Return the width of the background of a transfer's label."""
    return text_width(text) + 2 * LABEL_PADDING


def wide_length(text: str) -> float:
    """Return how far apart two lanes must be for a wide arrow labelled ``text``."""
    return (
        bold_width(text)
        + 2 * LABEL_PADDING
        + WIDE_HEAD[0]
        + 2 * (WIDE_MARGIN + ITEM_REACH)
    )


def description(step: Step) -> str:
    """Describe a step in words."""
    if step.method:
        senders = " and ".join(ROLE_WORDS[r] for r in step.senders)
        receivers = " and ".join(ROLE_WORDS[r] for r in step.receivers)
        text = (
            f"{step.text}, {METHOD_WORDS[step.method]}, from {senders} to {receivers}"
        )
    else:
        who = " and ".join(ROLE_WORDS[r] for r in step.roles)
        text = f"{who[0].upper()}{who[1:]}: {step.text}"
    return f"{text}."


def _escaped(value: object) -> str:
    return html.escape(str(value), quote=True)


def _n(value: float) -> str:
    """Format a coordinate, with no needless decimals."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _text(x: float, y: float, text: str, *, kind: str = "", colour: str = "") -> str:
    """Draw a text whose middle is ``y`` down. ``kind`` is its CSS class."""
    kind = f'class="{kind}" ' if kind else ""
    style = f' style="fill: {colour}"' if colour else ""
    return (
        f'<text {kind}x="{_n(x)}" y="{_n(y + BASELINE)}"{style}>{_escaped(text)}</text>'
    )


def _polygon(*points: tuple[float, float]) -> str:
    return f'<polygon points="{" ".join(f"{_n(x)},{_n(y)}" for x, y in points)}"/>'


def _thin(start: float, tip: float, y: float) -> str:
    """Draw a thin arrow, with an outline on the two sides of its head that meet."""
    length, half = THIN_HEAD
    neck = tip - length if tip > start else tip + length
    top, bottom = _n(y - half), _n(y + half)
    return (
        f'<line x1="{_n(start)}" y1="{_n(y)}" x2="{_n(neck)}" y2="{_n(y)}"/>'
        f'<path d="M {_n(neck)} {top} L {_n(tip)} {_n(y)} L {_n(neck)} {bottom}"/>'
        f"{_polygon((tip, y), (neck, y - half), (neck, y + half))}"
    )


def _wide(start: float, tip: float, y: float, height: float) -> str:
    """Draw a wide arrow ``height`` high."""
    length, flare = WIDE_HEAD
    neck = tip - length if tip > start else tip + length
    half = height / 2
    return _polygon(
        (start, y - half),
        (neck, y - half),
        (neck, y - half - flare),
        (tip, y),
        (neck, y + half + flare),
        (neck, y + half),
        (start, y + half),
    )


def _pill_sample(kind: str, x: float, y: float) -> str:
    """Draw the key's pill for a kind of step."""
    return (
        f'<g class="pill {kind}"><rect x="{x}" y="{_n(y - 7)}" width="28" '
        f'height="14" rx="7"/></g>'
    )


def _shaded(step: Step) -> str:
    """Return the class of a mark in a shaded row, or nothing."""
    return "" if step.number % 2 else " shaded"


def _thin_gap(step: Step) -> float:
    """Return how far apart a transfer's thin arrows are."""
    more = len(step.sends) - 1
    return max(MIN_THIN_GAP, min(THIN_GAP, THIN_SPAN / more)) if more else 0


def _row_height(protocol: Protocol) -> float:
    """Return the height of every row, which is enough for the arrows of each."""
    needed = [ROW]
    for step in protocol.steps:
        if step.method == "channel":
            needed.append(ROW + (len(step.sends) - 1) * STACK_STEP)
        elif step.method == "email":
            span = (len(step.sends) - 1) * _thin_gap(step)
            needed.append(span + ROW - THIN_SPAN)
    return max(needed)


def _holds(step: Step, receiver: str) -> list[str]:
    """List the items that a step sends to ``receiver``, rightmost line first."""
    items = step.carries.get(receiver, ())
    return sorted(items, key=lambda name: -ITEM_LANES[name][receiver])


def _made(protocol: Protocol, name: str) -> Step:
    """Return the step that makes an item."""
    [made] = [step for step in protocol.steps if name in step.makes]
    return made


def _kept(protocol: Protocol, name: str) -> bool:
    """Tell whether an item is sent to someone, and its sender can still read it."""
    return any(name in step.keeps for step in protocol.steps)


def _path(points: list[tuple[float, float]]) -> str:
    """Return the path through ``points``, with each corner rounded."""
    d = [f"M {_n(points[0][0])} {_n(points[0][1])}"]
    for before, at, after in paired(points[:-2], points[1:-1], points[2:]):
        near = []
        for end in (before, after):
            dx, dy = end[0] - at[0], end[1] - at[1]
            length = abs(dx) + abs(dy)  # Every stretch is level or upright.
            part = min(CORNER, length / 2) / length
            near.append(
                f"{_n(at[0] + dx * part)} {_n(at[1] + dy * part)}",
            )
        d.append(f"L {near[0]} Q {_n(at[0])} {_n(at[1])} {near[1]}")
    d.append(f"L {_n(points[-1][0])} {_n(points[-1][1])}")
    return " ".join(d)


def _colour(item: str) -> str:
    """Return the variable for an item's colour."""
    return f"var(--{item.replace(' ', '-')})"


def _ring(x: float, y: float, colour: str) -> str:
    return (
        f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{RING_RADIUS}" '
        f'style="stroke: {colour}"/>'
    )


def _bar(x: float, y: float, colour: str) -> str:
    return (
        f'<line class="bar" x1="{_n(x - 3.5)}" y1="{_n(y - 1.5)}" '
        f'x2="{_n(x + 3.5)}" y2="{_n(y - 1.5)}" style="stroke: {colour}"/>'
    )


def _described(step: Step) -> str:
    """Describe a step, with the items that it makes or that its files hold."""
    sentences = [description(step), *(f"Makes the {name}." for name in step.makes)]
    for receiver in step.carries:
        items = ", the ".join(_holds(step, receiver))
        sentences.append(f"To {ROLE_WORDS[receiver]}: the {items}.")
    return " ".join(sentences)


def _coloured(svg: str, colours: Mapping[str, str]) -> str:
    """Write each colour in place of its variable in ``svg``.

    Some viewers, such as those built on librsvg, do not read CSS variables.
    """
    return re.sub(r"var\((--[a-z-]+)\)", lambda m: colours[m.group(1)], svg)


# An arrow of a transfer: its sender, its receiver, and how far down it is.
Arrow = tuple[str, str, float]


class _Drawing:
    """The diagram of a protocol. ``highlight`` is the reader's lane, if any."""

    protocol: Protocol
    highlight: str | None
    sites: list[str]
    site_gap: int
    labels: dict[str, str]
    card_width: float
    x: dict[str, float]
    width: float
    cards_top: int
    headers_top: int
    rows_top: int
    row: float
    bottom: float
    arrows: dict[int, list[Arrow]]

    def __init__(self, protocol: Protocol, highlight: str | None) -> None:
        self.protocol = protocol
        self.highlight = highlight
        # The sites in the stack of cards, which leaves out the coordinator's.
        self.sites = [
            person
            for person, who in protocol.participants.items()
            if Role.SITE in who.roles and Role.COORDINATOR not in who.roles
        ]
        self.labels = {
            person: lane_label(who.roles, who.site)
            for person, who in protocol.participants.items()
        }
        self.site_gap = SITE_GAP if highlight else ITEMS_SITE_GAP
        self.card_width = max(
            2 * self.site_gap, *(bold_width(s) + 2 * CARD_PADDING for s in self.sites)
        )
        self.x = self._lanes()
        self.width = max(
            KEY_WIDTH,
            *(x + self._half(person) + HEADER_GAP for person, x in self.x.items()),
        )
        self.cards_top = HEADER_TOP + HEADING_HEIGHT
        cards_bottom = (
            self.cards_top + (len(self.sites) - 1) * STAGGER + SITE_CARD_HEIGHT
        )
        self.headers_top = max(HEADER_TOP, cards_bottom - HEADER_HEIGHT)
        self.rows_top = self.headers_top + HEADER_HEIGHT + ROWS_GAP
        self.row = _row_height(protocol)
        self.bottom = self.rows_top + len(protocol.steps) * self.row
        self.arrows = {
            step.number: self._place_arrows(step)
            for step in protocol.steps
            if step.method
        }

    # The layout

    def _half(self, person: str) -> float:
        """Return half the width of a participant's header."""
        if person in self.sites:
            return self.card_width / 2
        return header_width(self.labels[person]) / 2

    def _lanes(self) -> dict[str, float]:
        """Place each lane's middle, from left to right.

        Lanes are far enough apart for their headers and for the label of every wide
        arrow.
        """
        wide = [
            (sender, receiver, step.text)
            for step in self.protocol.steps
            if step.method == "channel"
            for sender, receiver in step.sends
        ]
        placed: dict[str, float] = {}
        before = None
        for person in self.protocol.participants:
            if before is None:
                x = FIRST_LANE
            elif person in self.sites and before in self.sites:
                x = placed[before] + self.site_gap
            else:
                apart = self._half(before) + HEADER_GAP + self._half(person)
                x = placed[before] + max(LANE_GAP, apart)
            for sender, receiver, text in wide:
                other = {sender: receiver, receiver: sender}.get(person)
                if other in placed:
                    x = max(x, placed[other] + wide_length(text))
            placed[person], before = x, person
        return placed

    def _top(self, step: Step) -> float:
        """Return the top of a step's row."""
        return self.rows_top + (step.number - 1) * self.row

    def _middle(self, step: Step) -> float:
        """Return the middle of a step's row."""
        return self._top(step) + self.row / 2

    def _place_arrows(self, step: Step) -> list[Arrow]:
        """Return each arrow of a transfer, from the top of its row down.

        The longest wide arrow carries any items, so it is in front, at the bottom. The
        shortest thin arrow is on top if it runs right, and at the bottom if it runs
        left.
        """
        if step.method == "channel":
            pairs = sorted(
                step.sends, key=lambda pair: abs(self.x[pair[0]] - self.x[pair[1]])
            )
            gap = STACK_STEP
        else:
            pairs = sorted(
                step.sends, key=lambda pair: self.x[pair[1]] - self.x[pair[0]]
            )
            gap = _thin_gap(step)
        top = self._middle(step) - (len(pairs) - 1) * gap / 2
        return [(*pair, top + n * gap) for n, pair in enumerate(pairs)]

    def _people(self, role: str) -> list[str]:
        """List whose lanes have ``role``'s item lines."""
        return self.sites if role == Role.SITE else [self.protocol.holder(role)]

    def _item_x(self, name: str, role: str, person: str) -> float:
        """Return where an item's line runs down the lane of ``person``, in ``role``."""
        return self.x[person] + ITEM_LANES[name][role]

    def _groups(self, step: Step) -> list[list[str]]:
        """List the pills of a command or action, each with whose lanes it covers."""
        doing = [person for person in self.x if person in step.people]
        sites = [person for person in doing if person in self.sites]
        return [
            sites if person in sites else [person]
            for person in doing
            if person not in sites[1:]
        ]

    def _pill_span(self, step: Step, group: list[str]) -> tuple[float, float]:
        """Return the middle and the width of the pill that covers ``group``."""
        left, right = self.x[group[0]], self.x[group[-1]]
        width = max(pill_width(step.text), right - left + 2 * PILL_REACH)
        return (left + right) / 2, width

    def _carrier(self, step: Step, role: str) -> Arrow:
        """Return the arrow whose file carries items to ``role``.

        If each site sends or receives one, it is the first site's.
        """
        senders = {self._people(r)[0] for r in step.senders}
        receiver = self._people(role)[0]
        [found] = [
            arrow
            for arrow in self.arrows[step.number]
            if arrow[1] == receiver and arrow[0] in senders
        ]
        return found

    def _line_ys(self, step: Step, role: str) -> dict[str, float]:
        """Return how far down each item's line crosses, in the file for ``role``."""
        if step.method == "channel":
            y = self._carrier(step, role)[2] + LINES_DROP
        else:
            y = self.arrows[step.number][-1][2] + UNDER
        names = _holds(step, role)
        top = y - (len(names) - 1) * ITEM_GAP / 2
        return {name: top + n * ITEM_GAP for n, name in enumerate(names)}

    def _find_lines(self, name: str) -> list[list[tuple[float, float]]]:
        """Return the corners of each of an item's lines, from its ring to a bar."""
        made = _made(self.protocol, name)
        [maker] = made.roles

        def ending(role: str) -> float:
            """Return where ``role`` first deletes the item."""
            end = next(
                s for s in self.protocol.steps if name in s.deletes and role in s.roles
            )
            return self._middle(end) - PILL_HEIGHT / 2

        top = self._middle(made) + PILL_HEIGHT / 2 + RING_DROP
        starts = [(self._item_x(name, maker, p), top) for p in self._people(maker)]
        found: list[list[tuple[float, float]]] = []
        for step in self.protocol.steps:
            for role, items in step.carries.items():
                if name in items:
                    y = self._line_ys(step, role)[name]
                    ends = [self._item_x(name, role, p) for p in self._people(role)]
                    found += [
                        [start, (start[0], y), (x, y), (x, ending(role))]
                        for start in starts
                        for x in ends
                    ]
        if not found or _kept(self.protocol, name):
            found += [[start, (start[0], ending(maker))] for start in starts]
        return found

    @cached_property
    def lines(self) -> dict[str, list[list[tuple[float, float]]]]:
        """Return the corners of the lines of every item that the protocol makes."""
        made = {item for step in self.protocol.steps for item in step.makes}
        return {name: self._find_lines(name) for name in ITEM_LANES if name in made}

    def _in_lane(self, person: str, step: Step) -> list[int]:
        """List how far right of ``person``'s lane its item lines run in a row."""
        top = self._top(step)
        bottom = top + self.row
        return [
            offset
            for name, found in self.lines.items()
            for role, offset in ITEM_LANES[name].items()
            if person in self._people(role)
            for points in found
            for (x1, y1), (x2, y2) in pairwise(points)
            if x1 == x2 == self._item_x(name, role, person) and y1 < bottom and y2 > top
        ]

    def _edge(self, step: Step, person: str, side: int) -> float:
        """Return where an arrow meets ``person``'s lane, on its right (1) or left (-1).

        If items are drawn, it stops short of the outermost item line on that side.
        """
        margin = WIDE_MARGIN if step.method == "channel" else THIN_MARGIN
        around = [] if self.highlight else self._in_lane(person, step)
        furthest = max([0, *(side * offset for offset in around)])
        return self.x[person] + side * (furthest + margin)

    def _breaks(self, person: str) -> list[tuple[float, float]]:
        """Return where to break the line of ``person``'s lane, from top to bottom.

        The line would show through a faded pill, and an arrow that passes over the line
        could seem to end there.
        """
        x = self.x[person]
        found = []
        for step in self.protocol.steps:
            middle = self._middle(step)
            if not step.method:
                if person in step.people:
                    found.append((middle - PILL_HEIGHT / 2, middle + PILL_HEIGHT / 2))
                continue
            half = ARROW_HEIGHT / 2 if step.method == "channel" else THIN_BREAK
            for sender, receiver, y in self.arrows[step.number]:
                low, high = sorted((self.x[sender], self.x[receiver]))
                if low < x < high:
                    found.append((y - half, y + half))
        merged: list[tuple[float, float]] = []
        for top, bottom in sorted(found):
            if merged and top <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(bottom, merged[-1][1]))
            else:
                merged.append((top, bottom))
        return merged

    def _lane_top(self, person: str) -> float:
        """Return where a lane's line starts, which is under the lowest card on it."""
        if person not in self.sites:
            return self.headers_top + HEADER_HEIGHT
        x = self.x[person]
        n = max(
            n
            for n, site in enumerate(self.sites)
            if abs(self.x[site] - x) < self.card_width / 2
        )
        return self.cards_top + n * STAGGER + SITE_CARD_HEIGHT

    # The parts

    def _fade(self, step: Step, *people: str) -> str:
        """Return the class that fades a mark of ``people``, or nothing.

        A mark is faded if the reader has a part in the step, but not in the mark. If
        they have no part in the step, the whole row is faded, so its marks are not.
        """
        reader = self.highlight
        own = reader in step.people and reader not in people
        return " faded" if own else ""

    def _own(self, person: str) -> str:
        return " own" if person == self.highlight else ""

    def _headers(self) -> list[str]:
        """Draw the lanes' headers, with the sites' as a stack of cards."""
        middle = self.headers_top + HEADER_HEIGHT / 2
        parts = [_text(NUMBER_X, middle, "Step", kind="number-heading")]
        for person, x in self.x.items():
            if person in self.sites:
                continue
            lines = header_lines(self.labels[person])
            width = header_width(self.labels[person])
            first = middle - (len(lines) - 1) * HEADER_LEADING / 2
            texts = "".join(
                _text(x, first + n * HEADER_LEADING, line)
                for n, line in enumerate(lines)
            )
            parts.append(
                f'<g class="lane{self._own(person)}" data-lane="{_escaped(person)}">'
                f'<rect x="{_n(x - width / 2)}" y="{_n(self.headers_top)}" '
                f'width="{_n(width)}" height="{HEADER_HEIGHT}" rx="4"/>'
                f"{texts}</g>"
            )
        left, right = self.x[self.sites[0]], self.x[self.sites[-1]]
        parts.append(
            _text(
                (left + right) / 2,
                HEADER_TOP + HEADING_HEIGHT / 2 - 1,
                SITES_HEADING,
                kind="sites-heading",
            )
        )
        for n, site in enumerate(self.sites):
            top = self.cards_top + n * STAGGER
            front = n == len(self.sites) - 1
            shows = SITE_CARD_HEIGHT if front else STAGGER
            x = self.x[site]
            parts.append(
                f'<g class="lane{self._own(site)}" data-lane="{_escaped(site)}">'
                f'<rect x="{_n(x - self.card_width / 2)}" y="{_n(top)}" '
                f'width="{_n(self.card_width)}" height="{SITE_CARD_HEIGHT}" rx="4"/>'
                f"{_text(x, top + shows / 2, site)}</g>"
            )
        return parts

    def _lifelines(self) -> list[str]:
        """Draw each lane's line, broken where a pill or an arrow covers it."""
        parts = []
        for person, x in self.x.items():
            ends = [self._lane_top(person)]
            for top, bottom in self._breaks(person):
                ends += [top, bottom]
            ends.append(self.bottom)
            parts += [
                f'<line class="lifeline{self._own(person)}" '
                f'data-lane="{_escaped(person)}" x1="{_n(x)}" '
                f'y1="{_n(top)}" x2="{_n(x)}" y2="{_n(bottom)}"/>'
                for top, bottom in paired(ends[::2], ends[1::2])
            ]
        return parts

    def _pills(self, step: Step) -> list[str]:
        """Draw a command's or action's pills, one across the sites' lanes."""
        parts = []
        middle = self._middle(step)
        for group in self._groups(step):
            x, width = self._pill_span(step, group)
            fade = self._fade(step, *group)
            parts.append(
                f'<g class="pill {step.kind}{fade}" '
                f'data-lanes="{_escaped(" ".join(group))}">'
                f'<rect x="{_n(x - width / 2)}" y="{_n(middle - PILL_HEIGHT / 2)}" '
                f'width="{_n(width)}" height="{PILL_HEIGHT}" '
                f'rx="{PILL_HEIGHT / 2:g}"/>'
                f"{_text(x, middle, step.text)}</g>"
            )
        return parts

    def _arrow(
        self, step: Step, sender: str, receiver: str, parts: Iterable[str]
    ) -> str:
        """Draw an arrow made of ``parts``."""
        fade = self._fade(step, sender, receiver)
        return (
            f'<g class="arrow {step.method}{_shaded(step)}{fade}" '
            f'data-from="{_escaped(sender)}" '
            f'data-to="{_escaped(receiver)}">{"".join(parts)}</g>'
        )

    def _transfer(self, step: Step) -> list[str]:
        """Draw a transfer's arrows, with their one label."""
        arrows = self.arrows[step.number]
        ends = []
        for sender, receiver, _ in arrows:
            side = 1 if self.x[receiver] > self.x[sender] else -1
            ends.append(
                (self._edge(step, sender, side), self._edge(step, receiver, -side))
            )
        if step.method == "channel":
            return self._channel(step, ends)
        # The longest is first, so that each head is on top of the longer arrows' lines.
        drawn = [
            self._arrow(step, sender, receiver, [_thin(start, tip, y)])
            for (sender, receiver, y), (start, tip) in sorted(
                paired(arrows, ends), key=lambda arrow: -abs(arrow[1][1] - arrow[1][0])
            )
        ]
        width = label_gap(step.text)
        starts = [start for start, _ in ends]
        direction = 1 if ends[0][1] > ends[0][0] else -1
        nearest = max(starts) if direction == 1 else min(starts)
        x = nearest + direction * (LABEL_OFFSET + width / 2)
        top, bottom = arrows[0][2] - THIN, arrows[-1][2] + THIN
        return [
            *drawn,
            (
                f'<rect class="label-back{_shaded(step)}" x="{_n(x - width / 2)}" '
                f'y="{_n(top)}" width="{_n(width)}" height="{_n(bottom - top)}"/>'
            ),
            _text(x, self._middle(step), step.text, kind="label"),
        ]

    def _channel(self, step: Step, ends: list[tuple[float, float]]) -> list[str]:
        """Draw a stack of wide arrows, its label, and its items' lines.

        The reader's arrow is in front, or the longest if there is no reader's. It holds
        the label, in the middle of the stretch that every arrow covers.
        """
        arrows = self.arrows[step.number]
        drawn = {
            arrow[:2]: self._arrow(
                step, *arrow[:2], [_wide(start, tip, arrow[2], ARROW_HEIGHT)]
            )
            for arrow, (start, tip) in paired(arrows, ends)
        }
        order = sorted(drawn, key=lambda pair: self.highlight in pair)
        starts, tips = [start for start, _ in ends], [tip for _, tip in ends]
        if tips[0] > starts[0]:
            left, right = max(starts), min(tips) - WIDE_HEAD[0]
        else:
            left, right = max(tips) + WIDE_HEAD[0], min(starts)
        crossing = []
        if not self.highlight:
            for role in step.carries:
                arrow = self._carrier(step, role)
                start, tip = ends[arrows.index(arrow)]
                crossing += [
                    (item, at, start, tip)
                    for item, at in self._line_ys(step, role).items()
                ]
        [front] = [arrow for arrow in arrows if arrow[:2] == order[-1]]
        y = front[2] - (LABEL_RISE if crossing else 0)
        label = _text((left + right) / 2, y, step.text, kind="label")
        parts = [*(drawn[pair] for pair in order), f'<g class="channel">{label}</g>']
        for item, at, start, tip in crossing:
            across = f"M {_n(start)} {_n(at)} H {_n(tip)}"
            parts.append(
                f'<g class="item" data-item="{item}">'
                f'<path class="edge" d="{across}"/>'
                f'<path d="{across}" style="stroke: {_colour(item)}"/></g>'
            )
        return parts

    def _item_lines(self) -> list[str]:
        """Draw every item's lines, which the rows go on top of.

        Only the line of an item that its sender keeps crosses another line. A gap shows
        the other line passing under it. So the lines are in the reverse order of
        ITEM_LANES, which draws the line on top later.
        """
        parts = []
        for name, found in reversed(self.lines.items()):
            kept = _kept(self.protocol, name)
            d = " ".join(_path(points) for points in found)
            gaps = " ".join(
                f"M {_n(x1)} {_n(y1)} H {_n(x2)}"
                for points in found
                for (x1, y1), (x2, y2) in pairwise(points)
                if kept and y1 == y2
            )
            parts.append(
                f'<g class="item" data-item="{name}">'
                + (f'<path class="back" d="{gaps}"/>' if gaps else "")
                + f'<path d="{d}" style="stroke: {_colour(name)}"/></g>'
            )
        return parts

    def _item_marks(self) -> list[str]:
        """Draw each item's ring, name and bars, which go on top of the rows."""
        parts = []
        for name, found in self.lines.items():
            colour = _colour(name)
            made = _made(self.protocol, name)
            [maker] = made.roles
            person = self._people(maker)[0]
            [group] = [g for g in self._groups(made) if person in g]
            middle, width = self._pill_span(made, group)
            x = middle + width / 2 + 7
            parts += [
                f'<g class="item" data-item="{name}">',
                *(_ring(*at, colour) for at in dict.fromkeys(p[0] for p in found)),
                *(_bar(*at, colour) for at in dict.fromkeys(p[-1] for p in found)),
                _text(x, self._middle(made), name, colour=colour) + "</g>",
            ]
        return parts

    def _key(self) -> list[str]:
        """Draw the key, under the rows."""
        y = self.bottom + KEY_HEIGHT / 2
        parts = [
            f'<g class="arrow channel">{_wide(40, 72, y, 10)}</g>',
            _text(80, y, "Secure channel"),
            f'<g class="arrow email">{_thin(190, 222, y)}</g>',
            _text(230, y, "Encrypted email"),
            _pill_sample("command", 345, y),
            _text(381, y, "pprl command"),
            _pill_sample("action", 485, y),
            _text(521, y, "Other action"),
        ]
        if not self.highlight:
            colour = _colour("hashes")
            parts += [
                (
                    f'<g class="item"><path d="M 622 {_n(y - 6)} V {_n(y + 9)}" '
                    f'style="stroke: {colour}"/>{_ring(622, y - 6, colour)}</g>'
                ),
                _text(634, y, "Sensitive item made"),
                (
                    f'<g class="item"><path d="M 782 {_n(y - 8)} V {_n(y + 6)}" '
                    f'style="stroke: {colour}"/>{_bar(782, y + 6, colour)}</g>'
                ),
                _text(794, y, "Sensitive item deleted"),
            ]
        return ['<g class="key">', *parts, "</g>"]

    def _title(self) -> str:
        if not self.highlight:
            return "with what each file holds"
        who = self.protocol.participants[self.highlight]
        names = [
            str(who.site) if role == Role.SITE else ROLE_WORDS[role]
            for role in who.roles
        ]
        return f"with the steps of {' and '.join(names)} highlighted"

    def svg(self) -> str:
        """Draw the whole diagram, with CSS variables for its colours."""
        height = _n(self.bottom + KEY_HEIGHT)
        width = _n(self.width)
        describe = description if self.highlight else _described
        desc = "\n".join(
            f"{step.number}. {describe(step)}" for step in self.protocol.steps
        )
        parts = [
            (
                '<svg xmlns="http://www.w3.org/2000/svg" class="pprl-process" '
                f'role="img" viewBox="0 0 {width} {height}" width="{width}" '
                f'height="{height}" aria-labelledby="process-title process-desc">'
            ),
            (
                '<title id="process-title">The steps of a project, '
                f"{_escaped(self._title())}</title>"
            ),
            f'<desc id="process-desc">{_escaped(desc)}</desc>',
            f"<style>\n{RULES}\n.pprl-process {{ max-width: {width}px; }}\n</style>",
            f'<rect class="backdrop" x="0" y="0" width="{width}" height="{height}"/>',
            *self._headers(),
            '<g class="bands">',
        ]
        parts += [
            f'<rect class="band{_shaded(step)}" data-step="{step.number}" x="0" '
            f'y="{_n(self._top(step))}" width="{width}" height="{_n(self.row)}"/>'
            for step in self.protocol.steps
        ]
        parts += ["</g>", *self._lifelines()]
        if not self.highlight:
            parts += self._item_lines()
        for step in self.protocol.steps:
            outside = self.highlight and self.highlight not in step.people
            fade = " faded" if outside else ""
            parts += [
                f'<g class="row{fade}" data-step="{step.number}">',
                _text(NUMBER_X, self._middle(step), str(step.number), kind="number"),
                *(self._transfer(step) if step.method else self._pills(step)),
                "</g>",
            ]
        if not self.highlight:
            parts += self._item_marks()
        parts += [*self._key(), "</svg>"]
        return "\n".join(parts) + "\n"


def draw(
    protocol: Protocol, highlight: str | None = None, scheme: str = "light"
) -> str:
    """Draw a protocol as SVG, in ``scheme``, light or dark.

    ``highlight`` is the participant whose guide the diagram is for. With none, it is
    the README's diagram, which adds the items.
    """
    return _coloured(_Drawing(protocol, highlight).svg(), COLOURS[scheme])
