"""Fill in pprl's message templates, and write values for messages.

Every template is a ``Message``: a problem, a result, a label, or a line of the log or
of help. Text with nothing to fill in is a plain string.

A count is written with its noun as the placeholder's format. ``{count:row(s)}`` gives
"1 row" or "1,200 rows". Given a list, ``{rows:row(s)}`` gives "row 7" or "rows 7, 9 and
5 more".

A problem's fix is on a line of its own that starts with the [IDEA] tag. So a message as
plain text reads as the terminal shows it.

Text that the user supplied is marked where it enters a message. The terminal shows it,
but the log withholds it.
"""

import contextlib
import numbers
import re
import string
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence

_section: str = ""
_settings_writer: bool = False  # Whether a command on the project is running
_log_name: str | None = None  # The open log's file name, if any


def begin_section(section: str) -> None:
    """Group the messages defined after this call under the heading ``section``.

    The generated document that lists every message has these headings.
    """
    global _section  # noqa: PLW0603 (tracks the catalog's state while it is defined)
    _section = section


# This is for a problem that only the coordinator can fix, or that the user cannot see
# how to fix. A message fills in {log} itself.
ESCALATE = "Send {log} to the coordinator by encrypted email."
# If no log is open, the problem is only on screen, so the user sends that.
NO_LOG = "this message"

ACT, ESCALATES, SETTINGS = "act", "escalate", "settings"


@contextlib.contextmanager
def for_settings_writer() -> Generator[None]:
    """Within the block, show settings problems with the coordinator's fix.

    The commands on the project run inside this block, because the coordinator writes
    the settings.
    """
    global _settings_writer  # noqa: PLW0603 (see above)
    before, _settings_writer = _settings_writer, True
    try:
        yield
    finally:
        _settings_writer = before


@contextlib.contextmanager
def naming_log(name: str) -> Generator[None]:
    """Within the block, messages that mention the log call it ``name``."""
    global _log_name  # noqa: PLW0603 (see above)
    before, _log_name = _log_name, name
    try:
        yield
    finally:
        _log_name = before


@dataclass(frozen=True)
class Message:
    """A message template. Call it with its {placeholders} to get the text to show.

    Its ``kind`` says what the fix asks of the user:

    * ``ACT``: do what ``fix`` says.
    * ``ESCALATES``: do what ``fix`` says, if anything, and then send the log to the
      coordinator. If no log is open, send the message.
    * ``SETTINGS``: only the coordinator can fix the project's settings. So the
      coordinator sees ``fix``, and any other user is asked to send the log.
    """

    text: str
    fix: str = ""
    kind: str = ACT
    section: str = field(default_factory=lambda: _section, compare=False)

    @property
    def user_fix(self) -> str:
        """The fix that is shown to a user who does not write the settings."""
        if self.kind == ESCALATES:
            return " ".join(filter(None, (self.fix, ESCALATE)))
        if self.kind == SETTINGS:
            return ESCALATE
        return self.fix

    def __call__(self, **values: object) -> str:
        fix = self.fix if self.kind == SETTINGS and _settings_writer else self.user_fix
        values = {"log": _log_name or NO_LOG} | values
        text = _Filled(self._filled(_FORMATTER, fix, values))
        text.bold = self._filled(_BOLD_FORMATTER, fix, values)
        return text

    def _filled(
        self, formatter: string.Formatter, fix: str | None, values: dict
    ) -> str:
        text = formatter.format(self.text, **values)
        if fix:
            text += "\n" + FIX_PREFIX + formatter.format(fix, **values)
        return text


class _Filled(str):
    """A message's text. ``bold`` holds the same text with counts in bold."""

    __slots__ = ("bold",)
    bold: str


BOLD, NORMAL = "\x1b[1m", "\x1b[22m"
# Matches a placeholder format that names what it counts, such as row(s) or hash(es).
_NOUN = re.compile(r"[A-Za-z][A-Za-z_ -]*\((s|es)\)")


class _Formatter(string.Formatter):
    """Like str.format, but accept a noun as a format, and refuse None as a value.

    >>> _Formatter().format("{site}", site="site_a", log=None)
    'site_a'
    >>> _Formatter().format("{site}", site=None)
    Traceback (most recent call last):
    TypeError: The placeholder {site} has no value.
    """

    def get_value(
        self, key: int | str, args: Sequence[object], kwargs: Mapping[str, object]
    ) -> object:
        value = super().get_value(key, args, kwargs)
        if value is None:
            problem = f"The placeholder {{{key}}} has no value."
            raise TypeError(problem)
        return value

    def format_field(self, value: object, format_spec: str) -> str:
        if _NOUN.fullmatch(format_spec):
            return counted(value, format_spec)
        return super().format_field(value, format_spec)


class _BoldFormatter(_Formatter):
    """Like _Formatter, but writes counts in bold."""

    def format_field(self, value: object, format_spec: str) -> str:
        text = super().format_field(value, format_spec)
        return f"{BOLD}{text}{NORMAL}" if _NOUN.fullmatch(format_spec) else text


_FORMATTER = _Formatter()
_BOLD_FORMATTER = _BoldFormatter()


# This starts the line of a message's fix.
FIX_PREFIX = "[IDEA] "

# A message lists at most this many items, then says how many more there are.
LISTED_AT_MOST = 20


def template_pattern(
    template: str, *, named: bool = False, details: Mapping[str, str] | None = None
) -> str:
    """Make a regular expression that matches text made from a message template.

    Each {placeholder} matches any text, or only the text that ``details`` gives for it.
    If ``named``, each becomes a group with the placeholder's name.

    >>> pattern = template_pattern("{count:row(s)} of {site}", named=True)
    >>> re.fullmatch(pattern, "3 rows of site_a")["site"]
    'site_a'
    >>> pattern = template_pattern("{count:row(s)} of {site}", details={"site": "a"})
    >>> [bool(re.fullmatch(pattern, f"3 rows of {site}")) for site in ("a", "b")]
    [True, False]
    """
    details = details or {}
    parts = []
    for literal, name, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if name is not None and name in details:
            parts.append(re.escape(details[name]))
        elif name is not None:
            parts.append(f"(?P<{name}>.*?)" if named else ".*?")
    return "".join(parts)


# These are not control characters, but they change how the text after them is
# shown. They set the direction of text, or end a line or paragraph.
_LAYOUT_CHARACTERS = frozenset(
    "\u061c\u200e\u200f\u2028\u2029"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
)
# The ranges are the control characters: Unicode's category Cc.
_UNSHOWN = re.compile(f"[\x00-\x1f\x7f-\x9f{''.join(sorted(_LAYOUT_CHARACTERS))}]")


def control_character(value: str) -> str | None:
    r"""Return the first character of ``value`` that can change what is shown, or None.

    This is a control character, which a terminal may act on, or one of
    _LAYOUT_CHARACTERS. Letters from every script are allowed.

    >>> [control_character(v) for v in ("Zoë Example", "a\x1b[2J", "a\u202eb")]
    [None, '\x1b', '\u202e']
    """
    found = _UNSHOWN.search(value)
    return found.group() if found else None


def escaped(text: str) -> str:
    r"""Write each character of ``text`` that can change what is shown as an escape.

    Text from a file, or a file's name, can come from someone else. A message must not
    let it act on the terminal, or change how the rest of the message is shown.

    >>> print(escaped("Zoë\x1b[2J\u202e"))
    Zoë\x1b[2J\u202e
    """
    return _UNSHOWN.sub(lambda found: repr(found.group())[1:-1], text)


def shown(value: object) -> str:
    """Write a config value as the user wrote it.

    >>> shown(None), shown("high"), shown([0.9, 1.5]), shown(True), shown("")
    ('missing', 'high', '[0.9, 1.5]', 'true', 'empty')
    >>> shown(False), shown({"bits": 1024})
    ('false', 'a block of settings')
    """
    if value is None:
        return "missing"
    if isinstance(value, (str, list, dict)) and len(value) == 0:
        return "empty"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(shown(v) for v in value) + "]"
    if isinstance(value, dict):
        return "a block of settings"
    return escaped(str(value))


def shown_listed(value: object) -> str:
    """Write a value from a list in a config. None is the null that the user wrote.

    >>> shown_listed(None), shown_listed(True), shown_listed(2)
    ('null', 'true', '2')
    """
    return "null" if value is None else shown(value)


def written(value: object, longest: int) -> str:
    r"""Write a value from a config that names something.

    Text is in quotes, and cut to its first ``longest`` characters. A character that
    would not show is written as an escape.

    >>> [written(v, 5) for v in ("a\nb", " name", "", "abcdef", 2024, None)]
    ['"a\\nb"', '" name"', '""', '"abcde"...', '2024', 'null']
    >>> written("a\\b", 5)
    '"a\\b"'
    """
    if not isinstance(value, str):
        return "null" if value is None else shown(value)
    text = "".join(c if c.isprintable() else repr(c)[1:-1] for c in value[:longest])
    return f'"{text}"' + ("..." if len(value) > longest else "")


def listed(items: Iterable[object]) -> str:
    """Join items with commas.

    >>> listed(["name", "dob"])
    'name, dob'
    """
    return ", ".join(str(item) for item in items)


def listed_and(items: Iterable[object]) -> str:
    """Join items with commas and a final "and".

    >>> listed_and(["patients.csv"]), listed_and(["a", "b", "c"])
    ('patients.csv', 'a, b and c')
    """
    *rest, last = (str(item) for item in items)
    return f"{listed(rest)} and {last}" if rest else last


# These mark text that the user supplied, such as a folder name, a typed answer, or the
# name of a column in an export. The log, which is sent to others, has WITHHELD in its
# place.
SUPPLIED_START, SUPPLIED_END = "", ""
SUPPLIED = re.compile(f"{SUPPLIED_START}[^{SUPPLIED_END}]*{SUPPLIED_END}")
WITHHELD = "<withheld>"


def supplied(value: object) -> str:
    """Mark ``value`` as text that the user supplied, and escape it.

    >>> logged(f"Workspace: {supplied('study-2026')}")
    'Workspace: <withheld>'
    >>> shown_text(f"Workspace: {supplied('study-2026')}")
    'Workspace: study-2026'

    Text that is already marked, in whole or in part, is marked once.

    >>> marked = supplied(f"{supplied('study-2026')}/patients.csv")
    >>> logged(marked), shown_text(marked)
    ('<withheld>', 'study-2026/patients.csv')
    """
    text = str(value).replace(SUPPLIED_START, "").replace(SUPPLIED_END, "")
    return f"{SUPPLIED_START}{escaped(text)}{SUPPLIED_END}"


def supplied_list(items: Iterable[object]) -> str:
    """Join items with commas, and mark each as text that the user supplied.

    >>> logged(supplied_list(["Name", "DOB"]))
    '<withheld>, <withheld>'
    """
    return listed(supplied(item) for item in items)


def logged(text: str) -> str:
    """Return ``text`` as the log writes it, with user-supplied text withheld."""
    return SUPPLIED.sub(WITHHELD, text)


def shown_text(text: str) -> str:
    """Return ``text`` as the terminal shows it."""
    return text.replace(SUPPLIED_START, "").replace(SUPPLIED_END, "")


def counted(value: object, noun: str) -> str:
    """Write a count or a list with ``noun`` in the singular or plural.

    >>> counted(1, "row(s)"), counted(1200, "hash(es)")
    ('1 row', '1,200 hashes')
    >>> counted([7], "row(s)"), counted([7, 9], "blank row(s)")
    ('row 7', 'blank rows 7, 9')
    >>> counted(True, "row(s)")
    Traceback (most recent call last):
        ...
    TypeError: row(s) counts a number or a list, not True
    """
    if isinstance(value, bool | str):
        msg = f"{noun} counts a number or a list, not {value!r}"
        raise TypeError(msg)
    one = re.sub(r"\(e?s\)", "", noun)
    many = re.sub(r"\((e?s)\)", r"\1", noun)
    if isinstance(value, numbers.Integral):  # This includes numpy's integers.
        return f"{int(value):,} {one if value == 1 else many}"
    items = value if isinstance(value, Some) else list(cast("Iterable", value))
    return f"{one if len(items) == 1 else many} {listed_some(items)}"


SIZE_UNITS = ("bytes", "KB", "MB", "GB")
_KILO = 1024  # How many of each unit are in the next


def size(count: float) -> str:
    """Write a number of bytes in a form people can read.

    >>> size(812), size(3500), size(120 * 1024**2)
    ('812 bytes', '3.4 KB', '120.0 MB')
    >>> size(1023), size(1024), size(1024**2), size(3 * 1024**3)
    ('1023 bytes', '1.0 KB', '1.0 MB', '3.0 GB')
    """
    if count < _KILO:
        return f"{count} {SIZE_UNITS[0]}"
    for unit in SIZE_UNITS[1:-1]:
        count /= _KILO
        if count < _KILO:
            return f"{count:.1f} {unit}"
    return f"{count / _KILO:.1f} {SIZE_UNITS[-1]}"


TIME_FORMAT = "%Y-%m-%d %H:%M:%S %z"


def when(moment: object) -> str:
    """Write a time, given as a datetime or in ISO 8601 text.

    >>> when("2026-11-16T09:15:02-05:00")
    '2026-11-16 09:15:02 -0500'
    >>> when(20261116)
    Traceback (most recent call last):
        ...
    TypeError: 20261116
    """
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment)
    if not isinstance(moment, datetime):
        raise TypeError(moment)
    return moment.strftime(TIME_FORMAT)


def utc_offset(moment: datetime) -> str:
    """Write the offset from UTC of ``moment``.

    >>> utc_offset(datetime.fromisoformat("2026-11-16T09:15:02-05:00"))
    'UTC-05:00'
    """
    offset = moment.strftime("%z")
    return f"UTC{offset[:3]}:{offset[3:5]}"  # pragma: no mutate, hours and minutes


def listed_some(items: Iterable[object] | Some) -> str:
    """List up to LISTED_AT_MOST items, then say how many more there are.

    >>> listed_some([3, 7])
    '3, 7'
    >>> listed_some(range(25))
    '0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 and 5 more'
    >>> listed_some(range(21)).endswith("19 and 1 more")
    True
    """
    if not isinstance(items, Some):
        items = Some.of(items)
    shown = listed(items.first)
    more = len(items) - len(items.first)
    return f"{shown} and {more:,} more" if more > 0 else shown


class Some:
    """Keep the first LISTED_AT_MOST of many items, and count them all.

    So a message about millions of rows does not hold them all in memory.

    >>> rows = Some()
    >>> for row in range(2, 30):
    ...     rows.add(row)
    >>> len(rows), listed_some(rows).endswith("20, 21 and 8 more")
    (28, True)
    """

    first: list[object]
    count: int

    def __init__(self) -> None:
        self.first, self.count = [], 0

    @classmethod
    def of(cls, items: Iterable[object]) -> Some:
        some = cls()
        some.extend(items)
        return some

    def add(self, item: object) -> None:
        self.count += 1
        if len(self.first) < LISTED_AT_MOST:
            self.first.append(item)

    def extend(self, items: Iterable[object]) -> None:
        for item in items:
            self.add(item)

    def merge(self, other: Some) -> None:
        """Add the items from ``other``, with those that it only counted."""
        self.extend(other.first)
        self.count += other.count - len(other.first)

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[object]:
        return iter(self.first)
