"""Check the form of settings: of a block, a number, or a list of a column's values.

Every setting is written, even one that a project does not use, so a block
that leaves one out is refused, and so is one with a setting that pprl does
not read. The settings' values are checked where they are used.

Some settings list values that a column may have. Every value in the data is
text, so each listed value is used as text too (see ``value_text``).
"""

from datetime import date, datetime
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _wording
from ._shared import is_number, is_whole_number, repeated

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ._checks import ValidationContext

# The most characters in a listed value.
LONGEST_VALUE = 200


def form_problems(
    place: str,
    block: object,
    needed: Sequence[str],
    allowed: Sequence[str] | None = None,
) -> list[str]:
    """List what is wrong with the form of ``block``, as messages.

    ``place`` says which block it is, at the start of a message. The block
    must have each of the settings ``needed``, and no setting outside
    ``allowed``, which by default is the same. The log withholds the values
    and the names that pprl does not read.

    >>> form_problems("`linkage`", {"threshold": 0.9}, ["threshold"])
    []
    >>> for problem in form_problems("`linkage`", {"b": 1}, ["a", "c"]):
    ...     print(_wording.shown_text(problem.splitlines()[0]))
    `linkage` leaves out the settings a, c.
    `linkage` has the setting b, which pprl does not read. It may have: a, c.
    """
    allowed = needed if allowed is None else allowed
    if not isinstance(block, dict):
        return [
            msg.BLOCK_INVALID(
                place=place,
                allowed=_wording.listed(allowed),
                value=_wording.supplied(_wording.shown(block)),
            )
        ]
    problems = []
    missing = [key for key in needed if key not in block]
    if missing:
        problems.append(msg.SETTINGS_MISSING(place=place, keys=missing))
    unknown = sorted(str(key) for key in block if key not in allowed)
    if unknown:
        problems.append(
            msg.SETTINGS_UNKNOWN(
                place=place,
                keys=[_wording.supplied(key) for key in unknown],
                allowed=_wording.listed(allowed),
            )
        )
    return problems


def check_number_in_range(
    ctx: ValidationContext,
    label: str,
    message: _wording.Message,
    value: object,
    lo: float = 0.0,
    *,
    hi: float = 1.0,
) -> None:
    """Check that value is a number within [lo, hi], or fail with ``message``."""
    if not is_number(value) or not (lo <= value <= hi):
        ctx.fail(label, message(value=_wording.shown(value)))


def value_text(value: object) -> str | None:
    """Return a listed value as text, or None if it can't be used.

    YAML reads a value such as 1 or 2024-01-01, written without quotes, as a
    number or a date. Those two have the same form as text. Any other value
    may not: 1.50 would become 1.5, and an empty value None.

    >>> [value_text(v) for v in ("a", 1, date(2024, 1, 1))]
    ['a', '1', '2024-01-01']
    >>> [value_text(v) for v in (None, True, 1.5, datetime(2024, 1, 1), [1])]
    [None, None, None, None, None]
    """
    if isinstance(value, str):
        return value
    is_date = isinstance(value, date) and not isinstance(value, datetime)
    return str(value) if is_date or is_whole_number(value) else None


def value_texts(values: Iterable) -> list:
    """Return listed ``values`` as text.

    A value that can't be used stays as it is, for ``values_problem`` to find.

    >>> value_texts(["a", 1, 1.5])
    ['a', '1', 1.5]
    """
    texts = ((value, value_text(value)) for value in values)
    return [value if text is None else text for value, text in texts]


def values_problem(
    place: str, values: list, most: int, *, empty_allowed: bool
) -> str | None:
    """Find what is wrong with listed ``values``, or return None if nothing is.

    There may be at most ``most`` of them. Each must be text, a whole number
    or a date, of at most LONGEST_VALUE characters, and be listed once. An
    empty value is listed only if ``empty_allowed``. ``place`` says where they
    are listed, at the start of the message.

    >>> values_problem("`scale`", ["a", 1], 2, empty_allowed=False)
    >>> for values in (["1", 1], ["a", "b", "c"], ["a", ""]):
    ...     problem = values_problem("`scale`", values, 2, empty_allowed=False)
    ...     print(_wording.shown_text(problem.splitlines()[0]))
    `scale` lists 1 more than once.
    `scale` should list 2 or fewer values, but lists 3.
    `scale` lists an empty value, "".
    """
    if len(values) > most:
        return msg.VALUES_TOO_MANY(place=place, most=most, count=len(values))
    for value in values:
        if value_text(value) is None:
            problem = msg.VALUE_PROBLEMS["form"](value=_wording.shown_listed(value))
            return msg.VALUES_INVALID(place=place, problem=problem)
    texts = value_texts(values)
    if not empty_allowed and "" in texts:
        return msg.VALUE_EMPTY(place=place)
    if (length := max(map(len, texts), default=0)) > LONGEST_VALUE:
        return msg.VALUE_TOO_LONG(place=place, length=length, longest=LONGEST_VALUE)
    if twice := repeated(texts):
        problem = msg.VALUE_PROBLEMS["repeated"](values=_wording.listed(twice))
        return msg.VALUES_INVALID(place=place, problem=problem)
    return None
