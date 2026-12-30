"""Check the names that become part of a path: the sites' and the tables'.

Each name must be safe in a path on Windows, macOS and Linux, whichever system chose
it.
"""

import ntpath
import re
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _wording
from ._shared import Role, repeated

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ._checks import ValidationContext
    from ._wording import Message

PATTERN = "[A-Za-z0-9_]+"
# File systems allow about 255 characters in a file name, and Windows allows about
# 260 in a whole path.
LONGEST = 64

# The kinds of name.
SITE, TABLE = "site", "table"
# A site cannot have the name of a role, because both name files and folders.
_TAKEN = {SITE: tuple(str(role) for role in Role if role != Role.SITE), TABLE: ()}


def _fault(name: object, what: str) -> Message | None:
    """Return the message for the first rule that ``name`` breaks, or None."""
    if not isinstance(name, str):
        return msg.NAMES_NOT_TEXT
    if not re.fullmatch(PATTERN, name):
        return msg.NAMES_BAD_CHARACTERS
    if len(name) > LONGEST:
        return msg.NAMES_TOO_LONG
    if ntpath.isreserved(name):
        return msg.NAMES_OF_DEVICES
    if name.lower() in _TAKEN[what]:
        return msg.NAMES_OF_ROLES
    return None


def is_name(name: object, what: str) -> bool:
    """Tell whether ``name`` can name a site or a table, as ``what`` says.

    >>> [is_name(name, SITE) for name in ("site_a", "Hospital1", "site a", "con")]
    [True, True, False, False]
    >>> is_name("merge", SITE), is_name("merge", TABLE)
    (False, True)
    """
    return _fault(name, what) is None


def problems(names: Iterable[object], what: str) -> Iterator[str]:
    """Return a message for each rule that any of ``names`` breaks.

    Names that differ only by upper and lower case count as repeated, because Windows
    and macOS would give them the same file.

    >>> for problem in problems(["site_a", "SITE_A", "site_b"], SITE):
    ...     print(problem.splitlines()[0])
    More than one site has the same name, ignoring upper and lower case: site_a, SITE_A.
    """
    names = list(names)
    broken: dict[Message, list[object]] = {}
    for name in names:
        if fault := _fault(name, what):
            broken.setdefault(fault, []).append(name)
    texts = [name for name in names if isinstance(name, str)]
    twice = repeated(name.lower() for name in texts)
    if twice:
        broken[msg.NAMES_REPEATED] = [n for n in texts if n.lower() in twice]
    values = {
        "what": what,
        "example": msg.NAME_EXAMPLES[what],
        "longest": LONGEST,
        "taken": _wording.listed(_TAKEN[what]),
    }
    for message, found in broken.items():
        yield message(names=_wording.listed(map(_shortened, found)), **values)


def _shortened(name: object) -> str:
    """Write a name for a message, and shorten one that is too long."""
    text = _wording.shown(name)
    return text if len(text) <= LONGEST else f"{text[:LONGEST]}..."


def check_names(
    ctx: ValidationContext, label: str, names: Iterable[object], what: str
) -> bool:
    """Record each problem with ``names``, and return whether every name is good."""
    found = list(problems(names, what))
    for problem in found:
        ctx.fail(label, problem)
    return not found
