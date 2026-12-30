"""Describe a crash by where it happened, and never by its data.

A crash is described by the kind of each error and the places in the code that it passed
through. A place is a module, a line and a function, so it names no folder on the
computer. An exception's text and the values of variables are always left out, because
they can quote data, such as a value from a patient file.

A crash in a worker process is described there, where its places are known, and sent to
the main process as a ``WorkerCrashError``.
"""

import errno
import hashlib
import json
from concurrent.futures import BrokenExecutor
from dataclasses import dataclass, replace
from enum import Enum, auto
from traceback import walk_tb
from typing import TYPE_CHECKING, NamedTuple

from ._shared import PACKAGE, RELEASE, is_disk_full

if TYPE_CHECKING:
    from collections.abc import Generator

# This module runs tasks in worker processes. Its places are left out of a crash's code,
# so that a fault has the same code in any process.
_WORKERS = f"{PACKAGE}._workers"
# These leave out the letters that look like other letters or digits.
_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CODE_LENGTH = 8


class Cause(Enum):
    """What stopped a run, if it is known and is no fault in pprl."""

    DISK_FULL = auto()
    OUT_OF_MEMORY = auto()
    WORKER_STOPPED = auto()


class Place(NamedTuple):
    """A place in code."""

    module: str
    line: int | None
    function: str

    @property
    def ours(self) -> bool:
        """Whether the place is in pprl's own code."""
        return self.module.partition(".")[0] == PACKAGE


@dataclass(frozen=True)
class Raised:
    """One error: its kind, and the places it passed through, outermost first.

    The places are those in pprl's code, and the place where the error was raised, even
    if that is in a library.
    """

    kind: str
    places: tuple[Place, ...]


@dataclass(frozen=True)
class Crash:
    """An error, and then those that were being handled when it was raised."""

    raised: tuple[Raised, ...]
    cause: Cause | None = None

    @property
    def kind(self) -> str:
        """The kind of the error that stopped the run."""
        return self.raised[0].kind

    @property
    def place(self) -> Place:
        """The innermost place in pprl's code that the error passed through."""
        places = self.raised[0].places
        return next((p for p in reversed(places) if p.ours), places[-1])


class WorkerCrashError(Exception):
    """Raised in place of an error in a worker process, which it describes."""

    crash: Crash

    def __init__(self, crash: Crash) -> None:
        super().__init__(crash)
        self.crash = crash


def describe(error: BaseException) -> Crash:
    """Describe ``error``, which was caught.

    >>> try:
    ...     {}["key"]
    ... except KeyError as e:
    ...     crash = describe(e)
    >>> crash.kind, crash.place.function
    ('KeyError', '<module>')
    """
    raised = []
    cause = _cause(error)
    for one in _chain(error):
        places = _places(one)
        if isinstance(one, WorkerCrashError):
            # Join the places that led to the worker to those inside it.
            first, *rest = one.crash.raised
            before = tuple(p for p in places if p.ours)
            raised += [replace(first, places=before + first.places), *rest]
            break
        raised.append(Raised(_kind(one), places))
    return Crash(tuple(raised), cause)


def _chain(error: BaseException) -> Generator[BaseException]:
    """Yield ``error``, then the error being handled when it was raised, and so on."""
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _cause(error: BaseException) -> Cause | None:
    """Say what caused ``error``, if it is known."""
    if isinstance(error, WorkerCrashError):
        return error.crash.cause
    if isinstance(error, MemoryError):
        return Cause.OUT_OF_MEMORY
    if isinstance(error, BrokenExecutor):
        return Cause.WORKER_STOPPED
    if isinstance(error, OSError) and is_disk_full(error):
        return Cause.DISK_FULL
    return None


def _kind(error: BaseException) -> str:
    """Name the kind of ``error``, with the system's own code for it if it has one.

    >>> _kind(PermissionError(errno.EACCES, "denied", "patients.csv"))
    'PermissionError (EACCES)'
    >>> _kind(ValueError("1990-01-01"))
    'ValueError'
    """
    name = type(error).__name__
    if not isinstance(error, OSError):
        return name
    windows = getattr(error, "winerror", None)
    if isinstance(windows, int):
        return f"{name} (WinError {windows})"
    number = error.errno
    code = errno.errorcode.get(number) if isinstance(number, int) else None
    return f"{name} ({code})" if code else name


def _places(error: BaseException) -> tuple[Place, ...]:
    """List the places that ``error`` passed through, as Raised holds them.

    A place that repeats, as in a function that calls itself without end, is listed
    once, where it came last.
    """
    places = [
        Place(
            str(frame.f_globals.get("__name__", "?")),
            line,
            frame.f_code.co_qualname,
        )
        for frame, line in walk_tb(error.__traceback__)
    ]
    kept = [p for p in places[:-1] if p.ours] + places[-1:]
    return tuple(reversed(dict.fromkeys(reversed(kept))))


def incident_code(crash: Crash) -> str:
    """Return a short code for ``crash`` that the user can quote, such as "7K3F-9QMX".

    The same fault has the same code on every computer. The code is a hash of this
    release, the kind of each error, and the functions that each passed through in
    pprl's code, with the innermost line. So it says nothing about the data.

    Places in libraries are left out, because they vary with the libraries' versions.
    The other lines are left out, because they vary with the process that does the work.

    >>> crash = Crash((Raised("ValueError", (Place("pprl_kit._hash", 9, "f"),)),))
    >>> len(incident_code(crash)), incident_code(crash) == incident_code(crash)
    (9, True)
    """
    identity = [RELEASE]
    for one in crash.raised:
        ours = [p for p in one.places if p.ours and p.module != _WORKERS]
        path = [(p.module, p.function) for p in ours]
        # "WinError 5" and "EACCES" can be the same fault, so leave them out.
        kind = one.kind.partition(" ")[0]
        identity.append([kind, path, ours[-1].line if ours else None])
    digest = hashlib.sha256(json.dumps(identity).encode()).digest()
    number = int.from_bytes(digest)
    code = ""
    for _ in range(_CODE_LENGTH):
        number, digit = divmod(number, len(_ALPHABET))
        code += _ALPHABET[digit]
    half = _CODE_LENGTH // 2
    return f"{code[:half]}-{code[half:]}"
