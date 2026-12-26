"""Keep the run log: every line a run shows, and what it found, as data.

``run_log`` opens the workspace's log for a run. Every line shown is then
appended to it, without color codes and with user-supplied text withheld,
before it is shown. A line that can't be logged is not shown: instead the run
stops with LogFailedError.

Each run's record starts with a header, and ends with its data line (see
_facts) and a footer with its exit code. ``fact`` adds to the data line, and
``info_log`` logs a line without showing it. ``logged_runs`` reads the records
back.

``held`` holds the lines shown before a log is open. ``record`` lays out a
whole record for a run that has no log.

``with silenced():`` hides all output, and logs none of it. Commands that run
other commands as steps of their own use it.
"""

import contextlib
import errno
import platform
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TextIO

from . import _facts, _system, _wording
from . import _messages as msg
from ._io import OutsideWorkspaceError, for_appending
from ._shared import RELEASE, UserFacingError, is_disk_full, now, running_build

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from datetime import datetime
    from pathlib import Path

# Matches a terminal color code. Color codes are left out of the log and
# don't count toward a line's width.
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class _State:
    """What is logged, and where. This changes as a run goes on."""

    silent: bool = False  # Whether to show and log nothing (see silenced)
    log: TextIO | None = None  # The open log, while a run is logged (see run_log)
    log_name: str = ""  # The open log's file name, for messages
    held: list | None = None  # Lines shown before a log exists (see held)
    facts: dict | None = None  # The run's data line, while it is logged (see fact)


_state = _State()


@contextlib.contextmanager
def silenced() -> Generator[None]:
    """Show and log nothing while the block runs."""
    before, _state.silent = _state.silent, True
    try:
        yield
    finally:
        _state.silent = before


class LogFailedError(UserFacingError):
    """Raised when the log could not be opened or written.

    pprl's main function catches this before its crash handler, and shows the
    message without logging it.
    """


def _reason(error: OSError) -> str:
    """Return why a log file could not be used, as a plain phrase."""
    if isinstance(error, OutsideWorkspaceError):
        kind = "outside"
    elif isinstance(error, IsADirectoryError):
        kind = "folder"
    elif getattr(error, "winerror", None) in (32, 33):  # sharing or lock violation
        kind = "in use"
    elif isinstance(error, PermissionError):
        kind = "permission"
    elif is_disk_full(error):
        kind = "full"
    elif error.errno == errno.EROFS:
        kind = "read-only"
    elif error.errno in (errno.ENOENT, errno.EIO, errno.ENXIO, errno.ENODEV):
        kind = "unreachable"
    else:
        kind = "other"
    return msg.LOG_REASONS[kind]


def _as_logged(text: str) -> str:
    """Return ``text`` as the log holds it.

    Color codes are removed, and user-supplied text is withheld.
    """
    return _wording.logged(ANSI.sub("", text))


def log_line(line: str) -> str:
    """Append a line to the open log, if there is one, and flush it.

    Flushing means a run that is killed still leaves everything it showed.
    Before a log is open, the line is held instead, if lines are being held
    (see ``held``). Return the line as logged (see _as_logged).
    """
    line = _as_logged(line)
    if _state.log is None:
        if _state.held is not None:
            _state.held.append(line)
        return line
    try:
        _state.log.write(line + "\n")
        _state.log.flush()
    except OSError as error:
        _state.log = None  # Nothing more is written to the log.
        raise LogFailedError(
            msg.LOG_WRITE_FAILED(log=_state.log_name, reason=_reason(error))
        ) from None
    return line


@contextlib.contextmanager
def held() -> Generator[list[str]]:
    """Hold every line shown in the block, as logged, when no log is open.

    pprl destroy uses this for its receipt. Yield the list of lines.
    """
    before, _state.held = _state.held, []
    try:
        yield _state.held
    finally:
        _state.held = before


def log_held(lines: Iterable[str]) -> None:
    """Append to the open log the ``lines`` that ``held`` held, in order.

    pprl invite uses this for the prompts it shows before its log is open.
    """
    for line in lines:
        log_line(line)


def is_silenced() -> bool:
    """Tell whether output is silenced (see ``silenced``)."""
    return _state.silent


@dataclass
class Run:
    """A logged run. main sets its exit code, for the log's footer."""

    exit_code: int = 1


# How a run's record starts and ends in the log.
_RUN_START = msg.LOG_HEADER.text[: msg.LOG_HEADER.text.index("{")]
_RUN_END = msg.LOG_FOOTER.text[: msg.LOG_FOOTER.text.index("{")]


@dataclass
class LoggedRun:
    """A run as the log records it (see ``logged_runs``)."""

    header: str
    system: str | None = None
    lines: list = field(default_factory=list)
    footer: str | None = None
    after: list = field(default_factory=list)


def logged_runs(text: str) -> list[LoggedRun]:
    """List the runs recorded in ``text``, oldest first.

    ``text`` is a log, or a receipt, which contains the log. For each run,
    give its header, its system line, the lines it logged, its footer (None
    if the run was killed), and the lines between its footer and the next
    run's header (a blank line). Lines before the first header, which belong
    to a receipt itself, are left out.
    """
    runs = []
    for line in text.splitlines():
        if line.startswith(_RUN_START):
            runs.append(LoggedRun(line))
        elif not runs:
            continue
        elif runs[-1].system is None:
            runs[-1].system = line
        elif runs[-1].footer is not None:
            runs[-1].after.append(line)
        elif line.startswith(_RUN_END):
            runs[-1].footer = line
        else:
            runs[-1].lines.append(line)
    return runs


def _os_name() -> str:
    """Name the operating system, for the log's header.

    For example: "Windows 11 (10.0.26100)".
    """
    name = platform.system()
    if name == "Windows":
        return f"Windows {platform.release()} ({platform.version()})"
    if name == "Darwin":
        return f"macOS {platform.mac_ver()[0]} (Darwin {platform.release()})"
    if name == "Linux":
        with contextlib.suppress(OSError, KeyError):
            name = platform.freedesktop_os_release()["PRETTY_NAME"]
    return f"{name} ({platform.release()})"


def _header(role: str, command: str, moment: datetime) -> tuple[str, str]:
    """Write a record's first two lines: who ran what, when, and on which system."""
    return (
        msg.LOG_HEADER(
            time=_wording.when(moment),
            version=RELEASE,
            role=role,
            command=command,
        ),
        msg.LOG_SYSTEM(system=_os_name(), python=platform.python_version()),
    )


def fact(key: str, value: object) -> None:
    """Record ``value`` under ``key`` in the run's data line (see _facts).

    Nothing is recorded while no run is logged, or while output is silenced
    (during a step of another command).
    """
    _facts.check(key)
    if _state.facts is not None and not _state.silent:
        _state.facts[key] = value


def add_to_fact(key: str, name: str, value: object) -> None:
    """Record ``value`` under ``name``, in the dict that ``key`` holds (see fact)."""
    known = (_state.facts or {}).get(key, {})
    fact(key, known | {name: value})


def is_logged() -> bool:
    """Tell whether a log is open, so that what is shown is also logged."""
    return _state.log is not None


def info_log(text: str) -> None:
    """Log an [INFO] line for the coordinator.

    The line is never shown. It is not logged while output is silenced
    (during a step of another command).
    """
    if not _state.silent:
        log_line(f"{msg.INFO_TAG} {text}")


def _safely[T](find: Callable[[], T]) -> T | None:
    """Return what ``find()`` finds about the computer, or None if it fails.

    An [INFO] line must never stop a run.
    """
    try:
        return find()
    except Exception:  # noqa: BLE001 (any failure at all, see above)
        return None


def _safely_dict(find: Callable[[], object]) -> dict:
    """Return what ``find()`` finds as a dict, or {} if it fails (see _safely)."""
    found = _safely(find)
    return found if isinstance(found, dict) else {}


def _run_info() -> tuple[str, ...]:
    """Write the [INFO] lines that start every run.

    They say how pprl was installed, list its packages, and describe the
    computer.
    """
    packages = msg.versions(_safely_dict(lambda: running_build().packages))
    memory = _safely(_system.total_memory)
    return (
        msg.INFO_INSTALL(how=msg.installed(_system.known_install())),
        msg.INFO_PACKAGES(packages=packages),
        msg.INFO_COMPUTER(
            cpus=_system.cpus(),
            memory=msg.INFO_UNKNOWN if memory is None else _wording.size(memory),
        ),
    )


def _data_line(facts: dict, started: float, exit_code: int) -> str:
    """Write the [INFO] data line that ends every run (see _facts).

    To what the command recorded, it adds which pprl ran, the versions of its
    packages, the exit code, how long the run took, and its peak memory.
    """
    peak = _safely(_system.peak_memory)
    return _facts.line(
        facts
        | {
            "release": RELEASE,
            "install": _system.known_install(),
            "code": _safely(lambda: running_build().code),
            "packages": _safely(lambda: running_build().packages),
            "exit_code": exit_code,
            "seconds": round(time.perf_counter() - started, 2),
            "peak_memory": peak if isinstance(peak, int) else None,
        }
    )


@dataclass
class Recorded:
    """A run that is recorded without a log (see ``record``).

    ``facts`` start its data line, and ``moment`` is when it started.
    """

    facts: dict
    moment: datetime = field(default_factory=now)
    began: float = field(default_factory=time.perf_counter)


def record(
    role: str, command: str, run: Recorded, lines: Iterable[str], exit_code: int
) -> str:
    """Lay out a run's whole record as a log section, as text.

    pprl destroy uses this for its receipt, which outlives the log it
    deletes. As in the log, user-supplied text is withheld, and the record
    ends with the data line (see _facts).
    """
    facts = run.facts | {"started": _started(run.moment)}
    data = _safely(lambda: _data_line(facts, run.began, exit_code))
    ending = ([] if data is None else [f"{msg.INFO_TAG} {data}"]) + [
        msg.LOG_FOOTER(code=exit_code)
    ]
    return "".join(
        _as_logged(line) + "\n"
        for line in (*_header(role, command, run.moment), *lines, *ending)
    )


def _started(moment: datetime) -> str:
    """Write when a run started, as its data line does (see _facts)."""
    return moment.isoformat(timespec="seconds")


@contextlib.contextmanager
def run_log(
    path: Path, role: str, command: str, about: dict | None = None
) -> Generator[Run]:
    """Log the block's run in the log file ``path``.

    Write a header, every line the block shows, the data line, and a footer
    with the exit code. The data line and the footer are written even when
    the block raises. Messages in the block give the log's file name.

    ``role`` says whose workspace it is, and ``command`` is the command as
    typed. ``about`` starts the data line (see _facts), with the role and the
    command. Raise LogFailedError if the log cannot be opened or written.
    """
    try:
        handle = for_appending(path)
    except OSError as error:
        raise LogFailedError(
            msg.LOG_OPEN_FAILED(log=path.name, reason=_reason(error))
        ) from None
    run = Run()
    started, moment = time.perf_counter(), now()
    try:
        _state.log, _state.log_name = handle, path.name
        _state.facts = dict(about or {}) | {"started": _started(moment)}
        for line in _header(role, command, moment):
            log_line(line)
        for line in _run_info():
            info_log(line)
        with _wording.naming_log(path.name):
            yield run
    finally:
        try:
            if _state.log is not None:
                facts = _state.facts or {}
                line = _safely(lambda: _data_line(facts, started, run.exit_code))
                if line is not None:
                    info_log(line)
            log_line(msg.LOG_FOOTER(code=run.exit_code))
            log_line("")
        finally:
            _state.log, _state.facts = None, None
            with contextlib.suppress(OSError):  # If it failed, it was reported.
                handle.close()
