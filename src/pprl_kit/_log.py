"""Keep the run log: every line that a run shows, and what it found, as data.

The log is sent to others, so it withholds any text that the user supplied. Each line
goes into the log before it is shown. If a line cannot be logged, it is not shown, and
the run stops with LogFailedError.

Each run's record is a header, its lines, a data line, and a footer with the exit code.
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

# Matches a terminal color code.
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class _State:
    """What is logged, and where. This changes as a run goes on."""

    silent: bool = False  # Whether to show and log nothing
    log: TextIO | None = None  # The open log
    log_name: str = ""
    held: list | None = None  # Lines shown before a log is open
    facts: dict | None = None  # What the data line holds so far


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
    """Raised if the log could not be opened or written. It is shown, but not logged."""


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
    """Return ``text`` without color codes, and with user-supplied text withheld."""
    return _wording.logged(ANSI.sub("", text))


def log_line(line: str) -> str:
    """Append a line to the open log, and return it as logged.

    If no log is open, hold the line instead, if ``held`` is in use. Each line is
    flushed, so that a run that is killed still leaves everything it showed.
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
        _state.log = None
        raise LogFailedError(
            msg.LOG_WRITE_FAILED(log=_state.log_name, reason=_reason(error))
        ) from None
    return line


@contextlib.contextmanager
def held() -> Generator[list[str]]:
    """Yield a list that gets each line shown, as logged, while no log is open."""
    before, _state.held = _state.held, []
    try:
        yield _state.held
    finally:
        _state.held = before


def log_held(lines: Iterable[str]) -> None:
    """Append to the open log the ``lines`` that ``held`` held."""
    for line in lines:
        log_line(line)


def is_silenced() -> bool:
    """Tell whether output is silenced."""
    return _state.silent


@dataclass
class Run:
    """A logged run, whose exit code goes in the log's footer."""

    exit_code: int = 1


_RUN_START = msg.LOG_HEADER.text[: msg.LOG_HEADER.text.index("{")]
_RUN_END = msg.LOG_FOOTER.text[: msg.LOG_FOOTER.text.index("{")]


@dataclass
class LoggedRun:
    """A run as the log records it.

    ``footer`` is None if the run was killed. ``after`` holds the lines between the
    footer and the next run's header.
    """

    header: str
    system: str | None = None
    lines: list = field(default_factory=list)
    footer: str | None = None
    after: list = field(default_factory=list)


def logged_runs(text: str) -> list[LoggedRun]:
    """List the runs recorded in ``text``, a log or a receipt, oldest first.

    Leave out the lines before the first header, which are the receipt's own.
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
    """Name the operating system, such as "Windows 11 (10.0.26100)"."""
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
    """Record ``value`` under ``key`` in the run's data line.

    Record nothing if no run is logged, or if output is silenced.
    """
    _facts.check(key)
    if _state.facts is not None and not _state.silent:
        _state.facts[key] = value


def add_to_fact(key: str, name: str, value: object) -> None:
    """Record ``value`` under ``name``, in the dict that ``key`` holds."""
    known = (_state.facts or {}).get(key, {})
    fact(key, known | {name: value})


def is_logged() -> bool:
    """Tell whether a log is open."""
    return _state.log is not None


def info_log(text: str) -> None:
    """Log an [INFO] line for the coordinator, and never show it.

    Log nothing if output is silenced.
    """
    if not _state.silent:
        log_line(f"{msg.INFO_TAG} {text}")


def _safely[T](find: Callable[[], T]) -> T | None:
    """Return what ``find()`` finds about the computer, or None if it fails.

    An [INFO] line must never stop a run.
    """
    try:
        return find()
    except Exception:  # noqa: BLE001 (any failure at all)
        return None


def _safely_dict(find: Callable[[], object]) -> dict:
    """Return the dict that ``find()`` finds, or {} if it fails."""
    found = _safely(find)
    return found if isinstance(found, dict) else {}


def _run_info() -> tuple[str, ...]:
    """Write the [INFO] lines that start every run, about pprl and the computer."""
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
    """Write the data line that ends every run, from ``facts`` and how the run went."""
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
    """A run that is recorded without a log. ``facts`` start its data line."""

    facts: dict
    moment: datetime = field(default_factory=now)
    began: float = field(default_factory=time.perf_counter)


def record(
    role: str, command: str, run: Recorded, lines: Iterable[str], exit_code: int
) -> str:
    """Lay out a run's whole record as a log section, as text.

    pprl destroy uses this for its receipt, because it deletes the log.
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
    """Write when a run started, for its data line."""
    return moment.isoformat(timespec="seconds")


@contextlib.contextmanager
def run_log(
    path: Path, role: str, command: str, about: dict | None = None
) -> Generator[Run]:
    """Log the block's run in the log file ``path``.

    Log everything that the block shows. Write the data line and the footer even if the
    block raises an exception. Raise LogFailedError if the log cannot be opened or
    written.

    ``role`` says whose workspace it is, and ``command`` is the command as typed.
    ``about`` starts the data line.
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
