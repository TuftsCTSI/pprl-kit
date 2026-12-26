"""Read what a workspace's log holds."""

import re
from pathlib import Path

from pprl_kit import _facts, _wording
from pprl_kit import _messages as msg
from pprl_kit._io import read_text
from pprl_kit._log import logged_runs
from pprl_kit._workspace import WorkspaceError
from pprl_kit._workspace import read as _read_marker


class Logged(str):  # noqa: SLOT000 (it has attributes)
    """A log section's body, which compares equal to the output it logged.

    The text is the same, except that each <withheld> in the log stands for
    whatever the user supplied on that line of the output.
    """

    def _pattern(self) -> re.Pattern[str]:
        escaped = re.escape(str(self)).replace(re.escape(_wording.WITHHELD), "[^\\n]*?")
        return re.compile(escaped)

    def __eq__(self, other: object) -> bool:
        """Tell whether the output ``other`` is what this log section logged."""
        if not isinstance(other, str):
            return NotImplemented
        return self._pattern().fullmatch(other) is not None

    def __ne__(self, other: object) -> bool:
        """Tell whether the output ``other`` is not what this section logged."""
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = str.__hash__


def log_of(folder: Path) -> Path:
    """Return the path of the log of the workspace ``folder``, such as site_a.log."""
    return Path(folder) / _read_marker(Path(folder)).log_name


def has_log(folder: Path) -> bool:
    """Tell whether ``folder`` holds any log file."""
    return any(Path(folder).glob("*.log"))


def _sections(folder: Path) -> list[list]:
    """Read the runs logged in the log of the workspace ``folder``.

    Each run is [header, system line, body lines, footer, [INFO] lines].
    """
    try:
        path = log_of(folder)
    except WorkspaceError:
        return []
    if not path.exists():
        return []
    sections = []
    tag = msg.INFO_TAG + " "
    for run in logged_runs(read_text(path)):
        assert set(run.after) <= {""}, f"After a footer, a blank line: {run.after!r}"
        body = [line for line in run.lines if not line.startswith(tag)]
        info_lines = [line[len(tag) :] for line in run.lines if line.startswith(tag)]
        sections.append([run.header, run.system, body, run.footer, info_lines])
    return sections


def log_sections(folder: Path) -> list[tuple]:
    """Read the runs logged in the log of the workspace ``folder``, oldest first.

    Each run is (header, system line, body, footer). The body is the run's
    output as shown, one line after another, without the [INFO] lines
    (see ``log_info_lines``). It is a Logged string, in which <withheld>
    matches what the user supplied. A run that was killed has no footer
    (None).
    """
    return [
        (header, system, Logged("".join(f"{line}\n" for line in body)), footer)
        for header, system, body, footer, _ in _sections(folder)
    ]


def log_info_lines(folder: Path) -> list[list[str]]:
    """Return each logged run's [INFO] lines, oldest first, without their tag."""
    return [info_lines for *_, info_lines in _sections(folder)]


def log_facts(folder: Path) -> list[dict | None]:
    """Read each logged run's data line, oldest first (see _facts.read)."""
    return [_facts.read(run.lines) for run in logged_runs(read_text(log_of(folder)))]
