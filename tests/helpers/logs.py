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
    """What one run logged, which is equal to the output that it showed.

    Each <withheld> in the log can stand for any text on that line of the output.
    """

    def _pattern(self) -> re.Pattern[str]:
        escaped = re.escape(str(self)).replace(re.escape(_wording.WITHHELD), "[^\\n]*?")
        return re.compile(escaped)

    def __eq__(self, other: object) -> bool:
        """Tell whether ``other`` is the output that was logged."""
        if not isinstance(other, str):
            return NotImplemented
        return self._pattern().fullmatch(other) is not None

    def __ne__(self, other: object) -> bool:
        """Tell whether ``other`` is not the output that was logged."""
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = str.__hash__


def log_of(folder: Path) -> Path:
    """Return the path of the log of the workspace ``folder``."""
    return Path(folder) / _read_marker(Path(folder)).log_name


def has_log(folder: Path) -> bool:
    """Tell whether ``folder`` has any log."""
    return any(Path(folder).glob("*.log"))


def _sections(folder: Path) -> list[list]:
    """Read the runs in a workspace's log.

    Each is [header, system line, body lines, footer, [INFO] lines].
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
    """Read the runs in a workspace's log, oldest first.

    Each is (header, system line, body, footer). The body has no [INFO] lines. The
    footer of a run that was killed is None.
    """
    return [
        (header, system, Logged("".join(f"{line}\n" for line in body)), footer)
        for header, system, body, footer, _ in _sections(folder)
    ]


def log_info_lines(folder: Path) -> list[list[str]]:
    """Return each run's [INFO] lines, without their tag, oldest first."""
    return [info_lines for *_, info_lines in _sections(folder)]


def log_facts(folder: Path) -> list[dict | None]:
    """Read each run's data line, oldest first."""
    return [_facts.read(run.lines) for run in logged_runs(read_text(log_of(folder)))]
