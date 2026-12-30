"""Collect the problems that a command's checks find, and show them together.

A command checks all of its inputs before it writes anything, so that one run
names every problem.
"""

from typing import TYPE_CHECKING, Self

from . import _messages as msg
from . import _wording
from ._io import FileProblemsError
from ._log import is_silenced
from ._ui import error_user, stop_bar, tagged

if TYPE_CHECKING:
    from types import TracebackType


class ValidationContext:
    """The problems that a command's checks find, each as a row (label, detail).

    A function that takes a context as ``ctx`` records its problems there. If
    a problem leaves it with no result, or an input is None because an earlier
    check failed, it returns None, unless its docstring says otherwise.
    """

    _reported: int

    def __init__(self) -> None:
        self.rows: list[tuple[str, str]] = []
        self._reported = 0

    def fail(self, label: str, detail: str) -> None:
        self.rows.append((label, detail))

    def attempt(
        self,
        label: str,
        problems: type[BaseException] | tuple[type[BaseException], ...],
    ) -> _Attempt:
        """Run a block, and record its problem under ``label``.

        If the block raises one of ``problems``, record the error's message, and
        continue after the block. ``failed`` then says that the block failed. A
        FileProblemsError gives a row for each of its problems. Any other error
        propagates.

        >>> ctx = ValidationContext()
        >>> with ctx.attempt("Site", ValueError) as attempt:
        ...     raise ValueError("No site.")
        >>> attempt.failed, ctx.rows
        (True, [('Site', 'No site.')])
        """
        return _Attempt(self, label, problems)

    def fail_once(self, label: str, detail: str) -> int:
        """Record a problem that stops the command before its other checks.

        Show it, and return the exit code.
        """
        self.fail(label, detail)
        self.conclude()
        return 1

    @property
    def has_failures(self) -> bool:
        return bool(self.rows)

    def report(self) -> list[str]:
        """Show the rows that have not been shown yet, without their fixes.

        Return the fixes, for ``conclude`` to show after the summary. Return a fix that
        several rows share once, after all of their labels.
        """
        rows = self.rows[self._reported :]
        self._reported = len(self.rows)
        if is_silenced() or not rows:
            return []
        stop_bar()
        fixes: dict[str, list[str]] = {}
        for label, detail in rows:
            lines, fix = [], None
            for line in detail.split("\n"):
                if fix is None and line.startswith(_wording.FIX_PREFIX):
                    fix = line.removeprefix(_wording.FIX_PREFIX)
                else:
                    lines.append(line)
            tagged("FAIL", f"{label}: " + "\n".join(lines), error=True)
            if fix is not None:
                labels = fixes.setdefault(fix, [])
                if label not in labels:
                    labels.append(label)
        return [
            f"{_wording.listed_and(labels)}: {fix}" for fix, labels in fixes.items()
        ]

    def conclude(self) -> bool:
        """Show the problems, the summary and the fixes, if anything failed.

        Return whether anything failed. If it did, the command must stop before it
        writes anything.
        """
        fixes = self.report()
        if not self.has_failures:
            return False
        error_user(msg.NOTHING_WRITTEN())
        for fix in fixes:
            tagged("IDEA", fix, error=True)
        return True


class _Attempt:
    """A block of checks, run with ``with ctx.attempt(label, problems)``."""

    _ctx: ValidationContext
    _label: str
    _problems: type[BaseException] | tuple[type[BaseException], ...]
    failed: bool

    def __init__(
        self,
        ctx: ValidationContext,
        label: str,
        problems: type[BaseException] | tuple[type[BaseException], ...],
    ) -> None:
        self._ctx, self._label, self._problems = ctx, label, problems
        self.failed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if not isinstance(error, self._problems):
            return False
        several = isinstance(error, FileProblemsError)
        for problem in error.problems if several else [str(error)]:
            self._ctx.fail(self._label, problem)
        self.failed = True
        return True
