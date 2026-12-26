"""Show a command's progress bar, and say when a step may take a while.

Each command has one bar, from its start to its end (see ``progress``). The
line never changes width, whatever the words and times:

    [ 42%] ██████████░░░░░░░░░░░░░░  Hashing records           00:00:36 / 00:01:30

The times are the time spent so far and the total time expected. The total
is kept steady (see ``_steadied``).

A finished bar's [DONE] line is logged as it appears, but the frames drawn before
it are not. Output that is not a terminal shows no bar and no [DONE] line. The
run's data line has each step's time either way.
"""

import contextlib
import math
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TextIO

from colorama import Fore, Style

from . import _messages as msg
from . import _ui
from ._log import add_to_fact, is_silenced

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

_DONE = "[DONE]"
_BRIGHT_GREEN = Style.BRIGHT + Fore.GREEN
_BAR_WIDEST, _BAR_NARROWEST = 24, 4
_WORDS_WIDTH = 24  # Width of the step-words column; each step's words are padded
_TIMES_WIDTH = 19  # 00:00:36 / 00:01:30
# The width of everything on the line except the bar, including the gaps.
_AROUND_BAR = _ui.TEXT_COLUMN + 2 + _WORDS_WIDTH + 2 + _TIMES_WIDTH
_LONGEST_TIME = 100 * 3600 - 1
_FRAME_SECONDS = 0.2
_FIRST_ESTIMATE = 0.01  # The share done before the total time is shown
_CLEAR_LINE = "\r\x1b[K"


@dataclass
class _State:
    """The bars of the run. This changes as a run goes on."""

    bar: _Bar | None = None  # The innermost open bar, if any (see progress)
    # The steps of finished bars that counted other than their totals (see
    # _Bar.finish), for the tests to check
    miscounted: list[str] = field(default_factory=list)


_state = _State()


def _clock(seconds: float) -> str:
    """Write a time, rounded up to the second, in eight columns.

    Times are capped at 99 hours.

    >>> _clock(86), _clock(360000)
    ('00:01:26', '99:59:59')
    >>> _clock(0.003), _clock(1.2), _clock(3599.5)
    ('00:00:01', '00:00:02', '01:00:00')
    """
    hours, rest = divmod(min(math.ceil(seconds), _LONGEST_TIME), 3600)
    return f"{hours:02}:{rest // 60:02}:{rest % 60:02}"


# (limit, rounding): a time under the limit, in seconds, is rounded to a
# multiple of this many seconds.
_ROUNDING = ((60, 5), (10 * 60, 10), (60 * 60, 60))


def _rounded_to(seconds: float) -> int:
    """Choose the rounding for a total time of about ``seconds``.

    The longer the run, the less its estimate means to the second.
    """
    for under, rounded in _ROUNDING:
        if seconds < under:
            return rounded
    return 300


def _steadied(shown: int | None, estimate: float, spent: float) -> int:
    """Choose the total time to show, from the time already shown and a new estimate.

    ``shown`` is the total shown so far, ``estimate`` is the new estimate,
    and ``spent`` is the seconds spent. The result is rounded up. It stays
    unchanged until the estimate moves well past the rounding, so an
    estimate that wavers around a rounded value doesn't make the line
    flicker. It is never less than the time spent.

    >>> _steadied(None, 84, 30), _steadied(90, 81, 31), _steadied(90, 94, 32)
    (90, 90, 90)
    >>> _steadied(90, 96, 33), _steadied(90, 74, 34), _steadied(90, 91, 91)
    (100, 80, 100)
    >>> _steadied(None, 1234, 30), _steadied(None, 5000, 30)
    (1260, 5100)
    >>> _steadied(None, 2, 0.5), _steadied(5, 6, 1), _steadied(5, 8, 2)
    (5, 5, 10)
    """
    if shown is not None and spent <= shown:
        grain = _rounded_to(shown)
        if shown - 1.5 * grain < estimate <= shown + 0.5 * grain:
            return shown
    grain = _rounded_to(estimate)
    return math.ceil(estimate / grain) * grain


def _frame(
    share: float, words: str, spent: float, whole: int | None, columns: int
) -> str:
    """Draw the bar's line for a terminal ``columns`` wide.

    ``share`` of the command is done, after ``spent`` seconds of the
    ``whole`` time expected (if that is known yet). Filled cells are rounded
    down, so the bar is full only when the command is done. In a narrow
    terminal, only the bar shrinks. The last column stays free so that the
    line never wraps. If the terminal is narrower than the bar's minimum,
    the line is cut off.

    >>> from ._log import ANSI
    >>> ANSI.sub("", _frame(0.5, "Hashing records", 30, 60, 80))[:33]
    '[ 50%] ████████████░░░░░░░░░░░░  '
    >>> ANSI.sub("", _frame(0.99, "Hashing records", 30, 60, 80))[:33]
    '[ 99%] ███████████████████████░  '
    >>> ANSI.sub("", _frame(0.5, "Hashing records", 30, 60, 80))[-19:]
    '00:00:30 / 00:01:00'
    >>> ANSI.sub("", _frame(0.001, "Hashing records", 30, None, 80))[-8:]
    '--:--:--'
    """
    cells = min(_BAR_WIDEST, max(_BAR_NARROWEST, columns - 1 - _AROUND_BAR))
    filled = int(share * cells)
    expected = "--:--:--" if whole is None else _clock(whole)
    line = (
        f"{_BRIGHT_GREEN}[{int(share * 100):3}%] {'█' * filled}{Style.RESET_ALL}"
        f"{Style.DIM}{'░' * (cells - filled)}{Style.RESET_ALL}  "
        f"{words:<{_WORDS_WIDTH}}  "
        f"{Style.DIM}{_clock(spent)} / {expected}{Style.RESET_ALL}"
    )
    if columns - 1 < _AROUND_BAR + cells:
        line = f"{_ui.cut(line, columns - 1)[0]}{Style.RESET_ALL}"
    return line


class _Bar:
    """A command's progress through its steps (word, share), and its drawing.

    The steps run in order. A bar opened inside another bar advances a step
    of the outer one (see ``progress``), and only the outermost bar is drawn.

    The main thread of the main process advances the bar, and a background
    thread draws it. This keeps the timer moving while the bar does not.
    It also means that anything that freezes writes to the console (such as
    Windows' QuickEdit) stops only the drawing. Each frame reaches the
    terminal in a single write, together with clearing the line. If the two
    were separate writes, the line would be blank between them whenever the
    main thread kept Python busy, and the timer would flash.
    """

    command: str
    parent: _Bar | None
    started: float
    step_started: float
    steps: list[tuple[str, float]]
    place: int
    before: float
    done: float
    total: float | None
    spent: dict[str, float]
    farthest: float
    whole: int | None
    problems: int
    finished: bool
    miscounts: list[str]
    lock: threading.Lock
    stop_drawing: threading.Event

    def __init__(
        self,
        command: str,
        steps: Sequence[tuple[str, float]],
        parent: _Bar | None = None,
    ) -> None:
        self.command, self.parent = command, parent
        self.started = self.step_started = time.perf_counter()
        whole = sum(share for _, share in steps)
        self.steps = [(word, share / whole) for word, share in steps]
        self.place, self.before, self.done, self.total = 0, 0.0, 0, 0
        self.spent = {}  # Seconds per step's words, which may repeat
        self.farthest = 0.0
        self.whole = None  # The total time shown (see _steadied)
        self.problems = _ui.screen.problems  # Those shown before this bar
        self.finished = False
        self.miscounts = []  # Each step that counted other than its total
        self.lock = threading.Lock()
        self.stream: TextIO = sys.stdout  # Where the bar is drawn (see show)
        self.thread: threading.Thread | None = None
        self.stop_drawing = threading.Event()

    @property
    def stopped(self) -> bool:
        """Whether a problem was shown since the bar opened, which ends it."""
        return _ui.screen.problems > self.problems

    def plan(self, steps: Sequence[tuple[str, float]]) -> None:
        """Replace the steps after this one, sharing out the rest of the bar.

        Use this for steps whose sizes depend on what the first step read.
        The lock keeps a frame from being drawn halfway through the change.
        """
        with self.lock:
            share = self.steps[self.place][1]
            left = 1 - self.before - share
            whole = sum(s for _, s in steps) or 1
            self.steps[self.place + 1 :] = [(w, s / whole * left) for w, s in steps]

    def share(self) -> float:
        """Return how much of the command is done, never less than before.

        A total that turns out larger must not move the bar backward.
        """
        step = self.steps[self.place][1]
        part = min(self.done / self.total, 1.0) if self.total else 0.0
        reached = self.before + step * part
        if part == 1.0 and self.place == len(self.steps) - 1:
            reached = 1.0  # The shares can add up to a little less, when rounded.
        self.farthest = max(self.farthest, min(reached, 1.0))
        return self.farthest

    def _end_step(self, later: Sequence[tuple[str, float]]) -> None:
        """Record the time spent on this step.

        Record it in the data line too, unless the step's words come up
        again in ``later``.
        """
        word = self.steps[self.place][0]
        if not _counted(self.done, self.total):
            self.miscounts.append(f"{word}: {self.done:g} of {self.total or 0:g}")
        moment = time.perf_counter()
        self.spent[word] = self.spent.get(word, 0.0) + moment - self.step_started
        self.step_started = moment
        if all(w != word for w, _ in later):
            add_to_fact("steps", word, round(self.spent[word], 2))

    def step(self, word: str, total: float | None) -> None:
        """Move on to the next step named ``word``, which has ``total`` units.

        The lock keeps a frame from being drawn halfway through the move. Such
        a frame could count a step twice, and the bar never moves back (see
        ``share``).
        """
        with self.lock:
            later = self.steps[self.place + 1 :]
            place = next((i for i, (w, _) in enumerate(later) if w == word), None)
            if place is None:  # A missing step must never stop a run.
                return
            self._end_step(later)
            self.before += sum(
                s for _, s in self.steps[self.place : self.place + 1 + place]
            )
            self.place += 1 + place
            self.done, self.total = 0, total
            self.spent.setdefault(word, 0.0)
            self._moved()

    def _moved(self) -> None:
        if self.parent is not None:
            self.parent.done, self.parent.total = self.share(), 1

    def advance(self, count: float) -> None:
        self.done += count
        self._moved()

    def add_work(self, count: float) -> None:
        self.total = (self.total or 0) + count

    def show(self) -> None:
        """Draw the bar, and keep redrawing it from a background thread."""
        self.stream = sys.stdout
        _ui.screen.bar = self
        with self.lock:
            self.draw()
        self.thread = threading.Thread(target=self._keep_drawing, daemon=True)
        self.thread.start()

    def _keep_drawing(self) -> None:
        while not self.stop_drawing.wait(_FRAME_SECONDS):
            with self.lock:
                self.draw()

    def draw(self) -> None:
        """Write one frame. Skip it if the output can't take it."""
        words = self.steps[self.place][0]
        spent = time.perf_counter() - self.started
        share = self.share()
        if share >= _FIRST_ESTIMATE:
            self.whole = _steadied(self.whole, spent / share, spent)
        columns = shutil.get_terminal_size().columns
        frame = _CLEAR_LINE + _ui.colored(
            _frame(share, words, spent, self.whole, columns)
        )
        with contextlib.suppress(OSError, ValueError):
            self.stream.write(frame)
            self.stream.flush()

    def clear(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self.stream.write(_CLEAR_LINE)
            self.stream.flush()

    def erase(self) -> None:
        """Stop drawing, and leave no trace of the bar on screen."""
        if _ui.screen.bar is not self:
            return
        self.stop_drawing.set()
        if self.thread is not None:
            self.thread.join()
        _ui.screen.bar = None
        self.clear()

    def finish(self) -> None:
        """Log the last step, then show [DONE] (in a terminal only).

        Call this when the command's work is done.
        """
        if self.finished or self.stopped:
            return
        self.finished = True
        self._end_step(())
        _state.miscounted += [f"{self.command}, {each}" for each in self.miscounts]
        if self.parent is not None:
            self.parent.done, self.parent.total = 1, 1
            return
        was_shown = _ui.screen.bar is self
        self.erase()
        if was_shown:
            spent = _clock(time.perf_counter() - self.started)
            line = msg.PROGRESS_DONE(
                command=self.command, time=f"{Style.DIM}{spent}{Style.RESET_ALL}"
            )
            _ui.emit(f"{_BRIGHT_GREEN}{_DONE}{Style.RESET_ALL} {line}")


def _counted(done: float, total: float | None) -> bool:
    """Tell whether a step that ends with ``done`` units counted exactly ``total``.

    A step with no total counts nothing. A sum of fractions of units may be
    off by a rounding error.

    >>> _counted(3, 3), _counted(0.1 + 0.2, 0.3), _counted(0, None)
    (True, True, True)
    >>> _counted(2, 3), _counted(4, 3), _counted(1, None)
    (False, False, False)
    """
    return math.isclose(done, total or 0, rel_tol=1e-9, abs_tol=1e-9)


def _draws(stream: object) -> bool:
    """Tell whether a bar can be drawn on ``stream``, a terminal that can redraw."""
    return _ui.is_terminal(stream) and os.environ.get("TERM") != "dumb"


@contextlib.contextmanager
def progress(
    command: str, steps: Sequence[tuple[str, float]], *, name: str | None = None
) -> Generator[None]:
    """Show the command's bar while the block runs.

    ``name`` is what the finished bar shows, if not "pprl" and the command.
    The bar starts at the first of ``steps``, each given as (words, share of
    the bar). It ends with [DONE] when the block ends or when
    ``finish_progress`` is called, whichever comes first.

    Showing a problem (a [STOP] line, or a table of problems) erases the bar
    for good, and so does any exception. A line shown while the bar is up
    appears above it. When output is silenced or not a terminal, nothing is
    drawn, but each step's time is still logged.

    A bar opened inside another (as when one command runs another) advances
    the outer bar's current step, which should be started for it.
    """
    parent = _state.bar
    if parent is None and is_silenced():
        yield
        return
    bar = _Bar(name or f"pprl {command}", steps, parent)
    _state.bar = bar
    try:
        if parent is None and _draws(sys.stdout):
            bar.show()
        yield
        bar.finish()
    finally:
        _state.bar = parent
        if parent is None:
            bar.erase()


def step(words: str, total: int = 0) -> None:
    """Move on to the next step of the bar, the one named ``words``.

    ``total`` is how many units ``advance`` will count, in whatever unit fits.
    """
    if _state.bar is not None:
        _state.bar.step(words, total)


def advance(count: float = 1) -> None:
    """Mark ``count`` units of the current step as done."""
    if _state.bar is not None:
        _state.bar.advance(count)


def add_work(count: float) -> None:
    """Add ``count`` units to the current step's total."""
    if _state.bar is not None:
        _state.bar.add_work(count)


def plan_steps(steps: Sequence[tuple[str, float]]) -> None:
    """Replace the steps after the current one (see _Bar.plan)."""
    if _state.bar is not None:
        _state.bar.plan(steps)


def finish_progress() -> None:
    """End the command's bar with [DONE].

    Call this before the lines that report what the command did. A bar
    inside another bar simply ends.
    """
    if _state.bar is not None:
        _state.bar.finish()


# For each step, the amount of work (in the unit given in the comment) at
# which the step takes about half a minute or more on a laptop with 4 cores
# (measured with the benchmarks). At this size, the user is told how to cancel it
# (see stoppable).
STOPPABLE_FROM = {
    "tables": 80 * 1024**2,  # Bytes of the site's tables, which pprl hash reads
    "patients": 200_000,  # Patients that pprl hash hashes
    "pack": 4_000_000,  # Rows kept from the site's tables
    "link": 10_000_000_000,  # Pairs of records compared
    "merge": 2_500_000,  # Rows of every site's tables
}


def stoppable(step: str, size: int) -> bool:
    """Tell the user how to cancel ``step`` if it may take a while.

    The step may take a while if its ``size`` reaches STOPPABLE_FROM. Return
    whether the user was told.
    """
    if size < STOPPABLE_FROM[step]:
        return False
    _ui.note_user(msg.STOPPABLE())
    return True
