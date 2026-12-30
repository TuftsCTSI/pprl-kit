"""Show output in the terminal: tagged messages, and lines of text.

Every line that pprl shows goes through ``emit``, which logs it first. The terminal and
the log get the same string, so they always agree. Only the progress bar draws itself.

These are the tags:

    [ OK ] Everything is fine: a success summary       dark green
    [DONE] A command's bar, finished (terminal only)   bright green
    [NOTE] Something to know, shown to the user        bright blue
    [INFO] Technical details, written to the log only  dark blue
    [Y/N?] The user is asked to confirm                bright magenta
    [WARN] A possible issue; the command carries on    bright yellow
    [FAIL] One failed check, in a table                bright red
    [STOP] Fatal problem: the run stopped              bright red
    [IDEA] What may fix the problem above it           bright cyan

A problem that stops a command always has a fix. Another message can have one, such as a
result that needs a next step.

If checks find problems, they are shown in a table. Each fix has the label of its
problem. A fix that several problems share is shown once. Checks that pass show nothing:

    [FAIL] output file: site_a.tables.pprl already exists, and pprl never replaces a
           file or folder.
    [FAIL] prepared file: Cannot find the prepared file site_a.prepared.pprl in
           this workspace.
    [STOP] Nothing was written.
    [IDEA] output file: To write it again, first delete the earlier
           site_a.tables.pprl.
    [IDEA] prepared file: Put it in this workspace, with exactly that name.

All text starts at the text column, and only tags are to its left. A terminal wraps long
lines to line up with the text above. The log, and output that is not a terminal, do not
wrap.
"""

import contextlib
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TextIO

from colorama import Fore, Style

from . import _messages as msg
from . import _wording
from ._log import ANSI, is_silenced, log_line
from ._shared import paired

if TYPE_CHECKING:
    import threading
    from collections.abc import Generator, Iterable

_TAG_WIDTH = 6
TEXT_COLUMN = _TAG_WIDTH + 1  # Where the text of every line starts
WRAP_AT_MOST = 100  # The widest line, even in a wider terminal
_TAGS = {
    "OK": (Fore.GREEN, ""),
    "NOTE": (Fore.BLUE, Style.BRIGHT),
    "INFO": (Fore.BLUE, ""),
    "Y/N?": (Fore.MAGENTA, Style.BRIGHT),
    "WARN": (Fore.YELLOW, Style.BRIGHT),
    "FAIL": (Fore.RED, Style.BRIGHT),
    "STOP": (Fore.RED, Style.BRIGHT),
    "IDEA": (Fore.CYAN, Style.BRIGHT),
}


class Bar(Protocol):
    """The parts of a progress bar that are needed to show a line above it."""

    lock: threading.Lock  # Held while the bar is drawn or cleared

    def draw(self) -> None: ...
    def clear(self) -> None: ...
    def erase(self) -> None: ...


@dataclass
class _Screen:
    """What is on screen, and how lines are shown. This changes as a run goes on."""

    log_only: bool = False  # Whether to log lines without showing them
    bar: Bar | None = None  # The bar on screen, if any
    problems: int = 0  # How many times a problem has stopped the bars


screen = _Screen()


@contextlib.contextmanager
def logged_only() -> Generator[None]:
    """Log every line shown in the block, but show none of them."""
    before, screen.log_only = screen.log_only, True
    try:
        yield
    finally:
        screen.log_only = before


def colored(text: str, *, error: bool = False) -> str:
    """Return ``text``, without its color codes if the stream cannot show them.

    The stream is stderr if ``error``. The colors are also left out if NO_COLOR is set.
    """
    stream = sys.stderr if error else sys.stdout
    if is_terminal(stream) and not os.environ.get("NO_COLOR"):
        return text
    return ANSI.sub("", text)


def emit(text: str, *, error: bool = False, hang: int = 0) -> None:
    """Log ``text``, then show it, on stderr if ``error``.

    A terminal wraps a long line, and indents each wrapped line by ``hang``.
    """
    log_line(text)
    if screen.log_only:
        return
    stream = sys.stderr if error else sys.stdout
    shown = colored(
        _fitted(_wording.shown_text(text), hang, _wrap_width(stream)), error=error
    )
    bar = screen.bar
    if bar is None:
        print(shown, file=stream)
        return
    with bar.lock:  # Show the line on its own, above the bar.
        bar.clear()
        print(shown, file=stream)
        stream.flush()
        bar.draw()


def stop_bar() -> None:
    """Erase the bar for good, because a problem is about to be shown.

    Every open bar stops, on screen or not, because it checks ``screen.problems``.
    """
    screen.problems += 1
    if screen.bar is not None:
        screen.bar.erase()


def is_terminal(stream: object) -> bool:
    """Tell whether ``stream`` is a terminal, and not a file or a pipe."""
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


def _wrap_width(stream: object) -> int | None:
    """Return the width at which to wrap lines, or None to not wrap them."""
    if not is_terminal(stream):
        return None
    return min(shutil.get_terminal_size().columns, WRAP_AT_MOST)


def cut(line: str, column: int) -> tuple[str, str]:
    """Split ``line`` after the first ``column`` visible characters.

    Color codes are not visible. Return the two parts.
    """
    shown = i = 0
    while i < len(line) and shown < column:
        code = ANSI.match(line, i)
        if code:
            i = code.end()
        else:
            i, shown = i + 1, shown + 1
    while code := ANSI.match(line, i):  # Such as a color reset after a tag
        i = code.end()
    return line[:i], line[i:]


def _wrapped(text: str, width: int) -> list:
    """Wrap ``text`` at spaces into lines of at most ``width`` visible characters.

    Color codes are not visible. A longer word is not broken.

    >>> _wrapped("one two three four", 9)
    ['one two', 'three', 'four']
    """
    lines, line, used = [], "", 0
    for chunk in re.findall(r"\s+|\S+", text):
        size = len(ANSI.sub("", chunk))
        if line.strip() and used + size > width:
            lines.append(line.rstrip())
            line, used = "", 0
        if lines and not line and chunk.isspace():
            continue
        line, used = line + chunk, used + size
    return [*lines, line.rstrip()]


def _fitted(text: str, hang: int, width: int | None) -> str:
    """Wrap each line of ``text`` that is longer than ``width``.

    Each wrapped line is indented by ``hang``.

    >>> print(_fitted("[WARN] one two three four five six", 7, 30))
    [WARN] one two three four five
           six
    """
    if width is None:
        return text
    lines = []
    for line in text.split("\n"):
        if len(ANSI.sub("", line)) <= width:
            lines.append(line)
            continue
        head, body = cut(line, hang)
        wrapped = _wrapped(body, max(width - hang, 20))
        lines.append(head + wrapped[0])
        lines += [" " * hang + part for part in wrapped[1:]]
    return "\n".join(lines)


def ask(prompt: str, *, answers: Iterable[str] = ()) -> str | None:
    """Show ``prompt`` after the [Y/N?] tag, and return the answer that the user types.

    Return None if there is no more input.

    The prompt and the answer are logged as one line. An answer that is not one of
    ``answers``, in any case, is text that the user supplied, so the log withholds it.
    If the answer is not typed into a terminal, which would show it, show it here.
    """
    prompt = _tag("Y/N?") + prompt
    sys.stdout.write(colored(_wording.shown_text(prompt)))
    sys.stdout.flush()
    line = sys.stdin.readline()
    answer = line.rstrip("\r\n")
    if not is_terminal(sys.stdin):
        sys.stdout.write(answer + "\n")
        sys.stdout.flush()
    known = answer.strip().lower() in {a.lower() for a in answers}
    log_line(prompt + (answer if known else _wording.supplied(answer)))
    return answer.strip() if line else None


def show_warning(  # noqa: PLR0917 (warnings.showwarning's signature)
    message: Warning | str,  # noqa: ARG001 (warnings.showwarning's signature)
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,  # noqa: ARG001 (as above)
    line: str | None = None,  # noqa: ARG001 (as above)
) -> None:
    """Show a Python warning as a [WARN] line. This replaces warnings.showwarning.

    Show the warning's kind and place, and never its text, which can quote data.
    """
    warn_user(
        msg.LIBRARY_WARNING(
            kind=category.__name__, place=f"{Path(filename).name}, line {lineno}"
        )
    )


def show(text: str = "", *, indent: int = TEXT_COLUMN, hang: int = 0) -> None:
    """Show untagged text, with every line starting at ``indent``.

    A wrapped line is indented ``hang`` more, as under the text of a numbered question.
    """
    if not is_silenced():
        lines = text.split("\n") if text else []
        emit(
            "\n".join((" " * indent + line).rstrip() for line in lines),
            hang=indent + hang,
        )


def _tag(word: str) -> str:
    """Color a tag such as ``[WARN]``, and add the space after it."""
    color, style = _TAGS[word]
    return f"{style}{color}[{word:^4}]{Style.RESET_ALL} "


def _indented(text: str, indent: int) -> str:
    """Start every line of ``text`` after the first at ``indent``.

    A line that holds a fix gets the [IDEA] tag.
    """
    first, *rest = text.split("\n")
    lines = [first]
    for line in rest:
        if line.startswith(_wording.FIX_PREFIX):
            tag = _tag("IDEA") + " " * (indent - TEXT_COLUMN)
            lines.append(tag + line.removeprefix(_wording.FIX_PREFIX))
        else:
            lines.append(" " * indent + line)
    return "\n".join(lines)


def tagged(word: str, message: str, *, error: bool = False) -> None:
    """Show ``message`` after its tag, with its fix after [IDEA]."""
    if not is_silenced():
        emit(
            _tag(word) + _indented(message, TEXT_COLUMN),
            error=error,
            hang=TEXT_COLUMN,
        )


def ok_user(message: str) -> None:
    """Show what a command did with [ OK ], with its counts in bold."""
    tagged("OK", getattr(message, "bold", message))


def note_user(message: str) -> None:
    """Show information that is neither a result nor a problem, with [NOTE]."""
    tagged("NOTE", message)


def warn_user(message: str) -> None:
    """Show a caveat with [WARN]. The command carries on."""
    tagged("WARN", message)


def error_user(message: str) -> None:
    """Show why the command stopped, with [STOP], on stderr."""
    if not is_silenced():
        stop_bar()
    tagged("STOP", message, error=True)


def fail(message: str) -> int:
    """Show an error message, and return a failure code for the command to return."""
    error_user(message)
    return 1


def info_block(pairs: list[tuple[str, str]]) -> None:
    """Show (label, value) pairs at the text column, with the values lined up.

    A label that repeats the one above it is left out.
    """
    if is_silenced() or not pairs:
        return
    label_width = max(len(label) for label, _ in pairs)
    hang = TEXT_COLUMN + label_width + 2
    labels = without_repeats([label for label, _ in pairs])
    for shown, (_, value) in paired(labels, pairs):
        emit(f"{' ' * TEXT_COLUMN}{shown:<{label_width}}  {value}".rstrip(), hang=hang)


def without_repeats(labels: list) -> list:
    """Return ``labels`` with "" in place of each label that repeats the one above.

    >>> without_repeats(["Member", "Member", "Site"])
    ['Member', '', 'Site']
    """
    return [
        "" if i and label == labels[i - 1] else label for i, label in enumerate(labels)
    ]
