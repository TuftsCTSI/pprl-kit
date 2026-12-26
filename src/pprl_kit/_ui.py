"""Show output in the terminal: tagged messages, and lines of text.

The wording comes from the message catalog. This module only lays it out.

Output Design
-------------
Every line that pprl shows passes through this module. The progress bar draws
itself, but shares its colors and widths. Every tag is four characters in
brackets, so the message text always starts at the same column, called the
text column:

    [ OK ] Everything is fine: a success summary       dark green
    [DONE] A command's bar, finished (terminal only)   bright green
    [NOTE] Something to know, shown to the user        bright blue
    [INFO] Technical details, written to the log only  dark blue
    [Y/N?] The user is asked to confirm                bright magenta
    [WARN] A possible issue; the command carries on    bright yellow
    [FAIL] One failed check, in a table (see below)    bright red
    [STOP] Fatal problem: the run stopped              bright red
    [IDEA] What may fix the problem above it           bright cyan

[FAIL] and [STOP] are problems that halt a command, and each is followed by
an [IDEA] line, except the [STOP] that ends a table of problems, which is
followed by the fixes of the [FAIL] lines above it. A [WARN] may have an
[IDEA] line. [OK], [DONE], [NOTE] and [Y/N?] have none.

A message's fix is the line of its text that starts with the [IDEA] tag
(see _wording.FIX_PREFIX). It is shown with its tag at the tag column:

    [STOP] Cannot find the prepared file x.prepared.pprl in this workspace.
    [IDEA] Put it in this workspace, with exactly that name.

When a command's checks find problems, they are shown in a table. Each
[FAIL] line is a problem's label, a colon, and its detail. The table ends
with a [STOP] line saying that nothing was written, and then the fixes, in
the order of the [FAIL] lines, each after the label of its problem. A fix
that several problems share is shown once, after all of their labels.
Checks that pass show nothing. In a terminal 80 columns wide:

    [FAIL] output file: site_a.tables.pprl already exists, and pprl never replaces a
           file or folder.
    [FAIL] prepared file: Cannot find the prepared file site_a.prepared.pprl in
           this workspace.
    [STOP] Nothing was written.
    [IDEA] output file: To write it again, first delete the earlier
           site_a.tables.pprl.
    [IDEA] prepared file: Put it in this workspace, with exactly that name.

Every line's text starts at the text column, after its tag, and so does
every other line of a message, and every untagged line (such as inspect's
block). Only a tag ever appears left of the text column. In a terminal, a
line too long for the terminal is wrapped at its width (at most
WRAP_AT_MOST), and each wrapped line is indented to line up with the text
above it. The log, and output that is not a terminal, keep one line per
line of the message.

``with logged_only():`` logs the lines it would show, and shows none: pprl link
uses it for the linkage summary, which is for the coordinator, who reads it in
the receipt.

Every line goes through ``emit``, which logs it (see _log) and then shows it.
The terminal and the log are written from the same string, so they can't drift
apart. If a progress bar is on screen, the line is shown above it, and a
problem erases the bar for good (see ``stop_bar``).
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

_TAG_WIDTH = 6  # Every tag: [XXXX]
TEXT_COLUMN = _TAG_WIDTH + 1  # Where the text of every line starts
WRAP_AT_MOST = 100  # Wrap at the terminal's width, but never wider than this
# Each tag's (color, style).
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
    """A progress bar, as far as showing lines above it needs."""

    lock: threading.Lock  # Held while the bar is drawn or cleared

    def draw(self) -> None: ...
    def clear(self) -> None: ...
    def erase(self) -> None: ...


@dataclass
class _Screen:
    """What is on screen, and how lines are shown. This changes as a run goes on."""

    log_only: bool = False  # Whether to log lines without showing them
    bar: Bar | None = None  # The bar drawn on screen, if any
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
    """Return ``text`` as it is to be shown, on stderr if ``error`` is true.

    Colors are kept only when that stream is a terminal and NO_COLOR is not
    set, so output piped or redirected to a file holds no color codes.
    """
    stream = sys.stderr if error else sys.stdout
    if is_terminal(stream) and not os.environ.get("NO_COLOR"):
        return text
    return ANSI.sub("", text)


def emit(text: str, *, error: bool = False, hang: int = 0) -> None:
    """Log ``text``, then show it, on stderr if ``error`` is true.

    In a terminal, a line that is too long is wrapped, and each wrapped line
    is indented by ``hang``. Inside ``logged_only``, the line is logged only.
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

    Every bar that is open stops, on screen or not: each knows it from
    ``screen.problems``.
    """
    screen.problems += 1
    if screen.bar is not None:
        screen.bar.erase()


def is_terminal(stream: object) -> bool:
    """Tell whether ``stream`` is a terminal, not a file, a pipe, or a test stream."""
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


def _wrap_width(stream: object) -> int | None:
    """Find the width at which to wrap lines shown on ``stream``.

    Return None to leave lines unwrapped, when ``stream`` is not a terminal.
    """
    if not is_terminal(stream):
        return None
    return min(shutil.get_terminal_size().columns, WRAP_AT_MOST)


def cut(line: str, column: int) -> tuple[str, str]:
    """Split ``line`` after the first ``column`` visible characters.

    Color codes don't count. Return (the part before the split, the rest).
    """
    shown = i = 0
    while i < len(line) and shown < column:
        code = ANSI.match(line, i)
        if code:
            i = code.end()
        else:
            i, shown = i + 1, shown + 1
    while code := ANSI.match(line, i):  # such as a color reset after a tag
        i = code.end()
    return line[:i], line[i:]


def _wrapped(text: str, width: int) -> list:
    """Wrap ``text`` into lines of at most ``width`` visible characters.

    Color codes don't count, and lines break only at spaces. Spaces at the
    start of the text are kept. Spaces around a break are dropped.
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
    """Wrap each line of ``text`` that is longer than ``width``, for the terminal.

    The part of each line left of ``hang`` is kept as it is. Each wrapped
    line is indented by ``hang``.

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
    """Show ``prompt`` after the [Y/N?] tag and read the answer the user types.

    Return the answer, or None if there is no more input.

    The tag, prompt and answer are logged as one line, as the terminal shows
    them. But an answer that is not one of ``answers`` (ignoring case) is
    withheld from the log, because it is text the user supplied. If the
    answer is typed into a terminal, the terminal itself shows it. If it
    arrives some other way (such as piped in), it is shown here.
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
    """Show a Python warning as a [WARN] line, which also logs it.

    This replaces warnings.showwarning. It shows the warning's kind and
    place, never its text, which can quote data.
    """
    warn_user(
        msg.LIBRARY_WARNING(
            kind=category.__name__, place=f"{Path(filename).name}, line {lineno}"
        )
    )


def show(text: str = "", *, indent: int = TEXT_COLUMN, hang: int = 0) -> None:
    """Show untagged text, with every line starting at ``indent``.

    ``indent`` defaults to the text column. Use this for text such as a
    question or a row of a table. A wrapped line is indented ``hang`` more,
    as under the text of a numbered question.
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
    """Lay out every line of ``text`` after the first, to start at ``indent``.

    A line that holds a fix gets the [IDEA] tag at the tag column, padded to
    ``indent``. Any other line is indented by ``indent`` spaces.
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
    """Show ``message`` after its tag, with its fix after [IDEA].

    Any other line starts at the text column.
    """
    if not is_silenced():
        emit(
            _tag(word) + _indented(message, TEXT_COLUMN),
            error=error,
            hang=TEXT_COLUMN,
        )


def ok_user(message: str) -> None:
    """Show a result with [ OK ]: what a command did, with its counts in bold."""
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
    """Show an error message and return a failure code.

    Use it as: return fail(msg.SOMETHING(...))
    """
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
