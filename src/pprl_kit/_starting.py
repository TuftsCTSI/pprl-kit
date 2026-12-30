"""Start pprl: show a first line at once, and handle Ctrl+C until pprl is ready.

pprl's libraries take a moment to load. In a terminal, the starting line shows
until then. It is never logged.

Until the command line has loaded, the handler here stops pprl on Ctrl+C, with the
usual message and no traceback. This module installs the handler when it is
imported, before pprl imports anything else, because even the message catalog
takes a moment to load.

A worker process ignores Ctrl+C, and leaves it to the main process.
"""

import os
import signal
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType


@dataclass
class _Line:
    """The starting line, or "" when it is not on screen."""

    shown: str = ""


_line = _Line()


def take_line() -> str:
    """Return the starting line if it is on screen, or "" if not.

    The caller must erase it or end it.
    """
    shown, _line.shown = _line.shown, ""
    return shown


def main() -> int:
    """Run the ``pprl`` command, and return its exit code."""
    from . import _messages as msg  # noqa: PLC0415 (loaded after the handler)

    isatty = getattr(sys.stdout, "isatty", None)
    if isatty and isatty():
        _line.shown = msg.STARTING()
        sys.stdout.write(_line.shown)
        sys.stdout.flush()
    from . import cli  # noqa: PLC0415 (loaded while the line is on screen)

    return cli.main()


def stopped_while_starting(_signum: int, _frame: FrameType | None) -> None:
    """Stop pprl before it has finished starting, with exit code 130.

    Ctrl+C can arrive while the message catalog or the UI module is only partly
    imported. So show the message in the normal way if possible, or else as plain
    text, or else not at all.

    ``os._exit`` is safe, because nothing is open or written yet. SystemExit is not
    safe, because some libraries, such as numpy, catch it while they load. pprl
    would then continue.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ignore a second Ctrl+C.
    if take_line():
        sys.stdout.write("\n")
        sys.stdout.flush()
    try:
        from . import _messages as msg  # noqa: PLC0415 (may be half imported)

        message = msg.INTERRUPTED()
        try:
            from ._ui import fail  # noqa: PLC0415 (may be half imported)

            fail(message)
        except Exception:  # noqa: BLE001 (_ui may be half imported)
            from ._wording import FIX_PREFIX  # noqa: PLC0415 (as above)

            first, *rest = message.splitlines()
            sys.stderr.write(
                f"[STOP] {first}\n"
                + "".join(
                    f"{r}\n" if r.startswith(FIX_PREFIX) else f"       {r}\n"
                    for r in rest
                )
            )
    except Exception:  # noqa: BLE001, S110 (pprl must stop, message or not)
        pass
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    os._exit(130)


# A worker process has imported multiprocessing before it imports pprl. The main
# process has not.
_multiprocessing = sys.modules.get("multiprocessing")
if _multiprocessing is not None and _multiprocessing.parent_process() is not None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
else:
    signal.signal(signal.SIGINT, stopped_while_starting)
