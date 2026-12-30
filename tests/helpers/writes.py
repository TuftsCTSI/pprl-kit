"""Collect every file that a block of a test writes, even one that is then deleted."""

import contextlib
import os
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable


@dataclass
class Written:
    """The files that a ``written`` block wrote, and what they held.

    ``opened`` has the path of each file that was opened to write. ``contents`` has each
    (path, contents), read just before the file was deleted or renamed, or once the
    block ended.
    """

    opened: set[Path] = field(default_factory=set)
    contents: list[tuple[Path, bytes]] = field(default_factory=list)

    def keep(self, path: Path) -> None:
        """Keep what the file at ``path`` holds, if the block wrote it."""
        if path in self.opened and path.is_file():
            self.contents.append((path, path.read_bytes()))

    def working(self) -> Written:
        """Return only the files that were in a command's working folder."""
        return Written(
            self.opened,
            [
                (path, held)
                for path, held in self.contents
                if path.parent.name.startswith(".tmp.")
            ],
        )

    def holding(self, values: Iterable[str | bytes]) -> dict[str, bytes]:
        """Find which of ``values`` can be read in each file, by the file's name.

        This also looks in what the file decompresses to. It finds only one value for
        each file.
        """
        sought = [v.encode("utf-8") if isinstance(v, str) else v for v in values]
        assert sought, "There is something to look for"
        return {
            path.name: value
            for path, held in self.contents
            for value in sought
            if any(value in form for form in _readable(held))
        }


def _readable(held: bytes) -> list[bytes]:
    """Return a file's bytes, and what they decompress to, if they do.

    A working file is in pieces, each after its length, and encryption adds a tag to the
    end of each. So also return its pieces joined, with and without their last 16 bytes.
    This finds data that was not encrypted, even if it runs across pieces.
    """
    pieces = _pieces(held)
    joined = [b"".join(pieces), b"".join(piece[:-16] for piece in pieces)]
    forms = [held, *joined]
    # A pprl file has a first line.
    for start in (held, held.partition(b"\n")[2], *joined):
        with contextlib.suppress(zlib.error):
            forms.append(zlib.decompressobj().decompress(start))
    return forms


def _pieces(held: bytes) -> list[bytes]:
    """Return a working file's pieces, or none for any other file."""
    pieces, start = [], 0
    while start < len(held):
        end = start + 4 + int.from_bytes(held[start : start + 4], "big")
        if end > len(held):
            return []
        pieces.append(held[start + 4 : end])
        start = end
    return pieces


# What each ``written`` block in progress has written, the innermost last.
_writing: list[Written] = []


def _note_written(event: str, args: tuple) -> None:
    """Note each file that is opened to write, and what it holds before it goes."""
    if not _writing or not args or not isinstance(args[0], str | os.PathLike):
        return
    found, path = _writing[-1], Path(args[0]).absolute()
    if event == "open" and (args[2] or 0) & (os.O_WRONLY | os.O_RDWR):
        if path != Path(os.devnull).absolute():
            found.opened.add(path)
    elif event in ("os.remove", "os.rename", "os.link"):
        found.keep(path)
    elif event == "shutil.rmtree":  # Its own deletions give no full paths.
        for inside in [p for p in found.opened if p.is_relative_to(path)]:
            found.keep(inside)


sys.addaudithook(_note_written)


@contextlib.contextmanager
def written() -> Generator[Written]:
    """Collect every file that the block writes, even one that is then deleted.

    This does not see what worker processes write. Fail if what a file held could not be
    read.
    """
    found = Written()
    _writing.append(found)
    try:
        yield found
    finally:
        _writing.pop()
    for path in found.opened:
        found.keep(path)
    missed = found.opened - {path for path, _held in found.contents}
    assert not missed, f"Written, but not read: {missed}"
