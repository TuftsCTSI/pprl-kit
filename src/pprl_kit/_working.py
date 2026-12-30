"""Keep a command's working data on disk, encrypted with a key it never writes.

A table can be far larger than memory, so a command writes parts of it to working
files. Their rows hold patient data, some of which the workspace otherwise holds only
locked.

Each run of a command makes a random AES-256 key, which is only ever in memory. So
once the run ends, however it ends, nothing can read its working files. This includes
a file that a killed run left behind, and a deleted file that is still on the disk.
This does not protect what the system itself copies from memory to disk, for example
to swap or to hibernate.

A working file is a series of pieces. Each piece is its length (4 bytes, big-endian),
then its AES-256-GCM encryption. Its nonce is its file's number in the run (4 bytes)
and its place in the file (8 bytes), so no nonce is used twice. The run remembers how
many pieces each file has. So a piece that is changed, moved, dropped or swapped with
another file's does not decrypt.
"""

import contextlib
import errno
import itertools
import struct
from typing import TYPE_CHECKING, cast

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ._io import (
    BLOCK,
    CHUNK_ROWS,
    as_file,
    for_appending,
    read_strings_csv,
    temporary_folder,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path

    import numpy as np
    import pandas as pd

_LENGTH = struct.Struct(">I")
_NONCE = struct.Struct(">IQ")


class WorkingFile:
    """A working file, encrypted with its run's key.

    ``size`` is how many bytes have been written, before encryption. The file is not on
    disk until something is written to it.
    """

    path: Path
    size: int
    _aead: AESGCM
    _number: int
    _pieces: int

    def __init__(self, path: Path, aead: AESGCM, number: int) -> None:
        self.path, self.size = path, 0
        self._aead, self._number, self._pieces = aead, number, 0

    def write(self, data: bytes) -> None:
        """Encrypt ``data``, and append it to the file."""
        if not data:
            return
        with for_appending(self.path, binary=True) as fh:
            for start in range(0, len(data), BLOCK):
                piece = data[start : start + BLOCK]
                nonce = _NONCE.pack(self._number, self._pieces)
                self._pieces += 1
                locked = self._aead.encrypt(nonce, piece, None)
                fh.write(_LENGTH.pack(len(locked)))
                fh.write(locked)
        self.size += len(data)

    def blocks(self) -> Generator[bytes]:
        """Decrypt the file, a block at a time.

        Raise OSError if the file is not as it was written.
        """
        if not self._pieces:
            return
        with self.path.open("rb") as fh:
            for place in range(self._pieces):
                try:
                    (length,) = _LENGTH.unpack(fh.read(_LENGTH.size))
                    nonce = _NONCE.pack(self._number, place)
                    piece = self._aead.decrypt(nonce, fh.read(length), None)
                except InvalidTag, ValueError, struct.error:
                    reason = "a working file is not as it was written"
                    raise OSError(errno.EIO, reason) from None
                yield piece


class WorkingFiles:
    """The working files of one run of a command."""

    folder: Path
    _aead: AESGCM
    _numbers: itertools.count[int]

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._aead = AESGCM(AESGCM.generate_key(bit_length=256))
        self._numbers = itertools.count()

    def new(self) -> WorkingFile:
        """Return a new, empty working file, whose name says nothing about it."""
        number = next(self._numbers)
        return WorkingFile(self.folder / str(number), self._aead, number)


@contextlib.contextmanager
def working_files(folder: Path | str) -> Generator[WorkingFiles]:
    """Make a new folder in the workspace, ``folder``, for a command's working files.

    It is removed when the block ends, however it ends. A run that is killed leaves it
    behind, as .tmp.*, and nothing can read it. pprl destroy deletes it.
    """
    with temporary_folder(folder, ignore_cleanup_errors=True) as path:
        yield WorkingFiles(path)


def _csv(rows: pd.DataFrame) -> Iterator[bytes]:
    """Write ``rows`` as CSV without a header, a chunk at a time."""
    for start in range(0, len(rows), CHUNK_ROWS):
        chunk = rows.iloc[start : start + CHUNK_ROWS]
        text = chunk.to_csv(header=False, index=False, lineterminator="\n")
        yield text.encode("utf-8")


class Buckets:
    """A table's rows, split into working files, each of which fits in memory.

    A command puts each row in the bucket for its patient or person. So all of a
    patient's rows are in the same bucket, which has the same number in every table.

    ``counts`` is how many rows each bucket has.
    """

    files: list[WorkingFile]
    columns: list[str]
    counts: list[int]

    def __init__(self, working: WorkingFiles, count: int, columns: list[str]) -> None:
        self.files = [working.new() for _ in range(count)]
        self.columns = list(columns)
        self.counts = [0] * count

    @property
    def rows(self) -> int:
        """Count the rows in every bucket."""
        return sum(self.counts)

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[pd.DataFrame]:
        """Yield each bucket's rows in turn."""
        return map(self.read, range(len(self)))

    def append(self, rows: pd.DataFrame, of: pd.Series | np.ndarray | int) -> None:
        """Append ``rows``, which have at least the buckets' columns, to their buckets.

        ``of`` gives each row's bucket, as DataFrame.groupby takes it, or one bucket for
        all of them.
        """
        parts = [(of, rows)] if isinstance(of, int) else rows.groupby(of)
        for b, part in parts:
            b = cast("int", b)  # groupby's keys are buckets
            for block in _csv(part[self.columns]):
                self.files[b].write(block)
            self.counts[b] += len(part)

    def read(self, b: int) -> pd.DataFrame:
        """Read the rows of bucket ``b`` as a DataFrame of strings."""
        if not self.counts[b]:
            import pandas as pd  # noqa: PLC0415 (slow to load)

            return pd.DataFrame(columns=self.columns, dtype=str)
        with contextlib.closing(self.files[b].blocks()) as blocks:
            return read_strings_csv(as_file(blocks), header=None, names=self.columns)

    def spool(
        self,
        write: Callable[[bytes], object],
        columns: list[str] | None = None,
        each: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        on_rows: Callable[[int], None] | None = None,
    ) -> int:
        """Pass every bucket to ``write``, in turn, as one CSV file with a header.

        If ``each`` is given, write the rows that it returns for each bucket's rows.
        ``columns`` is the buckets' own columns by default. Call ``on_rows`` after each
        bucket, with how many rows the bucket has. Return how many rows were written.
        """
        import pandas as pd  # noqa: PLC0415 (slow to load)

        columns = self.columns if columns is None else columns
        header = pd.DataFrame(columns=columns).to_csv(index=False, lineterminator="\n")
        write(header.encode("utf-8"))
        written = 0
        for b, count in enumerate(self.counts):
            if not count:
                continue
            if each is None:
                for block in self.files[b].blocks():
                    write(block)
                written += count
            else:
                rows = each(self.read(b)).reindex(columns=columns)
                for block in _csv(rows):
                    write(block)
                written += len(rows)
            if on_rows is not None:
                on_rows(count)
        return written
