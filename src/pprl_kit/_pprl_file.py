r"""Read and write pprl files, the format of every file it writes for any role.

Every pprl file has this layout:

    PPRL/1 hashes file, written by pprl-kit 3.0.0. Do not open or edit it: ...\n
    <zlib stream of: header length, header JSON, then each member's length
     and bytes, in the header's order; each length 8 bytes, big-endian>

The first line is for people to read. ``PPRL/1`` names the layout, and pprl reads only a
file that starts with it. The header says what the file is and where it came from. It
has the same keys for every kind of file:

    {"kind": "hashes", "id": "<random id of this file>",
     "project": "<project id>", "bundle_set": "<bundle set id>",
     "site": "site_a", "release": "3.0.0", "code": "5c1e0f6b...",
     "packages": {"anyascii": "0.3.3", "numpy": "2.5.4", ...},
     "install": {"kind": "uv tool", "installer": "uv", "source": "pypi"},
     "created": "2026-11-16T10:15:02-05:00",
     "members": [{"name": "hashes", "type": "csv", "rows": 812,
                  "columns": ["study_id", "hash"]}],
     "inputs": [{"kind": "prepared", "id": "<its id>", "site": "site_a",
                 "inputs": [...]}]}

An invitation and the two halves of a key pair belong to a project and an owner, but to
no bundle set, so their ``bundle_set`` is null. A key pair is made before the bundles,
and stays the same if a later set replaces them.

A file holds no checksum, and nothing computed from the secret except the hashes
themselves. zlib's own check, and the row and column counts in the header, find a
damaged file.

A command uses a file only if the same build of pprl wrote it, so the header needs no
version of its own. The build is the ``release``, the ``code`` and the versions of the
``packages``. ``install`` only helps a message say which copy of pprl it was, and is
null if it is unknown. It never holds a path, because the file is sent to others. The
random ids in ``inputs`` show which files this one was made from.

A member of the type ``locked`` holds bytes that pprl encrypted. The header gives only
its name, and reading a file never loads it.
"""

import io
import json
import re
import struct
import sys
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, override

from . import _builds, _system
from . import _messages as msg
from ._io import BLOCK, display_name, for_writing, read_strings_csv
from ._names import SITE, is_name
from ._progress import add_work, advance
from ._shared import (
    HASH_COLUMNS,
    LINKAGE_COLUMNS,
    Build,
    Member,
    UserFacingError,
    is_packages,
    is_text,
    now,
    running_build,
)
from ._wording import control_character

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Mapping
    from typing import BinaryIO, TypeIs

    import pandas as pd
    from _typeshed import WriteableBuffer

    from ._working import WorkingFile

MAGIC = b"PPRL/1 "
FIRST_LINE = (
    "PPRL/1 {kind} file, written by pprl-kit {release}. Do not open or edit it: "
    "run pprl inspect on it to see what it holds.\n"
)
_LENGTH = struct.Struct(">Q")
# The types of member. Only a CSV member's description holds more than a name and a
# type.
_CSV = "csv"
_JSON = "json"
_LOCKED = "locked"


@dataclass(frozen=True, kw_only=True)
class Kind:
    """What pprl requires of every file of one kind.

    A file must fit one of ``layouts``. A layout maps the name of each member that the
    file must have to its type: _JSON, _LOCKED, or the columns that a CSV member needs.
    Any other member is locked if the layout has a seal, and CSV if not.
    """

    layouts: tuple[Mapping[str, str | tuple[str, ...]], ...]
    in_bundle_set: bool  # If not, a file's bundle_set is null.
    of_one_site: bool  # If not, a file's site can be null.


# Every kind of file, by its name in file names and headers.
KINDS = {
    "invitation": Kind(
        layouts=({Member.SETTINGS: _JSON},),
        in_bundle_set=False,
        of_one_site=False,
    ),
    "bundle": Kind(
        layouts=({Member.KEY: _JSON},),
        in_bundle_set=True,
        of_one_site=False,
    ),
    "private_key": Kind(
        layouts=({Member.KEY: _JSON},),
        in_bundle_set=False,
        of_one_site=False,
    ),
    "public_key": Kind(
        layouts=({Member.KEY: _JSON},),
        in_bundle_set=False,
        of_one_site=False,
    ),
    "prepared": Kind(
        layouts=({Member.STUDY_IDS: (), Member.NOT_HASHED: ()},),
        in_bundle_set=True,
        of_one_site=True,
    ),
    # pprl always locks a hash file and a linkage file. It can read an unlocked one, so
    # that a command can say that it is not locked.
    "hashes": Kind(
        layouts=(
            {Member.SEAL: _JSON, Member.HASHES: _LOCKED},
            {Member.HASHES: HASH_COLUMNS},
        ),
        in_bundle_set=True,
        of_one_site=True,
    ),
    "linkage": Kind(
        layouts=(
            {Member.SEAL: _JSON, Member.LINKAGE: _LOCKED},
            {Member.LINKAGE: LINKAGE_COLUMNS},
        ),
        in_bundle_set=True,
        of_one_site=True,
    ),
    "tables": Kind(
        layouts=({Member.SEAL: _JSON},),
        in_bundle_set=True,
        of_one_site=True,
    ),
    "merged": Kind(
        layouts=({Member.SEAL: _JSON},),
        in_bundle_set=True,
        of_one_site=False,
    ),
}
# How many rows of a DataFrame are written as CSV at a time.
RENDER_ROWS = 50_000
# The header keys every file has.
_HEADER_KEYS = frozenset(
    {"kind", "id", "project", "bundle_set", "site"}
    | {"release", "code", "packages", "install", "created", "members", "inputs"}
)
# The longest JSON member that pprl reads or writes. A real project should not need one
# this long. It is short enough that a small file that expands to a huge member cannot
# fill the memory. The longest is a bundle's, which grows with the project's tables.
MAX_JSON = 10 << 20
# The longest header that pprl reads or writes, for the same reason. The longest is a
# prepared file's, which names every column of every table. A site's bundle names them
# all too, in twice the bytes. So if a project's bundles fit, its headers always fit.
MAX_HEADER = MAX_JSON
# How deeply a header's ``inputs`` can nest. The longest real chain has 5 files:
# prepared, hashes, linkage, tables and merged.
MAX_LINEAGE = 8
_RELEASE = re.compile(r"[0-9A-Za-z.+!-]{1,64}")
# A SHA-256, in hex.
_CODE = re.compile(r"[0-9a-f]{64}")
# A little more than the longest FIRST_LINE. A file with a longer one is not a pprl
# file.
MAX_FIRST_LINE = len(FIRST_LINE.format(kind=max(KINDS, key=len), release="0" * 64)) + 64


def file_name(kind: str, site: str | None = None) -> str:
    """Return the name of a pprl file of ``kind``, with ``site`` first if it is given.

    >>> file_name("hashes", "site_a"), file_name("hashes")
    ('site_a.hashes.pprl', 'hashes.pprl')
    """
    return f"{site}.{kind}.pprl" if site else f"{kind}.pprl"


class PprlFileError(UserFacingError):
    """Raised for a pprl file that cannot be used."""


class TooLongError(ValueError):
    """Raised instead of writing a file that is too long to read back.

    pprl itself is at fault, so the error has no text for the user.
    """


@dataclass
class PprlFile:
    """A pprl file's header, and its members by name.

    A CSV member is a DataFrame of strings, and a JSON member is a dict. ``members``
    does not have a member that was not loaded: a locked one, or a CSV one after a lazy
    read.
    """

    header: dict
    path: Path
    members: dict = field(default_factory=dict)

    def chunks(self, name: str, chunk_rows: int) -> Generator[pd.DataFrame]:
        """Read the CSV member ``name``, up to ``chunk_rows`` rows at a time.

        Yield DataFrames of strings. A member with no rows yields one empty DataFrame.
        Raise PprlFileError if the member does not match the header's description. This
        can happen after some of the rows were given.
        """
        described = self.member(name)
        damaged = PprlFileError(msg.FILE_DAMAGED(name=display_name(self.path)))
        if described is None or described["type"] != _CSV:
            raise damaged
        with Path(self.path).open("rb") as fh:
            try:
                payload, length = self._at_member(fh, described)
                # pragma: no mutate start, only the speed depends on the buffer
                reader = io.BufferedReader(_Part(payload, length), BLOCK)
                # pragma: no mutate end
                frames = read_strings_csv(reader, chunksize=chunk_rows)
                rows = 0
                for frame in frames:
                    if list(frame.columns) != described["columns"]:
                        raise damaged
                    rows += len(frame)
                    yield frame
            # pandas' ParserError is a ValueError.
            except ValueError, zlib.error, EOFError:
                raise damaged from None
        if rows != described["rows"]:
            raise damaged

    def blocks(self, name: str, size: int = BLOCK) -> Generator[bytes]:
        """Read the member ``name``'s bytes, ``size`` bytes at a time.

        This is how a locked member is read. Its bytes are still encrypted. Every block
        but the last is ``size`` bytes long. Raise PprlFileError if the file has no such
        member, or is damaged.
        """
        described = self.member(name)
        damaged = PprlFileError(msg.FILE_DAMAGED(name=display_name(self.path)))
        if described is None:
            raise damaged
        with Path(self.path).open("rb") as fh:
            try:
                payload, length = self._at_member(fh, described)
                while length:
                    block = payload.read(min(size, length))
                    length -= len(block)
                    yield block
            except ValueError, zlib.error, EOFError:
                raise damaged from None

    def _at_member(self, fh: BinaryIO, described: dict) -> tuple[_Payload, int]:
        """Return the payload of ``fh``, at the member ``described``, and its length."""
        payload = _payload(fh, display_name(self.path))
        for entry in [None, *self.header["members"]]:
            length = payload.length()
            if entry is described:
                return payload, length
            payload.skip(length)
        # Never: ``described`` is one of the header's own members.
        raise AssertionError

    @property
    def locked(self) -> bool:
        """Tell whether the file has locked members."""
        return any(m["type"] == _LOCKED for m in self.header["members"])

    def member(self, name: str) -> dict | None:
        """Return the header's description of the member ``name``, or None."""
        return next((m for m in self.header["members"] if m["name"] == name), None)

    @property
    def id(self) -> str:
        return self.header["id"]

    @property
    def build(self) -> Build:
        """Return the build of pprl that wrote the file."""
        return build_of(self.header)

    @property
    def lineage(self) -> dict:
        """Describe this file as a later file's ``inputs`` records it."""
        return lineage_of(self.header)


def build_of(header: dict) -> Build:
    """Return the build of pprl that wrote the file with ``header``."""
    return Build(header["release"], header["code"], header["packages"])


def lineage_of(header: dict) -> dict:
    """Describe the file with ``header`` as a later file's ``inputs`` records it."""
    return {key: header[key] for key in ("kind", "id", "site", "inputs")}


@dataclass
class Spooled:
    """A CSV member that is in a working file, so that it is never all in memory."""

    file: WorkingFile
    rows: int
    columns: list


@dataclass
class Streamed:
    """A locked member, written from a stream of blocks of bytes.

    ``length`` is the total length of the blocks, which must be known before they are
    written. ``rows`` is only for the progress bar.
    """

    length: int
    blocks: Iterable[bytes]
    rows: int = 0


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write(
    path: Path | str,
    kind: str,
    members: dict,
    *,
    provenance: dict,
    inputs: Iterable[PprlFile | dict] = (),
) -> dict:
    """Write all of a pprl file of ``kind`` at ``path``, or nothing. Return its header.

    Never overwrite an existing file. Raise TooLongError if the header or a JSON member
    is too long to read back.

    A DataFrame or a Spooled in ``members`` is written as a CSV member, a Streamed as a
    locked one, and a dict as a JSON one. ``provenance`` has the project, the bundle
    set, and the site if the file belongs to one. ``inputs`` are the files that this
    file was made from, or their lineage.
    """
    described = [_description(name, member) for name, member in members.items()]
    build = running_build()
    header = {
        "kind": kind,
        "id": str(uuid.uuid4()),
        "project": provenance["project"],
        "bundle_set": provenance["bundle_set"],
        "site": provenance.get("site"),
        "release": build.release,
        "code": build.code,
        "packages": build.packages,
        "install": _system.known_install(),
        "created": now().isoformat(timespec="seconds"),
        "members": described,
        "inputs": [f.lineage if isinstance(f, PprlFile) else f for f in inputs],
    }
    data = json.dumps(header).encode("utf-8")
    if len(data) > MAX_HEADER:
        raise TooLongError
    add_work(sum(_work(member) for member in members.values()))
    first = FIRST_LINE.format(kind=kind, release=header["release"]).encode("ascii")
    # Encrypted bytes do not compress.
    # pragma: no mutate start, the level of compression sets only the file's size
    locked = any(isinstance(member, Streamed) for member in members.values())
    compressor = zlib.compressobj(0 if locked else 6)
    # pragma: no mutate end
    with for_writing(path, binary=True) as handle:
        handle.write(first)

        def part(length: int, blocks: Iterable[bytes]) -> None:
            handle.write(compressor.compress(_LENGTH.pack(length)))
            written = 0
            for block in blocks:
                written += len(block)
                handle.write(compressor.compress(block))
            if written != length:  # Never: the file would not read back.
                raise AssertionError

        part(len(data), [data])
        for member in members.values():  # Never hold two members' bytes at once.
            size, blocks = _bytes(member)
            part(size, blocks)
            del blocks
        handle.write(compressor.flush())
    return header


def _is_frame(member: object) -> TypeIs[pd.DataFrame]:
    """Tell whether ``member`` is a DataFrame, without loading pandas.

    No member can be a DataFrame unless pandas is already loaded.
    """
    pandas = sys.modules.get("pandas")
    return pandas is not None and isinstance(member, pandas.DataFrame)


def _description(name: str, member: object) -> dict:
    """Describe a member as the header does."""
    if _is_frame(member):
        rows, columns = len(member), [str(c) for c in member.columns]
    elif isinstance(member, Spooled):
        rows, columns = member.rows, list(member.columns)
    elif isinstance(member, Streamed):
        return {"name": name, "type": _LOCKED}
    else:
        return {"name": name, "type": _JSON}
    return {"name": name, "type": _CSV, "rows": rows, "columns": columns}


def _bytes(member: object) -> tuple[int, Iterable[bytes]]:
    """Return a member's length, and its bytes in blocks that move the progress bar."""
    if isinstance(member, Spooled):
        size = member.file.size
        return size, _counted(member.file.blocks(), _per_byte(member.rows, size))
    if isinstance(member, Streamed):
        rows_per_byte = _per_byte(member.rows, member.length)
        return member.length, _counted(member.blocks, rows_per_byte)
    if _is_frame(member):
        # The length comes first, so all of the member is turned into CSV before any of
        # it is written.
        blocks = _csv_blocks(member)
        size = sum(map(len, blocks))
        return size, _counted(blocks, _per_byte(len(member), size))
    data = json.dumps(member).encode("utf-8")
    if len(data) > MAX_JSON:
        raise TooLongError
    return len(data), [data]


def _per_byte(rows: int, size: int) -> float:
    """Return how many of a member's ``rows`` each of its ``size`` bytes holds."""
    # pragma: no mutate start, any floor above 0 serves a member of no bytes
    return rows / max(size, 1)
    # pragma: no mutate end


def _work(member: object) -> int:
    """Count the progress bar units for writing ``member``.

    A DataFrame's rows count twice: as they are turned into CSV, and as they are
    written.
    """
    if isinstance(member, Spooled | Streamed):
        return member.rows
    return 2 * len(member) if _is_frame(member) else 0


def _csv_blocks(frame: pd.DataFrame) -> list:
    """Convert a DataFrame to the bytes of a CSV file, in blocks of rows.

    The blocks move the progress bar. Together, they are what to_csv writes for the
    whole DataFrame.
    """
    options = {"index": False, "lineterminator": "\n"}
    blocks = [frame.iloc[:0].to_csv(**options).encode("utf-8")]
    for start in range(0, len(frame), RENDER_ROWS):
        rows = frame.iloc[start : start + RENDER_ROWS]
        # pragma: no mutate start, a header of None leaves it out as False does
        blocks.append(rows.to_csv(header=False, **options).encode("utf-8"))
        # pragma: no mutate end
        advance(len(rows))
    return blocks


def _counted(blocks: Iterable[bytes], rows_per_byte: float) -> Iterator[bytes]:
    """Yield ``blocks``, and advance the progress bar by each block's rows."""
    for block in blocks:
        yield block
        advance(len(block) * rows_per_byte)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def is_pprl_file(path: Path | str) -> bool:
    """Tell whether the file at ``path`` starts as a pprl file does."""
    with Path(path).open("rb") as fh:
        return fh.read(len(MAGIC)) == MAGIC


def read_header(path: Path | str) -> dict:
    """Read only the header of the pprl file at ``path``, or raise PprlFileError."""
    # pragma: no mutate start, reading lazily only takes less memory
    return _read_file(path, display_name(path), lazy=True).header
    # pragma: no mutate end


def read(
    path: Path | str,
    kind: str | None = None,
    *,
    project: str | None = None,
    bundle_set: str | None = None,
    site: str | None = None,
    check_build: bool = True,
    lazy: bool = False,
    supplied: bool = False,
) -> PprlFile:
    """Read and check the pprl file at ``path``.

    Check that the file is complete, that every member's rows and columns are as the
    header says, and that this build of pprl wrote it, unless ``check_build`` is false.
    Check that the file matches each of ``kind``, ``project``, ``bundle_set`` and
    ``site`` that is given. ``bundle_set`` is not checked for a kind of file that
    belongs to no bundle set.

    ``lazy`` loads only the JSON members, for a file too large to hold in memory. It
    still checks that the file is complete. ``PprlFile.chunks`` then checks each CSV
    member's rows and columns as it reads them. If the user ``supplied`` the file's
    name, the log withholds it.

    Raise PprlFileError with a message that never quotes the file's contents. Raise
    FileNotFoundError if there is no file.
    """
    name = display_name(path, supplied=supplied)
    pprl_file = _read_file(path, name, lazy=lazy)
    header = pprl_file.header
    if kind is not None and header["kind"] != kind:
        if header["kind"] == "bundle":
            raise PprlFileError(msg.FILE_IS_BUNDLE(name=name))
        raise PprlFileError(
            msg.FILE_OTHER_KIND(
                name=name,
                found=msg.FILE_KINDS[header["kind"]],
                expected=msg.FILE_KINDS[kind],
            )
        )
    if check_build:
        verify_build(header, name)
    if project is not None and header["project"] != project:
        raise PprlFileError(msg.FILE_OTHER_PROJECT(name=name))
    if (
        bundle_set is not None
        and KINDS[header["kind"]].in_bundle_set
        and header["bundle_set"] != bundle_set
    ):
        raise PprlFileError(msg.FILE_OTHER_SET(name=name))
    if site is not None and header["site"] != site:
        raise PprlFileError(
            msg.FILE_OF_OTHER_SITE(name=name, found=header["site"], site=site)
        )
    return pprl_file


def verify_build(header: dict, name: str) -> None:
    """Raise PprlFileError if another build wrote the file with ``header``."""
    problem = _builds.other_build(
        build_of(header),
        header["install"],
        release=msg.FILE_OTHER_RELEASE,
        same_release=msg.FILE_SAME_RELEASE,
        name=name,
    )
    if problem is not None:
        raise PprlFileError(problem)


def _read_file(path: Path | str, name: str, *, lazy: bool) -> PprlFile:
    """Read the header and members of a pprl file, and check that it is complete.

    A header or a JSON member that is too long counts as damage, and is never read. A
    member that is not loaded is still decompressed, one block at a time, to check it.
    """
    damaged = PprlFileError(msg.FILE_DAMAGED(name=name))
    with Path(path).open("rb") as fh:
        payload = _payload(fh, name)
        try:
            length = payload.length()
            if length > MAX_HEADER:
                raise damaged
            header = json.loads(payload.read(length).decode("utf-8"))
            if not _well_formed(header):
                raise damaged
            pprl_file = PprlFile(header, path=Path(path))
            for described in header["members"]:
                length = payload.length()
                if described["type"] == _LOCKED or (lazy and described["type"] == _CSV):
                    payload.skip(length)
                    continue
                if described["type"] == _JSON and length > MAX_JSON:
                    raise damaged
                data = payload.read(length)
                pprl_file.members[described["name"]] = _parsed(described, data)
            if not payload.at_end():
                raise damaged
        except (
            ValueError,
            EOFError,
            zlib.error,
            UnicodeDecodeError,  # pandas' ParserError is a ValueError
            RecursionError,  # JSON nested too deeply to parse
        ):
            raise damaged from None
    return pprl_file


def _payload(fh: BinaryIO, name: str) -> _Payload:
    """Open the payload of the pprl file ``fh``, which follows its first line.

    Raise PprlFileError if the file ``name`` is not a pprl file.
    """
    if fh.read(len(MAGIC)) != MAGIC or not fh.readline(MAX_FIRST_LINE).endswith(b"\n"):
        raise PprlFileError(msg.NOT_A_PPRL_FILE(name=name))
    return _Payload(fh)


class _Payload:
    """A pprl file's payload, decompressed as it is read.

    The payload is a series of parts, each with its length before it.
    """

    fh: BinaryIO
    stream: zlib._Decompress
    buffer: bytearray

    def __init__(self, fh: BinaryIO) -> None:
        self.fh, self.stream, self.buffer = fh, zlib.decompressobj(), bytearray()

    def _fill(self, size: int) -> None:
        """Decompress until ``size`` bytes are buffered, or the payload ends.

        Decompress at most one block at a time, however much the file's bytes expand.
        """
        # pragma: no mutate start, reading one block more changes nothing
        while len(self.buffer) < size and not self.stream.eof:
            # pragma: no mutate end
            compressed = self.stream.unconsumed_tail or self.fh.read(BLOCK)
            if not compressed:
                raise EOFError
            self.buffer += self.stream.decompress(compressed, BLOCK)

    def read(self, size: int) -> bytes:
        """Read the next ``size`` bytes. Raise EOFError if there are fewer."""
        self._fill(size)
        if len(self.buffer) < size:
            raise EOFError
        data = bytes(self.buffer[:size])
        del self.buffer[:size]
        return data

    def length(self) -> int:
        """Read the length of the next part."""
        (length,) = _LENGTH.unpack(self.read(_LENGTH.size))
        return length

    def skip(self, size: int) -> None:
        """Skip the next ``size`` bytes, one block at a time."""
        while size:
            size -= len(self.read(min(size, BLOCK)))

    def at_end(self) -> bool:
        """Tell whether the payload and the compressed stream both end here."""
        # pragma: no mutate start, reading one block more changes nothing
        self._fill(1)
        # pragma: no mutate end
        return not self.buffer and self.stream.eof


class _Part(io.RawIOBase):
    """One part of a payload, ``size`` bytes long, as a file that pandas can read."""

    payload: _Payload
    left: int

    def __init__(self, payload: _Payload, size: int) -> None:
        self.payload, self.left = payload, size

    def readable(self) -> bool:
        return True

    @override
    def readinto(self, buffer: WriteableBuffer, /) -> int:
        view = memoryview(buffer)
        size = min(len(view), self.left, BLOCK)
        if not size:
            return 0
        data = self.payload.read(size)
        view[:size] = data
        self.left -= size
        return size


def _well_formed(header: dict) -> bool:
    """Tell whether a header is one that pprl could have written."""
    return (
        isinstance(header, dict)
        and set(header) == _HEADER_KEYS
        and _is_kind(header["kind"])
        and all(_is_id(header[key]) for key in ("id", "project"))
        and _is_bundle_set(header["kind"], header["bundle_set"])
        and _is_site(header["kind"], header["site"])
        and isinstance(header["release"], str)
        and _RELEASE.fullmatch(header["release"]) is not None
        and isinstance(header["code"], str)
        and _CODE.fullmatch(header["code"]) is not None
        and is_packages(header["packages"])
        and (header["install"] is None or _system.is_install(header["install"]))
        and _is_moment(header["created"])
        and _are_members(header["members"])
        and _has_its_members(header["kind"], header["members"])
        and _is_lineage(header["inputs"])
    )


def _is_id(value: object) -> bool:
    """Tell whether a value is a UUID, written as pprl writes one.

    >>> _is_id("00000000-0000-4000-8000-000000000000")
    True
    >>> [_is_id(v) for v in ("00000000000040008000000000000000", "x", 1)]
    [False, False, False]
    """
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _is_kind(value: object) -> bool:
    """Tell whether a value names a kind of file.

    >>> _is_kind("hashes"), _is_kind("other"), _is_kind([])
    (True, False, False)
    """
    return isinstance(value, str) and value in KINDS


def _is_bundle_set(kind: str, value: object) -> bool:
    """Tell whether ``value`` is valid as the bundle set of a file of ``kind``."""
    return _is_id(value) if KINDS[kind].in_bundle_set else value is None


def _is_site(kind: str, value: object) -> bool:
    """Tell whether ``value`` is valid as the site of a file of ``kind``.

    >>> _is_site("hashes", "site_a"), _is_site("hashes", None), _is_site("merged", None)
    (True, False, True)
    """
    if value is None:
        return not KINDS[kind].of_one_site
    return is_name(value, SITE)


def _is_moment(value: object) -> bool:
    """Tell whether a value is a time with its time zone, as a header has it.

    >>> [_is_moment(v) for v in ("2026-11-16T10:15:02-05:00", "2026-11-16T10:15:02", 1)]
    [True, False, False]
    """
    if not isinstance(value, str):
        return False
    try:
        return datetime.fromisoformat(value).utcoffset() is not None
    except ValueError:
        return False


def _is_shown_text(value: object) -> bool:
    r"""Tell whether a value is text that a message or a log can show.

    JSON can encode half of a surrogate pair, which no text encoding can write.

    >>> [_is_shown_text(v) for v in ("a", "", "\ud800", "\x1b[2J", 1)]
    [True, False, False, False, False]
    """
    if not is_text(value) or control_character(value) is not None:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _are_members(members: object) -> bool:
    """Tell whether a value is a valid ``members`` list, with each name used once."""
    return (
        isinstance(members, list)
        and all(_is_member(member) for member in members)
        and len({member["name"] for member in members}) == len(members)
    )


def _is_member(member: object) -> bool:
    """Tell whether a value is a valid description of a member.

    A CSV member must have a column, because without one it would have no header row.
    """
    if not isinstance(member, dict) or not _is_shown_text(member.get("name")):
        return False
    if member.get("type") in (_JSON, _LOCKED):
        return set(member) == {"name", "type"}
    return (
        member.get("type") == _CSV
        and set(member) == {"name", "type", "rows", "columns"}
        and type(member["rows"]) is int
        and member["rows"] >= 0
        and isinstance(member["columns"], list)
        and len(member["columns"]) > 0
        and all(_is_shown_text(column) for column in member["columns"])
    )


def _has_its_members(kind: str, members: list[dict]) -> bool:
    """Tell whether ``members`` fit one of the layouts of a file of ``kind``."""
    return any(_fits(layout, members) for layout in KINDS[kind].layouts)


def _fits(layout: Mapping[str, str | tuple[str, ...]], members: list[dict]) -> bool:
    """Tell whether ``members`` fit ``layout``.

    >>> seal = {"name": "sealed key", "type": "json"}
    >>> _fits({"sealed key": "json"}, [seal, {"name": "visits", "type": "locked"}])
    True
    >>> _fits({"sealed key": "json", "hashes": "locked"}, [seal])
    False
    """
    other = _LOCKED if Member.SEAL in layout else ()
    return layout.keys() <= {member["name"] for member in members} and all(
        _is_of_type(member, layout.get(member["name"], other)) for member in members
    )


def _is_of_type(member: dict, needed: str | tuple[str, ...]) -> bool:
    """Tell whether ``member`` is of the type ``needed``, or CSV with those columns."""
    if isinstance(needed, str):
        return member["type"] == needed
    return member["type"] == _CSV and set(needed) <= set(member["columns"])


def _is_lineage(inputs: object, depth: int = 1) -> bool:
    """Tell whether a value is a valid ``inputs`` list, nested ``depth`` levels deep."""
    return (
        isinstance(inputs, list)
        and (not inputs or depth <= MAX_LINEAGE)
        and all(_is_input(entry, depth) for entry in inputs)
    )


def _is_input(entry: object, depth: int) -> bool:
    """Tell whether a value is a valid entry in a file's lineage."""
    return (
        isinstance(entry, dict)
        and set(entry) == {"kind", "id", "site", "inputs"}
        and _is_kind(entry["kind"])
        and _is_id(entry["id"])
        and _is_site(entry["kind"], entry["site"])
        and _is_lineage(entry["inputs"], depth + 1)
    )


def _parsed(described: dict, data: bytes) -> pd.DataFrame | object:
    """Parse one member, and check it against its description in the header."""
    if described["type"] == _JSON:
        return json.loads(data.decode("utf-8"))
    df = read_strings_csv(io.BytesIO(data))
    if list(df.columns) != described["columns"] or len(df) != described["rows"]:
        raise ValueError
    return df


def lineage_ids(lineage: list[dict], kind: str) -> dict[str, str]:
    """Find the ids of every file of ``kind`` in ``lineage``, at any depth, by site.

    >>> prepared = {"kind": "prepared", "id": "c", "site": "a", "inputs": []}
    >>> lineage = [{"kind": "hashes", "id": "h", "site": "a", "inputs": [prepared]}]
    >>> lineage_ids(lineage, "prepared")
    {'a': 'c'}
    """
    found = {}
    for entry in lineage:
        if entry["kind"] == kind:
            found[entry["site"]] = entry["id"]
        found |= lineage_ids(entry["inputs"], kind)
    return found
