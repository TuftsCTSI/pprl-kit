"""Test what a pprl file's header and members can be, and how a bad file is refused."""

import copy
import io
import json
import os
import shutil
import struct
import tracemalloc
import zlib
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from pprl_kit import _messages as msg
from pprl_kit import _pprl_file, _wording
from pprl_kit._io import BLOCK, write_text
from pprl_kit._names import LONGEST
from pprl_kit._people import MOST_SITES
from pprl_kit._pprl_file import (
    FIRST_LINE,
    KINDS,
    MAGIC,
    MAX_HEADER,
    MAX_JSON,
    MAX_LINEAGE,
    PprlFileError,
    TooLongError,
)
from pprl_kit._shared import (
    RELEASE,
    Build,
    Member,
    running_build,
)
from tests.helpers.files import write_again
from tests.helpers.output import shows
from tests.helpers.project import (
    OTHER_BUILD_SHOWN,
    OTHER_CODE,
    OTHER_INSTALL,
    PROJECT_SETTINGS,
    SITE_TABLES,
    SITES,
    provenance,
    write_yaml,
)
from tests.helpers.workspaces import coordinator_workspace, make_workspace, run_in

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path

    from pprl_kit._pprl_file import _Payload

LENGTH = struct.Struct(">Q")
ID = "11111111-1111-4111-8111-111111111111"
LONG = "x" * 10_000
# The value that each header key is set to, by the name of the test case.
VALUES = {
    "none": None,
    "true": True,
    "zero": 0,
    "negative": -1,
    "empty": "",
    "no_items": [],
    "no_keys": {},
    "long": LONG,
}
HEADER_KEYS = (
    "kind",
    "id",
    "project",
    "bundle_set",
    "site",
    "release",
    "code",
    "packages",
    "install",
    "created",
    "members",
    "inputs",
)
CSV_MEMBER_KEYS = ("name", "type", "rows", "columns")
JSON_MEMBER_KEYS = ("name", "type")
INPUT_KEYS = ("kind", "id", "site", "inputs")
# The names in VALUES of the wrong values that each key is set to. There is one for each
# check of that key that no case in BROKEN or BROKEN_JSON reaches, and at least one for
# each key that those cases leave out.
WRONG = {
    "header": {
        "id": ("none",),
        "site": ("long",),
        "release": ("none",),
        "code": ("none",),
        "packages": ("none", "no_keys"),
        "install": ("true", "no_keys"),
        "created": ("none",),
        "members": ("no_items",),
        "inputs": ("none",),
    },
    "csv member": {
        "name": ("none",),
        "type": ("none",),
        "rows": ("negative",),
        "columns": ("none", "no_items"),
    },
    "json member": {"name": ("long",), "type": ("none",)},
    "input": {"site": ("true",), "inputs": ("none",)},
}


def _valid(folder: Path, kind: str = "linkage") -> tuple[dict, list[bytes]]:
    """Make the header and member bytes of a valid file of ``kind``, with an input.

    A linkage file has a CSV member, and a bundle has a JSON member.
    """
    path = folder / "valid.pprl"
    source = {
        "kind": "prepared",
        "id": ID,
        "site": "site_a",
        "inputs": [],
    }
    if kind == "bundle":
        members = {Member.KEY: {"locked": "00"}}
    else:
        members = {
            Member.LINKAGE: pd.DataFrame({"study_id": ["1"], "group_id": ["1"]}),
        }
    _pprl_file.write(
        path, kind, members, provenance=provenance("site_a"), inputs=[source]
    )
    _first, _newline, compressed = path.read_bytes().partition(b"\n")
    data = zlib.decompress(compressed)
    parts = []
    while data:
        (length,) = LENGTH.unpack(data[: LENGTH.size])
        parts.append(data[LENGTH.size : LENGTH.size + length])
        data = data[LENGTH.size + length :]
    path.unlink()
    return json.loads(parts[0]), parts[1:]


def _framed(path: Path, header: dict | bytes, parts: Iterable[bytes]) -> Path:
    """Write ``header`` and ``parts`` at ``path``, framed as pprl frames a file.

    ``header`` is bytes, or a value to write as JSON.
    """
    data = header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
    body = b"".join(LENGTH.pack(len(part)) + part for part in (data, *parts))
    first = FIRST_LINE.format(kind="hashes", release="3.0.0").encode("ascii")
    path.write_bytes(first + zlib.compress(body))
    return path


def _readers(path: Path) -> tuple[Callable[[], object], ...]:
    """Return each way to read the file at ``path``, as a function with no arguments."""
    return (
        lambda: _pprl_file.read(path),
        lambda: _pprl_file.read(path, lazy=True),
        lambda: _pprl_file.read_header(path),
    )


def _assert_damaged(path: Path) -> None:
    """Check that every way of reading the file at ``path`` says that it is damaged."""
    for reader in _readers(path):
        with pytest.raises(PprlFileError) as problem:
            reader()
        assert shows(msg.FILE_DAMAGED, str(problem.value))


def _assert_reads(path: Path) -> None:
    """Check that every way of reading the file at ``path`` succeeds."""
    for reader in _readers(path):
        reader()


def _removed(key: str, where: Callable[[dict], dict]) -> Callable[[dict], None]:
    def change(header: dict) -> None:
        del where(header)[key]

    return change


def _set(
    key: str | int, value: object, where: Callable[[dict], dict]
) -> Callable[[dict], None]:
    def change(header: dict) -> None:
        where(header)[key] = copy.deepcopy(value)

    return change


def _header(header: dict) -> dict:
    return header


def _csv_member(header: dict) -> dict:
    return header["members"][0]


def _json_member(header: dict) -> dict:
    """Return a bundle's JSON member."""
    return header["members"][0]


def _input(header: dict) -> dict:
    return header["inputs"][0]


def _broken_keys(
    what: str, keys: Iterable[str], where: Callable[[dict], dict]
) -> Iterator[tuple[str, Callable[[dict], None]]]:
    """Make cases that remove each of ``keys``, or set it to each of its WRONG values.

    Each case is (test id, change to make to a header).
    """
    for key in keys:
        yield f"{what} no_{key}", _removed(key, where)
        for name in WRONG[what].get(key, ()):
            yield f"{what} {key}={name}", _set(key, VALUES[name], where)


def _nested(depth: int) -> list:
    """Make an ``inputs`` list ``depth`` levels deep, with one input at each level."""
    inputs = []
    for _ in range(depth):
        inputs = [{"kind": "prepared", "id": ID, "site": "site_a", "inputs": inputs}]
    return inputs


def _duplicate_member(header: dict) -> None:
    header["members"].append(copy.deepcopy(header["members"][0]))


BROKEN = {
    **dict(_broken_keys("header", HEADER_KEYS, _header)),
    **dict(_broken_keys("csv member", CSV_MEMBER_KEYS, _csv_member)),
    **dict(_broken_keys("input", INPUT_KEYS, _input)),
    "an unknown key": _set("more", 1, _header),
    "a role": _set("role", "site", _header),
    "an unknown kind": _set("kind", "other", _header),
    "id without dashes": _set("id", ID.replace("-", ""), _header),
    "id in capitals": _set("id", "ABCDEF12-1111-4111-8111-111111111111", _header),
    "id in braces": _set("id", "{" + ID + "}", _header),
    "bundle set not an id": _set("bundle_set", "other", _header),
    "project not an id": _set("project", "other", _header),
    "no site for a site's file": _set("site", None, _header),
    "no site for a site's input": _set("site", None, _input),
    "site with a space": _set("site", "site a", _header),
    "site named for a device": _set("site", "con", _header),
    "site name too long": _set("site", "x" * (LONGEST + 1), _header),
    "release with a space": _set("release", "3.0 0", _header),
    "release too long": _set("release", "3" * 65, _header),
    "release not ASCII": _set("release", "3.0.é", _header),
    "code not a fingerprint": _set("code", "0123abc", _header),
    "packages not versions": _set("packages", {"numpy": 2}, _header),
    "a version with a control character": _set(
        "packages", {"numpy": "\x1b[2J"}, _header
    ),
    "a package that is a path": _set("packages", {"/home/a": "1"}, _header),
    "too many packages": _set(
        "packages", {f"package{n}": "1" for n in range(1000)}, _header
    ),
    "install with a path": _set(
        "install", OTHER_INSTALL | {"wheel": "/home/a.whl"}, _header
    ),
    "install with a Windows path": _set(
        "install", OTHER_INSTALL | {"wheel": "C:\\a.whl"}, _header
    ),
    "install with a control character": _set(
        "install", OTHER_INSTALL | {"installer": "\x1b[2J"}, _header
    ),
    "install too long": _set("install", OTHER_INSTALL | {"installer": LONG}, _header),
    "install with more": _set("install", OTHER_INSTALL | {"folder": "a"}, _header),
    "created without a time zone": _set("created", "2026-11-16T10:15:02", _header),
    "created only a date": _set("created", "2026-11-16", _header),
    "created not a time": _set("created", "yesterday", _header),
    "members not a list": _set("members", {"a": 1}, _header),
    "a member not a dict": _set(0, "hashes", lambda h: h["members"]),
    "a CSV member with more": _set("more", 1, _csv_member),
    "rows true": _set("rows", value=True, where=_csv_member),
    "rows float": _set("rows", 1.0, _csv_member),
    "columns not text": _set("columns", ["group_id", "site", 1], _csv_member),
    "columns blank": _set("columns", ["group_id", "site", " "], _csv_member),
    "a column of half a character": _set("columns", ["\ud800"], _csv_member),
    "a name of half a character": _set("name", "\ud800", _csv_member),
    "duplicate member names": _duplicate_member,
    "an input not a dict": _set("inputs", ["prepared"], _header),
    "an input with more": _set("more", 1, _input),
    "an input of an unknown kind": _set("kind", "other", _input),
    "an input's id not an id": _set("id", "other", _input),
    "inputs too deep": _set("inputs", _nested(MAX_LINEAGE + 1), _header),
}
# These two cases once raised a KeyError.
assert {"csv member no_name", "csv member no_columns"} <= set(BROKEN)
# Broken headers of a bundle, whose only member is JSON.
BROKEN_JSON = {
    **dict(_broken_keys("json member", JSON_MEMBER_KEYS, _json_member)),
    "a member of an unknown type": _set("type", "xml", _json_member),
    "a JSON member with rows": _set("rows", 1, _json_member),
    "a JSON member as CSV": _set("type", "csv", _json_member),
}


class TestBrokenHeaders:
    """Headers that are not as pprl writes them."""

    @pytest.mark.parametrize("change", BROKEN.values(), ids=BROKEN.keys())
    def test_is_damaged(self, tmp_path: Path, change: Callable[[dict], None]) -> None:
        """A header that differs in any way from what pprl writes is damaged."""
        header, parts = _valid(tmp_path)
        change(header)
        _assert_damaged(_framed(tmp_path / "broken.pprl", header, parts))

    @pytest.mark.parametrize("change", BROKEN_JSON.values(), ids=BROKEN_JSON.keys())
    def test_json_is_damaged(
        self, tmp_path: Path, change: Callable[[dict], None]
    ) -> None:
        """A JSON member that differs from what pprl writes is damaged."""
        header, parts = _valid(tmp_path, "bundle")
        change(header)
        _assert_damaged(_framed(tmp_path / "broken.pprl", header, parts))

    @pytest.mark.parametrize("kind", ["linkage", "bundle"])
    def test_valid_is_read(self, tmp_path: Path, kind: str) -> None:
        """A valid header, framed by these tests, is read.

        So each broken header fails only because of what is broken.
        """
        header, parts = _valid(tmp_path, kind)
        _assert_reads(_framed(tmp_path / "valid.pprl", header, parts))

    @pytest.mark.parametrize(
        ("key", "value", "kind"),
        [
            ("site", None, "bundle"),
            ("site", "x" * LONGEST, "linkage"),
            ("release", "1!3.0.0rc1.dev0+local-1", "linkage"),
            ("install", None, "linkage"),
            ("install", {"kind": "new kind", "source": "new source"}, "linkage"),
            ("created", "2026-11-16T15:15:02+00:00", "linkage"),
            ("inputs", [], "linkage"),
            ("inputs", _nested(MAX_LINEAGE), "linkage"),
        ],
        ids=[
            "no site",
            "longest site",
            "every release character",
            "unknown install",
            "install unknown to this build",
            "UTC",
            "no inputs",
            "deepest inputs",
        ],
    )
    def test_allowed(self, tmp_path: Path, key: str, value: object, kind: str) -> None:
        """A value that a header of ``kind`` may have is not refused.

        A bundle may belong to no single site, as an agent's does.
        """
        header, parts = _valid(tmp_path, kind)
        header[key] = value
        path = _framed(tmp_path / "allowed.pprl", header, parts)
        for read in (
            lambda: _pprl_file.read(path, check_build=False),
            lambda: _pprl_file.read(path, check_build=False, lazy=True),
            lambda: _pprl_file.read_header(path),
        ):
            read()

    @pytest.mark.parametrize("release", ["0.0.1", RELEASE])
    @pytest.mark.parametrize("kind", ["linkage", "bundle"])
    def test_other_build(self, tmp_path: Path, kind: str, release: str) -> None:
        """A file that another build wrote is refused, even a build of this release.

        The message names both builds, and how each was installed. If the build is not
        to be checked, the file is read.
        """
        header, parts = _valid(tmp_path, kind)
        header |= {"release": release, "code": OTHER_CODE, "install": OTHER_INSTALL}
        path = _framed(tmp_path / "other.pprl", header, parts)
        same_release = release == RELEASE
        for lazy in (False, True):
            with pytest.raises(PprlFileError) as problem:
                _pprl_file.read(path, lazy=lazy)
            text = str(problem.value)
            assert shows(
                msg.FILE_SAME_RELEASE if same_release else msg.FILE_OTHER_RELEASE, text
            ), text
            assert f"pprl-kit {release} {OTHER_BUILD_SHOWN})" in text, text
            running = (
                f"pprl-kit {RELEASE} (code {running_build().short_code}, installed"
            )
            assert running in text, text
            read = _pprl_file.read(path, check_build=False, lazy=lazy)
            assert read.build == Build(release, OTHER_CODE, header["packages"])

    def test_other_packages(self, tmp_path: Path) -> None:
        """A file from the same code, but another version of a package, is refused.

        The message gives both versions of that package, and no others. The other build
        may have recorded other packages than this one.
        """
        header, parts = _valid(tmp_path)
        ours = running_build().packages
        path = _framed(
            tmp_path / "other.pprl",
            header | {"packages": ours | {"numpy": "0.0.1", "more": "7.0"}},
            parts,
        )
        with pytest.raises(PprlFileError) as problem:
            _pprl_file.read(path)
        text = str(problem.value)
        assert shows(msg.FILE_SAME_RELEASE, text), text
        assert "with numpy 0.0.1, more 7.0)" in text, text
        assert f"numpy {ours['numpy']}" in text, text
        assert "the same release with different packages" in text, text
        assert "pandas" not in text, text

    def test_same_build_installed_otherwise(self, tmp_path: Path) -> None:
        """A file is read however the build that wrote it was installed."""
        header, parts = _valid(tmp_path)
        header["install"] = OTHER_INSTALL
        _assert_reads(_framed(tmp_path / "same.pprl", header, parts))

    def test_no_rows(self, tmp_path: Path) -> None:
        """A CSV member with no rows is well formed."""
        frame = pd.DataFrame({"study_id": [], "hash": []}, dtype=str)
        path = tmp_path / "empty.pprl"
        _pprl_file.write(
            path, "hashes", {"hashes": frame}, provenance=provenance("site_a")
        )
        _assert_reads(path)

    def test_no_columns(self, tmp_path: Path) -> None:
        """A CSV member with no columns is damaged, because it would have no header row.

        This is so even if the file does not need the member.
        """
        header, parts = _valid(tmp_path)
        other = {"name": "other", "type": "csv", "rows": 0, "columns": []}
        header["members"].append(other)
        _assert_damaged(_framed(tmp_path / "broken.pprl", header, [*parts, b""]))

    def test_name_supplied(self, tmp_path: Path) -> None:
        """A message names the file. If the user gave the name, the log withholds it."""
        path = _framed(tmp_path / "broken.pprl", b"{", [])
        readers = {
            False: lambda: _pprl_file.read(path),
            True: lambda: _pprl_file.read(path, supplied=True),
        }
        for withheld, reader in readers.items():
            with pytest.raises(PprlFileError) as problem:
                reader()
            logged = _wording.logged(str(problem.value))
            assert (path.name not in logged) == withheld, logged

    @pytest.mark.parametrize(
        "data",
        [b"[]", b"1", b"null", b'"text"', b"{", b"\xff", b"[" * 200_000],
        ids=["list", "number", "null", "text", "cut short", "not UTF-8", "too deep"],
    )
    def test_not_a_header(self, tmp_path: Path, data: bytes) -> None:
        """A header that is not a JSON object, or not JSON, is damaged."""
        _assert_damaged(_framed(tmp_path / "broken.pprl", data, []))


class TestFraming:
    """Files whose parts are not framed as pprl frames them."""

    def _refused(self, path: Path) -> None:
        """Check that the file at ``path`` is damaged, whether read whole or lazily."""
        for lazy in (False, True):
            with pytest.raises(PprlFileError) as problem:
                _pprl_file.read(path, lazy=lazy)
            assert shows(msg.FILE_DAMAGED, str(problem.value)), lazy

    def test_part_after_the_members(self, tmp_path: Path) -> None:
        """A file with a part after the members that its header describes is damaged."""
        header, parts = _valid(tmp_path)
        self._refused(_framed(tmp_path / "longer.pprl", header, [*parts, b"more"]))

    def test_part_past_the_end(self, tmp_path: Path) -> None:
        """A file whose last part is said to be longer than what is left is damaged.

        Its compressed stream is whole, so the file was not merely cut short.
        """
        header, [part] = _valid(tmp_path)
        data = json.dumps(header).encode("utf-8")
        body = LENGTH.pack(len(data)) + data + LENGTH.pack(len(part) + 1) + part
        first = FIRST_LINE.format(kind="linkage", release="3.0.0").encode("ascii")
        path = tmp_path / "short.pprl"
        path.write_bytes(first + zlib.compress(body))
        self._refused(path)


class TestMemberReading:
    """Reading one member of a file that was read lazily."""

    def _written(self, folder: Path) -> Path:
        """Write a valid linkage file in ``folder``, and return its path."""
        header, parts = _valid(folder)
        return _framed(folder / "linkage.pprl", header, parts)

    def _damaged(self, reading: Callable[[], Iterator[object]]) -> None:
        """Check that ``reading`` finds the file damaged, once read to the end."""
        with pytest.raises(PprlFileError) as problem:
            list(reading())
        assert shows(msg.FILE_DAMAGED, str(problem.value))

    def test_member_not_there(self, tmp_path: Path) -> None:
        """No member that the header leaves out can be read, nor JSON as CSV."""
        pprl_file = _pprl_file.read(self._written(tmp_path), lazy=True)
        self._damaged(lambda: pprl_file.chunks("absent", 1))
        self._damaged(lambda: pprl_file.blocks("absent"))
        bundle, parts = _valid(tmp_path, "bundle")
        path = _framed(tmp_path / "bundle.pprl", bundle, parts)
        self._damaged(lambda: _pprl_file.read(path).chunks(Member.KEY, 1))

    @pytest.mark.parametrize("change", ["rows", "columns"])
    def test_not_as_described(self, tmp_path: Path, change: str) -> None:
        """A CSV member with other rows, or columns in another order, is damaged.

        A lazy read finds this only when it reads the member. A whole read finds it at
        once.
        """
        header, parts = _valid(tmp_path)
        described = header["members"][0]
        if change == "rows":
            described["rows"] += 1
        else:
            described["columns"].reverse()
        path = _framed(tmp_path / "rows.pprl", header, parts)
        pprl_file = _pprl_file.read(path, lazy=True)
        self._damaged(lambda: pprl_file.chunks(Member.LINKAGE, 1))
        with pytest.raises(PprlFileError) as problem:
            _pprl_file.read(path)
        assert shows(msg.FILE_DAMAGED, str(problem.value))

    def test_cut_short_since_read(self, tmp_path: Path) -> None:
        """A file that is cut short after it was read is damaged at the next read."""
        path = self._written(tmp_path)
        pprl_file = _pprl_file.read(path, lazy=True)
        path.write_bytes(path.read_bytes()[:-20])
        self._damaged(lambda: pprl_file.blocks(Member.LINKAGE))
        self._damaged(lambda: pprl_file.chunks(Member.LINKAGE, 1))


class TestHeaderSize:
    """The size that a header is said to have."""

    def _padded(self, folder: Path, size: int) -> Path:
        """Make a file whose valid header is padded with spaces to ``size`` bytes."""
        header, parts = _valid(folder)
        data = json.dumps(header).encode("utf-8")
        return _framed(folder / "padded.pprl", data + b" " * (size - len(data)), parts)

    def test_over_the_limit(self, tmp_path: Path) -> None:
        """A header over the limit is damaged, even if it is otherwise valid."""
        _assert_damaged(self._padded(tmp_path, MAX_HEADER + 1))

    def test_first_line_never_ends(self, tmp_path: Path) -> None:
        """A file whose first line has no end within reach is not a pprl file."""
        path = tmp_path / "endless.pprl"
        path.write_bytes(MAGIC + b"x" * 10_000)
        for reader in _readers(path):
            with pytest.raises(PprlFileError) as problem:
                reader()
            assert shows(msg.NOT_A_PPRL_FILE, str(problem.value))

    def test_at_the_limit(self, tmp_path: Path) -> None:
        """A header exactly at the limit is read."""
        _assert_reads(self._padded(tmp_path, MAX_HEADER))

    def test_most_sites(self, tmp_path: Path) -> None:
        """The merged file of the largest project is read.

        It has the most sites, with the longest names. Each site's tables file came from
        its linkage file, and each linkage file from every site's hash file.
        """

        def source(kind: str, site: str, *inputs: dict) -> dict:
            return {"kind": kind, "id": ID, "site": site, "inputs": list(inputs)}

        sites = [f"{n:0{LONGEST}}" for n in range(MOST_SITES)]
        hashes = [source("hashes", s, source("prepared", s)) for s in sites]
        tables = [source("tables", s, source("linkage", s, *hashes)) for s in sites]
        members = {Member.SEAL: {}, "scores": _pprl_file.Streamed(1, [b"x"])}
        path = tmp_path / "merged.pprl"
        _pprl_file.write(
            path, "merged", members, provenance=provenance(None), inputs=tables
        )
        _assert_reads(path)

    def test_writing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A header is written only if it can be read back.

        One at the limit is written. One over it is refused, and leaves no file.
        """
        path = tmp_path / "bundle.pprl"

        def write() -> None:
            members = {Member.KEY: {"locked": ""}}
            _pprl_file.write(path, "bundle", members, provenance=provenance("site_a"))

        write()
        size = len(json.dumps(_pprl_file.read_header(path)).encode("utf-8"))
        path.unlink()
        monkeypatch.setattr(_pprl_file, "MAX_HEADER", size - 1)
        with pytest.raises(TooLongError):
            write()
        assert list(tmp_path.iterdir()) == []
        monkeypatch.setattr(_pprl_file, "MAX_HEADER", size)
        write()
        _assert_reads(path)

    def test_declared_not_read(self, tmp_path: Path) -> None:
        """A file that says its header is enormous is damaged.

        Nothing is read to fill it.
        """
        path = tmp_path / "huge.pprl"
        first = FIRST_LINE.format(kind="hashes", release="3.0.0").encode("ascii")
        path.write_bytes(first + zlib.compress(LENGTH.pack(2**63)))
        _assert_damaged(path)


class TestJsonMemberSize:
    """The size of a JSON member."""

    def _padded(self, folder: Path, size: int) -> Path:
        """Return a valid bundle's JSON member, padded with spaces to ``size`` bytes."""
        header, (data,) = _valid(folder, "bundle")
        return _framed(folder / "padded.pprl", header, [data.ljust(size)])

    def test_at_the_limit(self, tmp_path: Path) -> None:
        """A JSON member exactly at the limit is read."""
        _assert_reads(self._padded(tmp_path, MAX_JSON))

    def test_over_the_limit(self, tmp_path: Path) -> None:
        """A JSON member over the limit is damaged."""
        _assert_damaged(self._padded(tmp_path, MAX_JSON + 1))

    def test_not_read_into_memory(self, tmp_path: Path) -> None:
        """A small file that expands to a huge JSON member takes little memory."""
        path = self._padded(tmp_path, 2 * MAX_JSON)
        assert path.stat().st_size < MAX_JSON / 100
        tracemalloc.start()
        try:
            _assert_damaged(path)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < MAX_JSON / 2

    def test_writing(self, tmp_path: Path) -> None:
        """A JSON member is written only if it can be read back.

        One at the limit is written. One over it is refused, and leaves no file.
        """
        path = tmp_path / "bundle.pprl"
        room = MAX_JSON - len(json.dumps({"locked": ""}))

        def write(size: int) -> None:
            members = {Member.KEY: {"locked": "0" * size}}
            _pprl_file.write(path, "bundle", members, provenance=provenance("site_a"))

        with pytest.raises(TooLongError):
            write(room + 1)
        assert list(tmp_path.iterdir()) == []
        write(room)
        _assert_reads(path)


CSV_OTHER = {"name": "other", "type": "csv", "rows": 0, "columns": ["a"]}
# Every layout of every kind of file, and every member that each one needs.
LAYOUTS = [
    pytest.param(kind, layout, id=f"{kind}-{n}")
    for kind, described in KINDS.items()
    for n, layout in enumerate(described.layouts)
]
NEEDED = [
    pytest.param(kind, layout, name, id=f"{kind}-{n}-{name}")
    for kind, described in KINDS.items()
    for n, layout in enumerate(described.layouts)
    for name in layout
]
TYPES = ("json", "locked", "csv")
SEAL = {"name": Member.SEAL, "type": "json"}
LOCKED = {"name": "scores", "type": "locked"}


def _csv(name: str, columns: Sequence[str] = ("a",)) -> dict:
    return {"name": name, "type": "csv", "rows": 0, "columns": list(columns)}


def _member(name: str, needed: str | Sequence[str]) -> dict:
    """Describe a member of the type ``needed``, with its columns if it is CSV."""
    if isinstance(needed, str) and needed != "csv":
        return {"name": name, "type": needed}
    return _csv(name) if isinstance(needed, str) else _csv(name, needed or ("a",))


class TestMembersOfEachKind:
    """The members that a file of each kind must have."""

    def _written(self, folder: Path, kind: str, members: list) -> Path:
        """Write a file of ``kind`` whose header describes ``members``.

        Each member is as small as its type allows.
        """
        header, _parts = _valid(folder)
        header |= {"kind": kind, "members": members}
        if not KINDS[kind].in_bundle_set:
            header["bundle_set"] = None
        parts = [
            ",".join(m["columns"]).encode() + b"\n" if m["type"] == "csv" else b"{}"
            for m in members
        ]
        return _framed(folder / "file.pprl", header, parts)

    def test_locked_described_by_name(self, tmp_path: Path) -> None:
        """A locked member's description gives no rows or columns."""
        locked = LOCKED | {"rows": 0}
        _assert_damaged(self._written(tmp_path, "merged", [SEAL, locked]))

    def test_locked_never_loaded(self, tmp_path: Path) -> None:
        """Reading a merged dataset file loads only its seal.

        Its locked members are read only as bytes, a block at a time.
        """
        path = self._written(tmp_path, "merged", [SEAL, LOCKED])
        _assert_reads(path)
        pprl_file = _pprl_file.read(path)
        assert list(pprl_file.members) == [Member.SEAL]
        assert list(pprl_file.blocks(LOCKED["name"], 1)) == [b"{", b"}"]

    @pytest.mark.parametrize(("kind", "layout"), LAYOUTS)
    def test_other_members(self, tmp_path: Path, kind: str, layout: dict) -> None:
        """A file may have other members, all of one type.

        They are locked if the file has a seal, and otherwise CSV.
        """
        needed = [_member(name, kept) for name, kept in layout.items()]
        _assert_reads(self._written(tmp_path, kind, needed))
        allowed = "locked" if Member.SEAL in layout else "csv"
        for kept in TYPES:
            path = self._written(tmp_path, kind, [*needed, _member("other", kept)])
            (_assert_reads if kept == allowed else _assert_damaged)(path)

    @pytest.mark.parametrize(("kind", "layout", "name"), NEEDED)
    def test_needed_member(
        self, tmp_path: Path, kind: str, layout: dict, name: str
    ) -> None:
        """A file is damaged if a member that it needs is missing, or of another type.

        A file with no members at all is also damaged.
        """
        others = [_member(n, kept) for n, kept in layout.items() if n != name]
        _assert_damaged(self._written(tmp_path, kind, others))
        kept = layout[name] if isinstance(layout[name], str) else "csv"
        for other in TYPES:
            if other != kept:
                members = [*others, _member(name, other)]
                _assert_damaged(self._written(tmp_path, kind, members))

    @pytest.mark.parametrize(
        ("kind", "name", "columns"),
        [
            ("hashes", Member.HASHES, ["study_id", "other"]),
            ("linkage", Member.LINKAGE, ["group_id", "other"]),
        ],
    )
    def test_without_its_columns(
        self, tmp_path: Path, kind: str, name: str, columns: list[str]
    ) -> None:
        """A member without the columns that commands read is damaged."""
        _assert_damaged(self._written(tmp_path, kind, [_csv(name, columns)]))

    @pytest.mark.parametrize("odd", ["", "\x1b[2J", "\x07", "\n", "\u202e"])
    @pytest.mark.parametrize("where", ["name", "column"])
    def test_names_that_control_the_terminal(
        self, tmp_path: Path, where: str, odd: str
    ) -> None:
        """A member's name or column that could change what is shown is damage."""
        needed = [_member(name, ()) for name in (Member.STUDY_IDS, Member.NOT_HASHED)]
        added = _member("more" + odd if where == "name" else "more", ())
        added["columns"] = ["a" + odd if where == "column" else "a"]
        path = self._written(tmp_path, "prepared", [*needed, added])
        if odd:
            _assert_damaged(path)
        else:
            _assert_reads(path)

    def test_link_says_damaged(self, tmp_path: Path) -> None:
        """Pprl link says that a hash file without its hashes is damaged.

        It does not fail with an unexpected error.
        """
        make_workspace(tmp_path, role="link")
        for site in SITES:
            header, _parts = _valid(tmp_path)
            header |= {
                "kind": "hashes",
                "site": site,
                "members": [CSV_OTHER],
                **provenance(site),
            }
            _framed(tmp_path / f"{site}.hashes.pprl", header, [b"a\n"])
        rc, output = run_in(tmp_path, ["link"])
        assert rc == 1, output
        assert shows(msg.FILE_DAMAGED, output), output
        assert not shows(msg.UNEXPECTED, output), output

    def test_pack_says_damaged(self, tmp_path: Path) -> None:
        """Pprl pack says that a prepared file without its study ids is damaged.

        It does not fail with an unexpected error.
        """
        _site_workspace(tmp_path, "site_a")
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        path = tmp_path / "site_a.prepared.pprl"
        prepared = _pprl_file.read(path)
        members = dict(prepared.members)
        del members[Member.STUDY_IDS]
        write_again(path, members, prepared.header)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 1, output
        assert shows(msg.FILE_DAMAGED, output), output
        assert not shows(msg.UNEXPECTED, output), output


class TestDecompression:
    """Reading a payload, however much it expands."""

    def _payload(self, data: bytes) -> _Payload:
        return _pprl_file._Payload(io.BytesIO(zlib.compress(data)))

    def test_small_file_of_much_data(self, tmp_path: Path) -> None:
        """A small file that expands to far more is read one block at a time.

        So it takes little memory to refuse it.
        """
        expanded = 64 * BLOCK
        path = tmp_path / "expands.pprl"
        first = FIRST_LINE.format(kind="hashes", release="3.0.0").encode("ascii")
        body = LENGTH.pack(10) + bytes(expanded)
        path.write_bytes(first + zlib.compress(body))
        tracemalloc.start()
        try:
            with pytest.raises(PprlFileError):
                _pprl_file.read_header(path)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < expanded / 4

    @pytest.mark.parametrize(
        "data",
        [
            bytes(3 * BLOCK),
            os.urandom(3 * BLOCK + 17),
            bytes(BLOCK) + os.urandom(BLOCK) + bytes(BLOCK + 1),
        ],
        ids=["exact blocks of one byte", "random", "both"],
    )
    @pytest.mark.parametrize("step", [1000, BLOCK, 3 * BLOCK + 1])
    def test_reads_all(self, data: bytes, step: int) -> None:
        """A payload reads back as what was compressed, and then ends.

        This is so however much it expands, and for reads of any size.
        """
        payload = self._payload(data)
        read = bytearray()
        while len(read) < len(data):
            read += payload.read(min(step, len(data) - len(read)))
        assert read == data
        assert payload.at_end()

    def test_cut_short(self) -> None:
        """A payload that stops before its stream ends raises EOFError."""
        compressed = zlib.compress(os.urandom(2 * BLOCK))
        payload = _pprl_file._Payload(io.BytesIO(compressed[:-100]))
        with pytest.raises(EOFError):
            payload.read(2 * BLOCK)


def _depth(inputs: list) -> int:
    """Return how many levels deep a file's ``inputs`` are."""
    return max((1 + _depth(entry["inputs"]) for entry in inputs), default=0)


def _site_workspace(folder: Path, site: str) -> None:
    """Make ``site``'s workspace ``folder``, with its patients and tables."""
    make_workspace(folder, site=site, tables=SITE_TABLES)
    write_text(
        folder / "patients.csv",
        "person_id,name,city,state,zip,dob\n"
        + "".join(f"{i},Pat {i},Boston,MA,02101,1990-01-0{i}\n" for i in range(1, 6)),
    )
    write_text(
        folder / "tables" / "scores.csv",
        "person_id,score\n" + "".join(f"{i},{i}\n" for i in range(1, 6)),
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Return every pprl file that a project's roles write, as the commands write it.

    Keep a copy of each file that a later command deletes.
    """
    root = tmp_path_factory.mktemp("project")
    kept = root / "kept"
    kept.mkdir()
    coordinator_workspace(root / "coordinator")
    invited = root / "invited"
    invited.mkdir()
    write_yaml(invited / "project.yml", PROJECT_SETTINGS)
    rc, output = run_in(invited, ["invite"])
    assert rc == 0, output
    linker = root / "link"
    make_workspace(linker, role="link")
    merger = root / "merge"
    make_workspace(merger, role="merge")
    for site in SITES:
        folder = root / site
        _site_workspace(folder, site)
        rc, output = run_in(folder, ["hash"])
        assert rc == 0, output
        shutil.copy(folder / "outbox" / "link" / f"{site}.hashes.pprl", linker)
    rc, output = run_in(linker, ["link"])
    assert rc == 0, output
    for site in SITES:
        folder = root / site
        shutil.copy(linker / "outbox" / site / f"{site}.linkage.pprl", folder)
        for name in (f"{site}.prepared.pprl", f"outbox/link/{site}.hashes.pprl"):
            shutil.copy(folder / name, kept)
        rc, output = run_in(folder, ["pack"])
        assert rc == 0, output
        shutil.copy(folder / "outbox" / "merge" / f"{site}.tables.pprl", merger)
    rc, output = run_in(merger, ["merge"])
    assert rc == 0, output
    return sorted(root.rglob("*.pprl"))


# One worker runs these, so that it writes the project's files once.
@pytest.mark.xdist_group("round_trip")
class TestRoundTrip:
    """A pprl file reads back as it was written."""

    def test_every_kind(self, written: list[Path]) -> None:
        """Every kind of file that pprl writes reads back.

        Its first line says in plain text its kind, and the release that wrote it.
        """
        kinds = set()
        for path in written:
            _assert_reads(path)
            header = _pprl_file.read_header(path)
            kinds.add(header["kind"])
            first = path.read_bytes().partition(b"\n")[0].decode("ascii") + "\n"
            assert first == FIRST_LINE.format(
                kind=header["kind"], release=header["release"]
            )
        assert kinds == set(KINDS) == set(msg.FILE_KINDS)

    def test_lineage_within_the_limit(self, written: list[Path]) -> None:
        """The longest real chain of files is within the limit for ``inputs``.

        It is prepared, hashes, linkage, tables and merged. So the merged dataset file's
        ``inputs`` are 4 deep.
        """
        depths = [_depth(_pprl_file.read_header(p)["inputs"]) for p in written]
        assert max(depths) == 4 < MAX_LINEAGE
