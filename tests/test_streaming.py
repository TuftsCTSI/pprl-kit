"""Test files that are too large for memory.

CSV files are read in chunks, pprl files are written and read one member at a time, and
hash and pack work in buckets on disk. Each gives the same result as a file that is read
or written all at once, with the same messages in the same order.
"""

import errno
from typing import TYPE_CHECKING, Never

import pandas as pd
import pytest

from pprl_kit import _messages as msg
from pprl_kit import _pack, _pprl_file, _select
from pprl_kit._io import (
    FileProblemsError,
    csv_chunks,
    for_appending,
    read_csv_frame,
    write_text,
)
from pprl_kit._messages import Label
from pprl_kit._shared import Member, present
from pprl_kit._working import working_files
from tests.helpers.bundles import write_bundle
from tests.helpers.files import packed_tables, person_keyed, write_again, write_linkage
from tests.helpers.logs import log_facts
from tests.helpers.output import said, shows
from tests.helpers.project import SITE_TABLES, provenance
from tests.helpers.workspaces import files_in, make_workspace, run_in

if TYPE_CHECKING:
    from pathlib import Path


def _chunks(path: Path, rows: int) -> list[pd.DataFrame]:
    """Return every chunk of a CSV file, as csv_chunks reads it."""
    return list(csv_chunks(path, chunk_rows=rows))


def _problem(path: Path, rows: int | None = None) -> str:
    """Return the message raised when a CSV file is read, whole or in chunks."""
    with pytest.raises(ValueError) as raised:  # noqa: PT011 (the caller checks the message)
        _chunks(path, rows) if rows else read_csv_frame(path)
    return str(raised.value)


class TestCsvChunks:
    """How a CSV file is read in chunks."""

    def test_same_as_whole(self, tmp_path: Path) -> None:
        """Read in chunks, a file gives the same rows, in order, as read whole.

        Each row has its position as its index.
        """
        path = tmp_path / "t.csv"
        rows = "".join(f'{i},"v, {i}",\n' for i in range(23))
        write_text(path, "﻿id,value,empty\r\n" + rows + "\n\n")
        whole = read_csv_frame(path)
        chunks = _chunks(path, 5)
        assert [len(c) for c in chunks] == [5, 5, 5, 5, 3]
        pd.testing.assert_frame_equal(pd.concat(chunks), whole)
        assert list(whole.index) == list(range(23))

    def test_header_only(self, tmp_path: Path) -> None:
        """A file with only its header gives one chunk, with no rows."""
        path = tmp_path / "t.csv"
        write_text(path, "id,value\n")
        [chunk] = _chunks(path, 5)
        assert list(chunk.columns) == ["id", "value"]
        assert len(chunk) == 0

    def test_problems_after_the_chunks(self, tmp_path: Path) -> None:
        """A ragged row is reported once every row is read, as when read whole.

        Rows without a value for each column are counted, and the first ones are listed.
        """
        path = tmp_path / "t.csv"
        rows = "".join("1,2\n" if i % 2 else "1\n" for i in range(60))
        write_text(path, "a,b\n" + rows)
        message = _problem(path, rows=7)
        assert message == _problem(path)
        assert (
            msg.RAGGED_ROWS(
                name="t.csv", count=30, columns=2, rows=list(range(2, 62, 2))
            )
            == message
        )
        assert "and 10 more" in message

    def test_blank_rows(self, tmp_path: Path) -> None:
        """Blank rows at the end are allowed, but one before another row is reported.

        It is reported together with a row that lacks a value for a column.
        """
        path = tmp_path / "t.csv"
        write_text(path, "a,b\n1,2\n\n\n")
        assert len(read_csv_frame(path)) == 1
        write_text(path, "a,b\n1\n\n1,2\n", replace=True)
        assert _problem(path, rows=1) == "\n".join(
            [
                msg.BLANK_ROWS(name="t.csv", rows=[3]),
                msg.RAGGED_ROWS(name="t.csv", count=1, columns=2, rows=[2]),
            ]
        )

    @pytest.mark.parametrize(
        ("text", "problem"),
        [
            (b"a,b\x00\n1,2\n", msg.FILE_NOT_UTF8(name="t.csv")),
            (b"\na,b\n1,2\n", msg.BLANK_ROWS(name="t.csv", rows=[1])),
            (b'"a,b\n', msg.FILE_MALFORMED(name="t.csv", line=1)),
        ],
        ids=["not text", "blank header", "malformed header"],
    )
    def test_header_problem(self, tmp_path: Path, text: bytes, problem: str) -> None:
        """If a file has no header to read its rows by, only that is reported."""
        path = tmp_path / "t.csv"
        path.write_bytes(text)
        assert _problem(path, rows=1) == problem

    def test_cut_short(self, tmp_path: Path) -> None:
        """A file that ends partway through a character is not UTF-8.

        Its rows are still read, with the bytes that are left written as escapes.
        """
        path = tmp_path / "t.csv"
        path.write_bytes(b"a,b\n1,Jos\xc3")
        chunks = csv_chunks(path, chunk_rows=5)
        [read] = [next(chunks)]
        with pytest.raises(FileProblemsError) as raised:
            next(chunks)
        assert read.to_numpy().tolist() == [["1", "Jos\\xc3"]]
        assert raised.value.problems == [msg.FILE_NOT_UTF8(name="t.csv")]

    def test_line_break_in_value(self, tmp_path: Path) -> None:
        """A value may have a line break, which is kept exactly as it is written."""
        path = tmp_path / "t.csv"
        path.write_bytes(b'a,b\r\n1,"x\r\ny"\r\n2,"x\ny"\r\n')
        [chunk] = _chunks(path, 5)
        assert list(chunk["b"]) == ["x\r\ny", "x\ny"]

    def test_bytes_told(self, tmp_path: Path) -> None:
        """Each chunk tells how many more bytes of the file were read.

        Together, they tell the file's size.
        """
        path = tmp_path / "t.csv"
        write_text(path, "id\n" + "".join(f"{i}\n" for i in range(200_000)))
        told = []
        chunks = list(csv_chunks(path, chunk_rows=50_000, on_read=told.append))
        assert len(chunks) == len(told) > 1
        assert all(size >= 0 for size in told), told
        assert sum(told) == path.stat().st_size

    def test_every_problem(self, tmp_path: Path) -> None:
        """Every problem with a file is raised together, after its readable rows.

        The rows keep their positions, and their values as written. A byte that is not
        UTF-8 is written as an escape.
        """
        path = tmp_path / "t.csv"
        text = 'id, name,name,,dob\n1,José,x,,a\n\n2,short\n3,Al,y,,b\n"4,open\n'
        path.write_bytes(text.encode("cp1252"))
        chunks = csv_chunks(path, chunk_rows=1)
        read = [next(chunks) for _ in range(3)]  # The last one is empty.
        with pytest.raises(FileProblemsError) as raised:
            next(chunks)
        rows = pd.concat(read)
        assert list(rows.columns) == ["id", "name", "dob"]
        assert rows.to_numpy().tolist() == [["1", "Jos\\xe9", "a"], ["3", "Al", "b"]]
        assert list(rows.index) == [0, 3]
        expected = (
            msg.FILE_NOT_UTF8,
            msg.UNNAMED_COLUMNS,
            msg.SPACED_COLUMNS,
            msg.DUPLICATE_COLUMNS,
            msg.FILE_MALFORMED,
            msg.BLANK_ROWS,
            msg.RAGGED_ROWS,
        )
        assert len(raised.value.problems) == len(expected), raised.value.problems
        for message, problem in zip(expected, raised.value.problems, strict=True):
            assert shows(message, problem), problem
        assert str(raised.value) == _problem(path)


def _written(path: Path, members: dict) -> None:
    """Write a prepared file at ``path`` with ``members``, and those that it needs."""
    needed = {
        Member.STUDY_IDS: pd.DataFrame({"person_id": ["1"], "study_id": ["1"]}),
        Member.NOT_HASHED: pd.DataFrame({"person_id": [], "group_id": []}, dtype=str),
    }
    _pprl_file.write(
        path, "prepared", needed | members, provenance=provenance("site_a")
    )


class TestPprlFileStreaming:
    """How a pprl file is written and read one member at a time."""

    def test_spooled_member(self, tmp_path: Path) -> None:
        """A member is the same if it is written from a working file or from memory."""
        df = pd.DataFrame({"study_id": ["2", "1"], "note": ["a, b", ""]})
        _written(tmp_path / "a.pprl", {"t": df})
        with working_files(tmp_path) as working:
            file = working.new()
            file.write(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
            spooled = _pprl_file.Spooled(file, 2, list(df.columns))
            _written(tmp_path / "b.pprl", {"t": spooled})
        a, b = (_pprl_file.read(tmp_path / n) for n in ("a.pprl", "b.pprl"))
        pd.testing.assert_frame_equal(a.members["t"], b.members["t"])

    def test_lazy_chunks(self, tmp_path: Path) -> None:
        """Read lazily, a file has none of its CSV members loaded.

        Chunks give a CSV member's rows, in order.
        """
        tables = {
            "first": pd.DataFrame({"x": [str(i) for i in range(10)]}),
            "second": pd.DataFrame({"y": [str(i) for i in range(25)]}),
            "empty": pd.DataFrame({"z": []}, dtype=str),
        }
        _written(tmp_path / "t.pprl", tables)
        lazy = _pprl_file.read(tmp_path / "t.pprl", lazy=True)
        assert not lazy.members
        chunks = list(lazy.chunks("second", 10))
        assert [len(c) for c in chunks] == [10, 10, 5]
        assert pd.concat(chunks)["y"].tolist() == tables["second"]["y"].tolist()
        [empty] = list(lazy.chunks("empty", 10))
        assert list(empty.columns) == ["z"]
        assert len(empty) == 0

    def test_damage_found(self, tmp_path: Path) -> None:
        """A file that is cut short is damaged, whether it is read whole or lazily."""
        _written(tmp_path / "t.pprl", {"t": pd.DataFrame({"x": ["1"] * 1000})})
        data = (tmp_path / "t.pprl").read_bytes()
        (tmp_path / "t.pprl").write_bytes(data[:-20])
        for lazy in (False, True):
            with pytest.raises(_pprl_file.PprlFileError) as raised:
                _pprl_file.read(tmp_path / "t.pprl", lazy=lazy)
            assert "damaged" in str(raised.value)


def _site_with_tables(
    folder: Path, patients: int = 300, rows_each: int = 4, *, prepared: bool = True
) -> None:
    """Make a site's workspace with a table of ``rows_each`` rows for each patient.

    The rows are in an order of their own, with a few for patients who are not in the
    patient file. Each row's key is its patient and score. If ``prepared``, the site's
    patients are hashed too, and its linkage file is written.
    """
    make_workspace(folder)
    keyed = SITE_TABLES["scores"] | {"primary_key": ["person_id", "score"]}
    write_bundle(folder, tables={"scores": keyed})
    lines = "".join(
        f"p{i},Pat {i},Boston,MA,02101,1990-01-{1 + i % 28:02d}\n"
        for i in range(patients)
    )
    write_text(folder / "patients.csv", "person_id,name,city,state,zip,dob\n" + lines)
    rows = [f"p{(i * 7) % patients},{i}\n" for i in range(patients * rows_each)] + [
        "unknown,1\n",
        "p-x,2\n",
    ]
    write_text(folder / "tables" / "scores.csv", "person_id,score\n" + "".join(rows))
    if prepared:
        rc, output = run_in(folder, ["hash"])
        assert rc == 0, output
        write_linkage(folder)


class TestSelectInBuckets:
    """How pprl hash selects the tables' rows in buckets on disk."""

    def test_same_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Many small buckets give the same tables as one bucket.

        The found_in rule looks in the other table's bucket for the same patients. No
        working file is left.
        """
        make_workspace(tmp_path)
        people = [f"p{i},{'F' if i % 3 else ''}\n" for i in range(200)]
        years = [f"p{i % 250},{2020 + i % 7}\n" for i in range(1000)]
        write_text(
            tmp_path / "tables" / "people.csv", "person_id,sex\n" + "".join(people)
        )
        write_text(
            tmp_path / "tables" / "years.csv", "person_id,year\n" + "".join(years)
        )
        write_text(
            tmp_path / "patients.csv",
            "person_id,name,city,state,zip,dob\n"
            + "".join(f"p{i},Pat {i},Boston,MA,02101,\n" for i in range(250)),
        )
        write_bundle(
            tmp_path,
            tables={
                "people": {
                    "columns": ["person_id", "sex"],
                    "primary_key": ["person_id"],
                    "keep": [{"found_in": {"table": "years", "on": ["person_id"]}}],
                    "partitions": {},
                    "compared": [],
                },
                "years": {
                    "columns": ["person_id", "year"],
                    "primary_key": ["person_id", "year"],
                    "keep": [{"one_of": {"year": ["2023", "2024", "2025"]}}],
                    "partitions": {},
                    "compared": [],
                },
            },
        )
        prepared_file = tmp_path / "site_a.prepared.pprl"
        hash_file = tmp_path / "outbox" / "link" / "site_a.hashes.pprl"
        selected = {}
        for buckets, size in (("one", 1024**3), ("many", 200)):
            monkeypatch.setattr(_select, "BUCKET_BYTES", size)
            rc, output = run_in(tmp_path, ["hash"])
            assert rc == 0, output
            selected[buckets] = {
                name: df.sort_values(list(df.columns), ignore_index=True)
                for name, df in _pprl_file.read(prepared_file).members.items()
            }
            hash_file.unlink()  # Ready for the next run, which replaces the rest
            assert not [n for n in files_in(tmp_path) if ".tmp." in n]
        for name in ("people", "years"):
            pd.testing.assert_frame_equal(selected["one"][name], selected["many"][name])
        years = selected["many"]["years"]
        assert set(years["year"]) == {"2023", "2024", "2025"}
        people = selected["many"]["people"]
        assert set(people["person_id"]) == set(years["person_id"]) & {
            f"p{i}" for i in range(200)
        }, "Only the people with a row of the study's years"
        assert set(selected["many"][Member.STUDY_IDS]["person_id"]) == set(
            years["person_id"]
        ), "A study_id for each of the study's patients, and no one else"

    def test_problem_writes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A table problem that is found after the first chunks still stops pprl hash.

        Nothing is written, and no working file is left.
        """
        _site_with_tables(tmp_path, prepared=False)
        with for_appending(tmp_path / "tables" / "scores.csv") as fh:
            fh.write("p1\n")  # A row without its score, at the end
        monkeypatch.setattr(_select, "BUCKET_BYTES", 200)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, output
        assert shows(msg.RAGGED_ROWS, output), output
        assert not (tmp_path / "site_a.prepared.pprl").exists()
        assert not (tmp_path / "outbox" / "link" / "site_a.hashes.pprl").exists()
        assert not [n for n in files_in(tmp_path) if ".tmp." in n]


class TestLongValues:
    """Values that are longer than the csv module reads by default."""

    def test_hashed_and_packed(self, tmp_path: Path) -> None:
        """A long value in a column that the project uses is packed unchanged.

        The note has commas and line breaks, and more than the 131,072 characters that
        the csv module reads by default.
        """
        note = "A long note, on\nmany lines. " * 20_000
        assert len(note) > 131_072
        make_workspace(tmp_path)
        table = SITE_TABLES["scores"] | {"columns": ["person_id", "score", "note"]}
        write_bundle(tmp_path, tables={"scores": table})
        write_text(
            tmp_path / "patients.csv",
            "person_id,name,city,state,zip,dob\n"
            "p1,Pat Example,Boston,MA,02101,1990-01-02\n",
        )
        write_text(
            tmp_path / "tables" / "scores.csv",
            f'person_id,score,note\np1,5,"{note}"\n',
        )
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        write_linkage(tmp_path)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 0, output
        packed = packed_tables(tmp_path / "outbox" / "merge" / "site_a.tables.pprl")
        assert packed["scores"]["note"].tolist() == [note]


class TestPackInBuckets:
    """How pack works in buckets on disk."""

    def test_same_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Many small buckets give the same table and counts as one bucket.

        Rows are in person key order. Rows with the same person key are in order of
        their values as text, and not in the order that pprl hash kept them in. No
        working file is left.
        """
        _site_with_tables(tmp_path)
        # Keep pack's inputs, to pack them again.
        monkeypatch.setattr(_pack, "delete_spent", lambda *_args: None)
        packed_file = tmp_path / "outbox" / "merge" / "site_a.tables.pprl"
        packed, counts = {}, {}
        for buckets, size, chunk_rows in (
            ("one", 10**9, _pack.CHUNK_ROWS),
            ("many", 20, 7),
        ):
            monkeypatch.setattr(_pack, "BUCKET_ROWS", size)
            monkeypatch.setattr(_pack, "CHUNK_ROWS", chunk_rows)
            rc, output = run_in(tmp_path, ["pack"])
            assert rc == 0, output
            packed[buckets] = packed_tables(packed_file)["scores"]
            counts[buckets] = present(log_facts(tmp_path)[-1])["packed"]
            packed_file.unlink()  # Ready for the next run, of the same file
            assert not [n for n in files_in(tmp_path) if ".tmp." in n]
        pd.testing.assert_frame_equal(packed["one"], packed["many"])
        assert counts["one"] == counts["many"], counts
        assert packed["many"]["person_key"].is_monotonic_increasing
        assert len(packed["many"]) == 1202, "With the patients not in the file"
        scores = packed["many"].groupby("person_key", sort=False)["score"]
        assert all(s.is_monotonic_increasing for _, s in scores), (
            "Each person's rows in order of their values as text"
        )
        # Pprl hash keeps scores in numeric order. For some people this differs from
        # text order (5 before 305), so this data tells the two apart.
        assert not all(s.astype(int).is_monotonic_increasing for _, s in scores)

    def test_order_reveals_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The merge agent cannot learn the order of the export or its study_ids."""
        _site_with_tables(tmp_path, patients=20)
        # Keep pack's inputs, to pack them again.
        monkeypatch.setattr(_pack, "delete_spent", lambda *_args: None)
        path = tmp_path / "site_a.prepared.pprl"
        prepared = _pprl_file.read(path)
        packed_file = tmp_path / "outbox" / "merge" / "site_a.tables.pprl"
        packed = []
        for step in (1, -1):
            members = {name: rows[::step] for name, rows in prepared.members.items()}
            write_again(path, members, prepared.header)
            rc, output = run_in(tmp_path, ["pack"])
            assert rc == 0, output
            packed.append(packed_tables(packed_file)["scores"])
            packed_file.unlink()  # Ready for the next run, of the same file
        forward, backward = packed
        pd.testing.assert_frame_equal(forward, backward)

    def test_problem_writes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows that break a rule, in the first and last buckets, stop pack.

        Each is counted. Nothing is written, and no working file is left.
        """
        _site_with_tables(tmp_path)
        study_ids = _pprl_file.read(tmp_path / "site_a.prepared.pprl").members[
            Member.STUDY_IDS
        ]
        keyed = person_keyed(
            study_ids, _pprl_file.read(tmp_path / "site_a.linkage.pprl")
        )
        scores = read_csv_frame(tmp_path / "tables" / "scores.csv")
        broken = {
            scores.loc[scores["person_id"] == person, "score"].iloc[-1]
            for person in keyed.sort_values("person_key")["person_id"].iloc[[0, -1]]
        }
        allowed = sorted(set(scores["score"]) - broken)
        keyed = SITE_TABLES["scores"] | {
            "primary_key": ["person_id", "score"],
            "keep": [{"one_of": {"score": allowed}}],
        }
        # The rules change after pprl hash ran, so pack is the first to apply them.
        write_bundle(tmp_path, tables={"scores": keyed})
        monkeypatch.setattr(_pack, "BUCKET_ROWS", 20)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 1, output
        assert shows(said(msg.PACK_NOT_SELECTED, count="2 rows"), output), output
        assert not (tmp_path / "outbox" / "merge" / "site_a.tables.pprl").exists()
        assert not [n for n in files_in(tmp_path) if ".tmp." in n]

    def test_unknown_counted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows for patients with no person key stop pack, and each is counted.

        There can be such rows only if the prepared file was changed. Here they are in
        the first and the last chunk of rows.
        """
        _site_with_tables(tmp_path)
        path = tmp_path / "site_a.prepared.pprl"
        prepared = _pprl_file.read(path)
        members = dict(prepared.members)
        nobody = pd.DataFrame({"person_id": ["nobody"], "score": ["1"]})
        members["scores"] = pd.concat(
            [nobody, members["scores"], nobody], ignore_index=True
        )
        write_again(path, members, prepared.header)
        monkeypatch.setattr(_pack, "BUCKET_ROWS", 20)
        monkeypatch.setattr(_pack, "CHUNK_ROWS", 7)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 1, output
        assert shows(said(msg.PACK_UNKNOWN_PATIENTS, count="2 rows"), output), output
        counted = f"{Label.PREPARED_FILE}: 2 rows of the tables"
        assert shows(counted, output), output


class TestDiskFull:
    """A drive that fills up."""

    def test_message(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A full drive is reported as such, with a fix that the user can follow.

        Nothing is written.
        """
        _site_with_tables(tmp_path)

        def full(*_args: object, **_kwargs: object) -> Never:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr("pprl_kit._pprl_file.zlib.compressobj", full)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 1, output
        assert shows(msg.DISK_FULL, output), output
        assert not (tmp_path / "outbox" / "merge" / "site_a.tables.pprl").exists()
