"""Test merge: how it chooses values, and what it reads, writes and reports."""

import datetime as dt
import hashlib
import random
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd
import pytest

from pprl_kit import _locking, _log, _merge, _pprl_file, _project, _rules
from pprl_kit import _messages as msg
from pprl_kit._coordinator_files import bundle_name
from pprl_kit._io import read_csv_frame, read_text
from pprl_kit._merge import (
    BY_SITES,
    ColumnCounts,
    PartCounts,
    inconsistency,
    merge_table,
)
from pprl_kit._merge_rules import LARGEST_NUMBER
from pprl_kit._names import TABLE, is_name
from pprl_kit._pprl_file import PprlFileError, file_name
from pprl_kit._shared import (
    GROUP_COLUMN,
    PERSON_KEY,
    SITE_COLUMN,
    STUDY_ID,
    Member,
    Role,
)
from tests import merge_reference
from tests.helpers.bundles import recipient_bundle, write_bundle_file
from tests.helpers.files import rewrite_header, write_locked_tables
from tests.helpers.keys import (
    merge_key,
    other_public_key,
    recipient_key_pair,
    unusable_public_key,
    write_owner_key_pair,
)
from tests.helpers.output import Said, said, shows, strip_ansi
from tests.helpers.project import SITES, key_provenance, provenance
from tests.helpers.workspaces import files_in
from tests.helpers.writes import written

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pprl_kit._wording import Message


class MergeCase:
    """A merge to run in ``folder``, built up one step at a time.

    1. ``link`` adds the records that link joined.
    2. ``table`` adds a site's table, with study_ids.
    3. ``run`` merges with the merge rules.
    4. ``output`` returns what merge wrote.

    By default, the sites are site_a and site_b, in that order.

    When the merge runs, each site gets a tables file as pprl pack writes it, with
    person keys in place of study_ids, even if it has no tables. All of them come from
    one run of link. The folder also has the merge agent's key pair and bundle, and
    keys/ has the recipient's key pair. A file that already exists is kept.
    """

    def __init__(self, folder: Path, sites: Iterable[str] = SITES) -> None:
        self.folder = Path(folder)
        self.sites = list(sites)
        self.linked = []
        self.tables = {site: {} for site in self.sites}
        self.hashes = {site: str(uuid.uuid4()) for site in self.sites}

    def link(self, *records: tuple[str, str, str]) -> MergeCase:
        """Add the records that link joined, each as (group_id, site, study_id)."""
        self.linked += records
        return self

    def table(
        self,
        name: str,
        site: str,
        rows: pd.DataFrame | None = None,
        /,
        **columns: object,
    ) -> MergeCase:
        """Add the table ``name`` for the site ``site``.

        ``rows`` is a DataFrame. Or give each column's values as a list, or as a single
        value for a table with one row.
        """
        if rows is None:
            lists = [isinstance(v, list) for v in columns.values()]
            rows = pd.DataFrame(columns, index=None if any(lists) else [0])
        self.tables[site][name] = rows.astype(str)
        return self

    def person_key(self, site: str, study_id: str) -> str:
        """Return the person key that pack would give ``site``'s ``study_id``.

        Linked records have their group's key, and every other record has a key of its
        own.
        """
        groups = {(s, i): group for group, s, i in self.linked}
        found = (site, study_id) in groups
        named = f"group {groups[site, study_id]}" if found else f"{site} {study_id}"
        return hashlib.sha256(named.encode()).hexdigest()

    def lineage(self, site: str, hashes: dict | None = None) -> dict:
        """Describe ``site``'s linkage file, as a tables file's input records it.

        It was linked from every site's hash file. ``hashes`` replaces the ids of those.
        """
        return {
            "kind": "linkage",
            "id": str(uuid.uuid4()),
            "site": site,
            "inputs": [
                {"kind": "hashes", "id": found, "site": other, "inputs": []}
                for other, found in (hashes or self.hashes).items()
            ],
        }

    def keyed(self, site: str, rows: pd.DataFrame) -> pd.DataFrame:
        """Return ``site``'s ``rows`` with each study_id replaced by its person key."""
        if STUDY_ID not in rows:
            return rows
        keys = [self.person_key(site, study_id) for study_id in rows[STUDY_ID]]
        return rows.assign(**{STUDY_ID: keys}).rename(columns={STUDY_ID: PERSON_KEY})

    def run(
        self,
        tables: dict,
        *,
        sites: list[str] | None = None,
        output: str = "output",
        bundle: str = bundle_name("merge"),
        private_key: str = file_name("private_key", "merge"),
    ) -> int:
        """Merge with the rules in ``tables``, and return the exit code.

        The recipient's merged dataset file goes in the folder ``output``.
        ``private_key`` and ``bundle`` are the names of the merge agent's files.
        """
        for site, members in self.tables.items():
            tables_file = self.folder / file_name("tables", site)
            if not tables_file.exists():
                keyed = {name: self.keyed(site, rows) for name, rows in members.items()}
                write_locked_tables(
                    tables_file,
                    keyed,
                    provenance=provenance(site),
                    inputs=[self.lineage(site)],
                )
        if not (self.folder / file_name("private_key", "merge")).exists():
            write_owner_key_pair(self.folder, "merge")
        own_bundle = self.folder / bundle_name("merge")
        if not own_bundle.exists():
            public = recipient_key_pair(self.folder / "keys")
            write_bundle_file(own_bundle, "merge", merge_key(public))
        return _merge.merge(
            sites=self.sites if sites is None else sites,
            id_column="person_id",
            tables=tables,
            bundle=bundle,
            output=f"{output}/{file_name('merged')}",
            private_key=private_key,
            provenance=provenance(),
            folder=self.folder,
        )

    def unlocked(self, output: str = "output") -> Path:
        """Return the folder of the tables that the recipient gets from ``output``."""
        folder = self.folder / output / "unlocked"
        if not folder.exists():
            private = file_name("private_key", "recipient")
            _locking.unlock_merged(
                _pprl_file.read(self.folder / output / file_name("merged")),
                _pprl_file.read(self.folder / "keys" / private),
                recipient_bundle(),
                folder,
            )
        return folder

    def output(self, name: str, output: str = "output") -> pd.DataFrame:
        """Read the merged table ``name`` that the recipient receives."""
        return read_csv_frame(self.unlocked(output) / f"{name}.csv")


def ranked(strategy: str, column: str) -> dict:
    """Make a column rule with one strategy, which compares ``column``."""
    return {"prefer": [{strategy: column}]}


def first_of(column: str, *values: str) -> dict:
    """Make a strategy that prefers the value of ``column`` that is listed first."""
    return {"first_of": {column: list(values)}}


def not_one_of(column: str, *values: object) -> dict:
    """Make a ``prefer`` item that ranks ``values`` of ``column`` last."""
    return {"not_one_of": {column: list(values)}}


def by_person(columns: dict, *key: str) -> dict:
    """Make a table's rules, with each column's rule.

    The primary key is person_id, and then ``key``.
    """
    return {"primary_key": ["person_id", *key], "columns": columns}


# Another project's id, or another bundle set's.
OTHER_ID = "11111111-1111-4111-8111-111111111111"

# One linked person: study_id p1 at site_a and p2 at site_b.
ONE_PERSON = (("1", "site_a", "p1"), ("1", "site_b", "p2"))


class TestMergeStrategies:
    """Each merge strategy chooses the value that it should."""

    def test_highest_numeric(self, tmp_path: Path) -> None:
        """Highest selects the maximum numeric value."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("scores", "site_a", study_id="p1", score="5")
        case.table("scores", "site_b", study_id="p2", score="10")
        rules = {"score": ranked("highest", "score")}
        assert case.run({"scores": by_person(rules)}) == 0
        assert case.output("scores")["score"].iloc[0] == "10"

    def test_long_value_unchanged(self, tmp_path: Path) -> None:
        """A value longer than the csv module reads by default is merged unchanged.

        It has commas and line breaks.
        """
        note = "A long note, on\nmany lines. " * 20_000
        assert len(note) > 131_072
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("notes", "site_a", study_id="p1", note=note)
        case.table("notes", "site_b", study_id="p2", note="Short")
        assert case.run({"notes": by_person({"note": {"prefer": []}})}) == 0
        assert case.output("notes")["note"].tolist() == [note]

    @pytest.mark.parametrize(
        ("lower", "higher"),
        [
            (str(LARGEST_NUMBER - 1), str(LARGEST_NUMBER)),
            (str(-LARGEST_NUMBER), str(1 - LARGEST_NUMBER)),
            ("9", str(LARGEST_NUMBER)),
            ("99999", "1e5"),
        ],
    )
    def test_highest_range(self, tmp_path: Path, lower: str, higher: str) -> None:
        """Highest ranks the largest numbers that it accepts by size, and never as text.

        Other people's scores put each way of writing a number in the column.
        """
        others = ["-1", "0.5", "5", "-5", "+5", ".5", "5.", "1e5"]
        people = [f"p{i}" for i in range(3, 3 + len(others))]
        case = MergeCase(tmp_path).link(
            *ONE_PERSON,
            *((str(i), "site_a", person) for i, person in enumerate(people, 2)),
        )
        case.table("scores", "site_a", study_id=["p1", *people], score=[lower, *others])
        case.table("scores", "site_b", study_id="p2", score=higher)
        rules = {"score": ranked("highest", "score")}
        assert case.run({"scores": by_person(rules)}) == 0
        assert sorted(case.output("scores")["score"]) == sorted([higher, *others])

    def test_highest_refuses_other_values(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Highest refuses text, infinities, and too large or space-padded numbers."""
        refused = [
            str(LARGEST_NUMBER + 1),
            str(-LARGEST_NUMBER - 1),
            "1e400",
            "9" * 5000,
            "inf",
            "-Infinity",
            "nan",
            "high",
            " 5",
            "5 ",
            "\t5",
        ]
        scores = ["-1", "0.5", "", *refused]
        people = [f"p{i}" for i in range(len(scores))]
        case = MergeCase(tmp_path, ["site_a"]).link(
            *((str(i), "site_a", person) for i, person in enumerate(people))
        )
        case.table("scores", "site_a", study_id=people, score=scores)
        rules = {"score": ranked("highest", "score")}
        assert case.run({"scores": by_person(rules)}) == 1
        error = capsys.readouterr().err
        assert shows(msg.VALUES_NOT_NUMBERS, error), error
        assert f"has {len(refused)} values" in error, error
        assert not (tmp_path / "output").exists(), "nothing should be written"

    def test_latest(self, tmp_path: Path) -> None:
        """Latest selects the value from the row with the latest date."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table(
            "visits",
            "site_a",
            study_id="p1",
            location="clinic_a",
            visit_date="2023-01-01",
        )
        case.table(
            "visits",
            "site_b",
            study_id="p2",
            location="clinic_b",
            visit_date="2024-06-15",
        )
        rules = {
            "location": ranked("latest", "visit_date"),
            "visit_date": {"same_row_as": "location"},
        }
        assert case.run({"visits": by_person(rules)}) == 0
        result = case.output("visits")
        assert result["location"].iloc[0] == "clinic_b"
        assert result["visit_date"].iloc[0] == "2024-06-15"

    def test_datetime_carried_along(self, tmp_path: Path) -> None:
        """A column of times cannot be compared, but same_row_as carries it as it is."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        times = {"site_a": "2023-01-01 10:00:00Z", "site_b": "2024-06-15T09:30-05:00"}
        for (_, site, study_id), time in zip(ONE_PERSON, times.values(), strict=True):
            case.table(
                "visits", site, study_id=study_id, visit_date=time[:10], visit_time=time
            )
        rules = {
            "visit_date": ranked("latest", "visit_date"),
            "visit_time": {"same_row_as": "visit_date"},
        }
        assert case.run({"visits": by_person(rules)}) == 0
        assert case.output("visits")["visit_time"].iloc[0] == times["site_b"]

    def test_earliest(self, tmp_path: Path) -> None:
        """Earliest selects the value from the row with the earliest date.

        A row without a date still loses to any row with one.
        """
        case = MergeCase(tmp_path).link(
            ("1", "site_a", "p1"),
            ("1", "site_b", "p2"),
            ("2", "site_a", "p3"),
            ("2", "site_b", "p4"),
        )
        case.table(
            "vals",
            "site_a",
            study_id=["p1", "p3"],
            value=["late", "undated"],
            date=["2024-06-15", ""],
        )
        case.table(
            "vals",
            "site_b",
            study_id=["p2", "p4"],
            value=["early", "dated"],
            date=["2023-01-01", "2025-01-01"],
        )
        rules = {
            "value": ranked("earliest", "date"),
            "date": {"same_row_as": "value"},
        }
        assert case.run({"vals": by_person(rules)}) == 0
        assert sorted(case.output("vals")["value"]) == ["dated", "early"]

    def test_first_of(self, tmp_path: Path) -> None:
        """First_of selects the value that is listed first."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("measures", "site_a", study_id="p1", status="not_met")
        case.table("measures", "site_b", study_id="p2", status="met")
        best_first = first_of("status", "met", "not_met", "missing")
        rules = {"status": {"prefer": [best_first]}}
        assert case.run({"measures": by_person(rules)}) == 0
        assert case.output("measures")["status"].iloc[0] == "met"

    def test_three_site_merge(self, tmp_path: Path) -> None:
        """A column with a strategy is merged across three sites, and not only two."""
        sites = ["site_a", "site_b", "site_c"]
        case = MergeCase(tmp_path, sites)
        for site, pid, score in zip(
            sites, ["p1", "p2", "p3"], ["30", "35", "32"], strict=True
        ):
            case.link(("1", site, pid)).table("scores", site, study_id=pid, score=score)
        rules = {"score": ranked("highest", "score")}
        assert case.run({"scores": by_person(rules)}) == 0
        assert case.output("scores")["score"].iloc[0] == "35"


class TestTieBreaking:
    """Ties are broken by the order of the sites."""

    def _tied(self, tmp_path: Path, sites: list[str]) -> str:
        """Return the label merged from a tie between site_a and site_b."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("data", "site_a", study_id="p1", value="10", label="from_a")
        case.table("data", "site_b", study_id="p2", value="10", label="from_b")
        rules = {
            "value": ranked("highest", "value"),
            "label": {"same_row_as": "value"},
        }
        assert case.run({"data": by_person(rules)}, sites=sites) == 0
        return case.output("data")["label"].iloc[0]

    def test_tie_broken_by_site_order(self, tmp_path: Path) -> None:
        """If the values are equal, the first site in the list wins."""
        assert self._tied(tmp_path, ["site_a", "site_b"]) == "from_a"

    def test_reversed_site_order(self, tmp_path: Path) -> None:
        """Another order of the sites gives another winner."""
        assert self._tied(tmp_path, ["site_b", "site_a"]) == "from_b"


class TestPrefer:
    """A column with several strategies.

    Each breaks the ties of the one before it, and compares the column that it names.
    """

    def _merge_status(
        self, tmp_path: Path, rows: Iterable[tuple[str, str, str]], prefer: list
    ) -> tuple[str, str]:
        """Merge one person's ``(site, status, date)`` rows, and return the winner."""
        case = MergeCase(tmp_path, [site for site, _, _ in rows])
        for site, status, date in rows:
            case.link(("1", site, "p1"))
            case.table("results", site, study_id="p1", status=status, date=date)
        rules = {"status": {"prefer": prefer}, "date": {"same_row_as": "status"}}
        assert case.run({"results": by_person(rules)}) == 0, "merge failed"
        result = case.output("results")
        return result["status"].iloc[0], result["date"].iloc[0]

    LATEST_THEN_VALUE: ClassVar = [
        {"latest": "date"},
        first_of("status", "1", "0", "-1"),
    ]

    def test_later_strategy_breaks_ties(self, tmp_path: Path) -> None:
        """The first strategy decides, and the next one decides only its ties.

        Only then is the order of the sites used.
        """
        cases = {
            "latest wins": (
                [("a", "1", "2024-03-01"), ("b", "0", "2024-06-01")],
                ("0", "2024-06-01"),
            ),
            "same date, value decides": (
                [("a", "0", "2024-06-01"), ("b", "1", "2024-06-01")],
                ("1", "2024-06-01"),
            ),
            "no dates, value decides": (
                [("a", "-1", ""), ("b", "0", ""), ("c", "1", "")],
                ("1", ""),
            ),
            "dated row beats undated": (
                [("a", "1", ""), ("b", "-1", "2024-01-01")],
                ("-1", "2024-01-01"),
            ),
            "full tie, first site": (
                [("a", "0", "2024-06-01"), ("b", "0", "2024-06-01")],
                ("0", "2024-06-01"),
            ),
        }
        for name, (rows, expected) in cases.items():
            folder = tmp_path / name.replace(" ", "_").replace(",", "")
            folder.mkdir()
            winner = self._merge_status(folder, rows, self.LATEST_THEN_VALUE)
            assert winner == expected, f"{name}: {winner}, not {expected}"

    def test_compares_the_named_column(self, tmp_path: Path) -> None:
        """A strategy compares the column that it names, and an empty value ranks last.

        That column can be another than the one that it chooses a value for.
        """
        rows = [("a", "low", "2024-06-01"), ("b", "high", ""), ("c", "mid", "")]
        prefer = [{"latest": "date"}]
        assert self._merge_status(tmp_path, rows, prefer) == ("low", "2024-06-01")

    def test_no_strategy_fills_gaps(self, tmp_path: Path) -> None:
        """``prefer: []`` takes each value from the first site that has one.

        The first is by the order of `sites`. Columns that follow another come from the
        same row.
        """
        rows = {
            "a": {"label": "", "region": "", "code": ""},
            "b": {"label": "from b", "region": "", "code": "b's code"},
            "c": {"label": "from c", "region": "from c", "code": "c's code"},
        }
        case = MergeCase(tmp_path, rows)
        for site, values in rows.items():
            case.link(("1", site, f"p_{site}"))
            case.table("places", site, study_id=f"p_{site}", **values)
        by_sites = {"prefer": []}
        rules = {
            "label": by_sites,
            "region": by_sites,
            "code": {"same_row_as": "region"},
        }
        assert case.run({"places": by_person(rules)}) == 0, "merge failed"
        result = case.output("places").iloc[0]
        assert result["label"] == "from b", "The first site with a value wins"
        assert (result["region"], result["code"]) == ("from c", "c's code"), (
            "A following column comes from its lead's site, even when an "
            "earlier site has a value for it"
        )

    def test_order_of_strategies_matters(self, tmp_path: Path) -> None:
        """The same strategies in reverse order choose the other winner."""
        rows = [("a", "1", "2024-03-01"), ("b", "0", "2024-06-01")]
        value_then_latest = list(reversed(self.LATEST_THEN_VALUE))
        winner = self._merge_status(tmp_path, rows, value_then_latest)
        assert winner == ("1", "2024-03-01")

    NOT_LISTED = not_one_of("status", "Unknown", 999)

    @pytest.mark.parametrize(
        ("prefer", "rows", "expected"),
        [
            ([NOT_LISTED], [("a", "Unknown", ""), ("b", "Asian", "")], "Asian"),
            ([NOT_LISTED], [("a", "", ""), ("b", "Unknown", "")], "Unknown"),
            ([NOT_LISTED], [("a", "999", ""), ("b", "Unknown", "")], "999"),
            ([NOT_LISTED], [("a", "unknown", ""), ("b", "Asian", "")], "unknown"),
            (
                [NOT_LISTED, {"latest": "date"}],
                [
                    ("a", "White", "2024-01-01"),
                    ("b", "Asian", "2024-02-01"),
                    ("c", "Unknown", "2024-03-01"),
                ],
                "Asian",
            ),
            (
                [NOT_LISTED, {"highest": "status"}, {"latest": "date"}],
                [("a", "Unknown", "2024-01-01"), ("b", "999", "2024-02-01")],
                "999",
            ),
            (
                [NOT_LISTED, {"highest": "status"}],
                [("a", "999", ""), ("b", "5", ""), ("c", "7", "")],
                "7",
            ),
            (
                [NOT_LISTED, {"earliest": "status"}],
                [
                    ("a", "Unknown", ""),
                    ("b", "2024-02-01", ""),
                    ("c", "2024-01-01", ""),
                ],
                "2024-01-01",
            ),
            (
                [NOT_LISTED, first_of("status", "high", "low")],
                [("a", "Unknown", ""), ("b", "low", ""), ("c", "high", "")],
                "high",
            ),
            (
                [NOT_LISTED, not_one_of("status", "Refused"), {"highest": "status"}],
                [("a", "Unknown", ""), ("b", "Refused", ""), ("c", "1", "")],
                "1",
            ),
            (
                [{"one_of": {"status": ["5", 7]}}, {"latest": "date"}],
                [
                    ("a", "9", "2024-03-01"),
                    ("b", "5", "2024-01-01"),
                    ("c", "7", "2024-02-01"),
                ],
                "7",
            ),
            (
                [{"one_of": {"status": ["5"]}}, {"highest": "status"}],
                [("a", "", ""), ("b", "8", ""), ("c", "9", "")],
                "9",
            ),
            (
                [{"lowest": "status"}],
                [("a", "", ""), ("b", "10", ""), ("c", "-9.5", "")],
                "-9.5",
            ),
        ],
        ids=[
            "a value that is not listed wins",
            "a listed value beats an empty one",
            "two listed values tie",
            "values match as written",
            "values that are not listed tie",
            "listed values tie in a later strategy",
            "highest skips a listed number",
            "earliest skips a listed word",
            "first_of need not list a value that not_one_of does",
            "two lists add up",
            "one_of ranks its values equally",
            "one_of with no listed value",
            "lowest",
        ],
    )
    def test_listed_values_and_lowest(
        self, tmp_path: Path, prefer: list, rows: list, expected: str
    ) -> None:
        """One_of ranks its values first, not_one_of last, and lowest the smallest."""
        assert self._merge_status(tmp_path, rows, prefer)[0] == expected


class TestSameRowAs:
    """Columns with same_row_as take their values from the row that another chose."""

    def test_same_row(self, tmp_path: Path) -> None:
        """Every column that follows another comes from the same winning row."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table(
            "geo",
            "site_a",
            study_id="p1",
            location_id="loc_100",
            zip5="02111",
            fips="25025",
            visit_date="2023-01-01",
        )
        case.table(
            "geo",
            "site_b",
            study_id="p2",
            location_id="loc_200",
            zip5="90210",
            fips="06037",
            visit_date="2024-03-15",
        )
        follows = {"same_row_as": "location_id"}
        rules = {
            "location_id": ranked("latest", "visit_date"),
            "zip5": follows,
            "fips": follows,
            "visit_date": follows,
        }
        assert case.run({"geo": by_person(rules)}) == 0
        result = case.output("geo")
        assert result["location_id"].iloc[0] == "loc_200"
        assert result["zip5"].iloc[0] == "90210"
        assert result["fips"].iloc[0] == "06037"
        assert result["visit_date"].iloc[0] == "2024-03-15"


class TestPartitionedTables:
    """A partitioned table has different rules for each partition value."""

    def test_different_strategies_per_partition(self, tmp_path: Path) -> None:
        """Each partition uses its own strategy."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table(
            "metrics",
            "site_a",
            study_id=["p1", "p1"],
            metric_type=["CVR", "PS"],
            status=["3", "7"],
            mdate=["2024-01-01", "2022-06-01"],
        )
        case.table(
            "metrics",
            "site_b",
            study_id=["p2", "p2"],
            metric_type=["CVR", "PS"],
            status=["5", "2"],
            mdate=["2023-06-01", "2024-12-01"],
        )

        def partition(strategy: str, column: str) -> dict:
            rules = {"status": ranked(strategy, column)}
            return {"columns": rules | {"mdate": {"same_row_as": "status"}}}

        rc = case.run(
            {
                "metrics": {
                    "primary_key": ["person_id", "metric_type"],
                    "partition_by": "metric_type",
                    "partitions": {
                        "CVR": partition("highest", "status"),
                        "PS": partition("latest", "mdate"),
                    },
                }
            }
        )
        assert rc == 0
        result = case.output("metrics")
        cvr = result[result["metric_type"] == "CVR"]
        ps = result[result["metric_type"] == "PS"]
        assert cvr["status"].iloc[0] == "5"
        assert ps["status"].iloc[0] == "2"
        assert ps["mdate"].iloc[0] == "2024-12-01"

    @pytest.mark.parametrize(
        ("key", "value"), [(1, "1"), (dt.date(2024, 1, 1), "2024-01-01")]
    )
    def test_keys_read_as_numbers_or_dates(
        self, tmp_path: Path, key: object, value: str
    ) -> None:
        """A partition key that YAML reads as a number or a date selects its rows."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("metrics", "site_a", study_id="p1", metric=value, status="3")
        case.table("metrics", "site_b", study_id="p2", metric=value, status="5")
        rules = {"status": ranked("highest", "status")}
        rc = case.run(
            {
                "metrics": {
                    "primary_key": ["person_id", "metric"],
                    "partition_by": "metric",
                    "partitions": {key: {"columns": rules}},
                }
            }
        )
        assert rc == 0, "the key should match the values written the same way"
        result = case.output("metrics")
        assert list(zip(result["metric"], result["status"], strict=True)) == [
            (value, "5")
        ]

    @pytest.mark.parametrize("rows", [1, 0], ids=["one partition", "no partition"])
    def test_columns_of_every_partition(self, tmp_path: Path, rows: int) -> None:
        """A merged table has the columns of every partition, with rows or without.

        A column that only a partition with no rows keeps is empty. A table with no rows
        at any site is unpacked as only a header.
        """
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        for site, study_id, status in (("site_a", "p1", "3"), ("site_b", "p2", "5")):
            exported = pd.DataFrame(
                {
                    "study_id": [study_id],
                    "metric": ["PS"],
                    "grade": ["9"],
                    "status": [status],
                }
            )
            case.table("metrics", site, exported.head(rows))
        drop = {"drop_after_merge": True}
        partitions = {
            "CVR": {"grade": ranked("highest", "grade"), "status": drop},
            "PS": {"grade": drop, "status": ranked("highest", "status")},
        }
        rc = case.run(
            {
                "metrics": {
                    "primary_key": ["person_id", "metric"],
                    "partition_by": "metric",
                    "partitions": {
                        value: {"columns": rules} for value, rules in partitions.items()
                    },
                }
            }
        )
        assert rc == 0
        result = case.output("metrics")
        assert list(result.columns) == ["person_id", "metric", "grade", "status"]
        assert result.to_numpy().tolist() == [["1", "PS", "", "5"]][:rows]


class TestMissingValues:
    """How merge treats empty values."""

    def _highest(self, tmp_path: Path, score_a: str, score_b: str) -> str:
        """Merge the score from site_a's ``score_a`` and site_b's ``score_b``."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("vals", "site_a", study_id="p1", score=score_a)
        case.table("vals", "site_b", study_id="p2", score=score_b)
        rules = {"score": ranked("highest", "score")}
        assert case.run({"vals": by_person(rules)}) == 0
        return case.output("vals")["score"].iloc[0]

    def test_partial_missing_skips_empty(self, tmp_path: Path) -> None:
        """A row with no value in the column cannot win over a row with one."""
        assert self._highest(tmp_path, "", "42") == "42"

    def test_all_missing_produces_empty(self, tmp_path: Path) -> None:
        """If every site's value is missing, the merged value is empty."""
        assert self._highest(tmp_path, "", "") == ""

    LATEST: ClassVar = {
        "value": ranked("latest", "date"),
        "date": {"same_row_as": "value"},
    }

    def test_latest_keeps_values_without_dates(self, tmp_path: Path) -> None:
        """Latest keeps a value whose date is missing.

        This is so for a person with one record or several. A record with a date is
        later than one without. Among records without dates, the first site in `sites`
        wins, as in any tie.
        """
        case = MergeCase(tmp_path).link(
            ("1", "site_a", "p1"),
            ("1", "site_b", "p2"),
            ("2", "site_a", "p3"),
            ("2", "site_b", "p4"),
        )
        case.table(
            "vals",
            "site_a",
            study_id=["p1", "p3", "p9"],
            value=["a_undated", "a_undated", "only_record"],
            date=["", "", ""],
        )
        case.table(
            "vals",
            "site_b",
            study_id=["p2", "p4"],
            value=["b_undated", "b_dated"],
            date=["", "2024-01-01"],
        )
        assert case.run({"vals": by_person(self.LATEST)}) == 0
        result = case.output("vals")
        assert dict(zip(result["value"], result["date"], strict=True)) == {
            "a_undated": "",
            "b_dated": "2024-01-01",
            "only_record": "",
        }, (
            "Undated values are kept: by site order when no record has a date, "
            "after any dated record, and alone for a person with one record"
        )


def _one_site(tmp_path: Path, table: str, **columns: object) -> MergeCase:
    """Make a case with only site_a, and one person, p1.

    The person's row in ``table`` has the values ``columns``.
    """
    case = MergeCase(tmp_path, ["site_a"]).link(("1", "site_a", "p1"))
    return case.table(table, "site_a", study_id="p1", **columns)


def _said(capsys: pytest.CaptureFixture[str], message: Message | Said) -> bool:
    """Tell whether merge's output shows ``message``."""
    captured = capsys.readouterr()
    return shows(message, captured.out + captured.err)


class TestValidationErrors:
    """Merge refuses rules and data that are wrong."""

    def test_first_of_unlisted_value(self, tmp_path: Path) -> None:
        """A value that first_of does not list is refused."""
        case = _one_site(tmp_path, "demo", status="INVALID")
        rules = {"status": {"prefer": [first_of("status", "High", "Medium", "Low")]}}
        assert case.run({"demo": by_person(rules)}) == 1

    @pytest.mark.parametrize(
        ("prefer", "message"),
        [
            ([{"latest": "visit_date"}], msg.STRATEGY_COLUMN_NOT_IN_DATA),
            (
                [{"top_ordinal": {"column": "status", "scale": ["Low"]}}],
                msg.STRATEGY_UNKNOWN,
            ),
            (
                [{"highest": {"column": "status"}}],
                msg.STRATEGY_COLUMN,
            ),
            ([first_of("status")], msg.STRATEGY_VALUES),
            ([{"not_one_of": {"status": []}}], msg.STRATEGY_VALUES),
            ([{"one_of": "status"}], msg.STRATEGY_VALUES),
            ([{"one_of": {"status": "Low"}}], msg.STRATEGY_VALUES),
            ([{"one_of": {"status": ["Low"], "x": ["y"]}}], msg.STRATEGY_VALUES),
            ([{"one_of": {"x": ["Low"]}}], msg.STRATEGY_COLUMN_NOT_IN_DATA),
            (  # Strategies after one_of still compare every value
                [{"one_of": {"status": ["Low"]}}, {"highest": "status"}],
                msg.VALUES_NOT_NUMBERS,
            ),
            (  # Only the strategies after not_one_of skip its values
                [{"highest": "status"}, not_one_of("status", "Low")],
                msg.VALUES_NOT_NUMBERS,
            ),
            (  # Every value is skipped only as it is written
                [not_one_of("status", "low"), {"highest": "status"}],
                msg.VALUES_NOT_NUMBERS,
            ),
            (  # Only for the column that not_one_of names
                [not_one_of("person_id", "Low"), {"lowest": "status"}],
                msg.VALUES_NOT_NUMBERS,
            ),
            ([first_of("status", "Low", "Low")], msg.VALUES_INVALID),
            (["first_site"], msg.STRATEGY_UNKNOWN),
            ("highest", msg.PREFER_NOT_LIST),
            (["highest"], msg.STRATEGY_COLUMN),
            ([["highest", "status"]], msg.PREFER_ITEM),
            ([{"highest": "status"}], msg.VALUES_NOT_NUMBERS),
        ],
    )
    def test_prefer_mistakes(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        prefer: object,
        message: Message,
    ) -> None:
        """Each mistake in prefer is reported, and nothing is merged."""
        case = _one_site(tmp_path, "demo", status="Low")
        rc = case.run({"demo": by_person({"status": {"prefer": prefer}})})
        assert rc == 1, "merge should refuse the config"
        assert _said(capsys, message), f"should say {message.text}"
        assert not (tmp_path / "output").exists(), "nothing should be written"

    @pytest.mark.parametrize("strategy", ["latest", "earliest"])
    def test_only_plain_dates_compared(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], strategy: str
    ) -> None:
        """Latest and earliest refuse everything but real dates and empty values."""
        refused = [
            "2024-03-01 00:00:00",
            "2024-03-01T09:30:00Z",
            "2024-03-01 09:30:00-05:00",
            "2024",
            "2024-03",
            "20240301",
            "2024/03/01",
            "2024-3-1",
            " 2024-03-01",
            "2024-02-30",
        ]
        dates = ["2024-03-01", "", *refused]
        people = [f"p{i}" for i in range(len(dates))]
        case = MergeCase(tmp_path, ["site_a"]).link(
            *((str(i), "site_a", person) for i, person in enumerate(people))
        )
        case.table("visits", "site_a", study_id=people, visit_date=dates)
        rules = {"visit_date": ranked(strategy, "visit_date")}
        assert case.run({"visits": by_person(rules)}) == 1
        error = capsys.readouterr().err
        assert shows(msg.VALUES_NOT_DATES, error), error
        assert f"has {len(refused)} values other than dates" in error, error
        assert not (tmp_path / "output").exists(), "nothing should be written"

    @pytest.mark.parametrize(
        ("rules", "message"),
        [
            ({"status": 3}, msg.BLOCK_INVALID),
            (
                {
                    "status": {"same_row_as": "score"},
                    "score": {"same_row_as": "status"},
                },
                msg.SAME_ROW_NO_PREFER,
            ),
            (
                {
                    "status": {"same_row_as": "status"},
                    "score": {"drop_after_merge": True},
                },
                msg.SAME_ROW_NO_PREFER,
            ),
            ({"status": "same_row_as"}, msg.BLOCK_INVALID),
            ({"status": {"same_row_as": "score"}, "score": 3}, msg.BLOCK_INVALID),
            (
                {"status": {}, "score": {"drop_after_merge": True}},
                msg.COLUMN_RULE_INVALID,
            ),
            (
                {"status": {"drop_after_merge": True, "same_row_as": "score"}},
                msg.COLUMN_RULE_INVALID,
            ),
            ({"status": {"drop_after_merge": False}}, msg.COLUMN_BAD_DROP),
            (
                {
                    "status": {"same_row_as": ["score"]},
                    "score": {"drop_after_merge": True},
                },
                msg.SAME_ROW_UNKNOWN,
            ),
        ],
    )
    def test_column_rule_mistakes(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        rules: dict,
        message: Message,
    ) -> None:
        """A rule that does not say one thing to do with a column is reported.

        So is one that names no column that a value can be chosen for.
        """
        case = _one_site(tmp_path, "demo", status="Low", score="1")
        assert case.run({"demo": by_person(rules)}) == 1, (
            "merge should refuse the config"
        )
        assert _said(capsys, message), f"should say {message.text}"

    @pytest.mark.parametrize(
        ("sites", "message"),
        [
            ([], said(msg.MERGE_SITES_NOT_LIST, value="empty")),
            ("site_a", said(msg.MERGE_SITES_NOT_LIST, value="site_a")),
            (["site a"], msg.NAMES_BAD_CHARACTERS),
            (["site_a", "site_a"], msg.NAMES_REPEATED),
        ],
    )
    def test_sites_mistakes(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        sites: list[str],
        message: Message | Said,
    ) -> None:
        """Each mistake in `sites` is reported, and nothing is merged."""
        case = _one_site(tmp_path, "demo")
        rc = case.run({"demo": by_person({})}, sites=sites)
        assert rc == 1, "merge should refuse the sites"
        assert _said(capsys, message), f"should say {message}"
        assert not (tmp_path / "output").exists(), "nothing should be written"

    def test_undeclared_column(self, tmp_path: Path) -> None:
        """A column that is in the data, but not in the rules, is refused."""
        case = _one_site(tmp_path, "data", known_col="x", surprise_col="y")
        rules = {"known_col": ranked("highest", "known_col")}
        assert case.run({"data": by_person(rules)}) == 1

    def test_undeclared_partition_value(self, tmp_path: Path) -> None:
        """A partition value that is in the data, but not in the rules, is refused."""
        case = MergeCase(tmp_path, ["site_a"]).link(("1", "site_a", "p1"))
        case.table(
            "health",
            "site_a",
            study_id=["p1", "p1"],
            feature=["CVR", "UNKNOWN_FEAT"],
            status=["5", "3"],
        )
        rules = {"status": ranked("highest", "status")}
        rc = case.run(
            {
                "health": {
                    "primary_key": ["person_id", "feature"],
                    "partition_by": "feature",
                    "partitions": {"CVR": {"columns": rules}},
                }
            }
        )
        assert rc == 1

    @pytest.mark.parametrize(
        ("partitions", "message"),
        [
            (["CVR"], msg.PARTITIONS_NOT_SETTINGS),
            ({"CVR": ["status"]}, msg.BLOCK_INVALID),
            ({"CVR": None}, msg.BLOCK_INVALID),
        ],
    )
    def test_partitions_not_settings(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        partitions: object,
        message: Message,
    ) -> None:
        """`partitions`, or an entry in it, that is not settings is reported."""
        case = MergeCase(tmp_path, ["site_a"]).link(("1", "site_a", "p1"))
        case.table("health", "site_a", study_id="p1", feature="CVR", status="5")
        rc = case.run(
            {
                "health": {
                    "primary_key": ["person_id", "feature"],
                    "partition_by": "feature",
                    "partitions": partitions,
                }
            }
        )
        assert rc == 1, "merge should refuse the config"
        assert _said(capsys, message), f"should say {message.text}"
        assert not (tmp_path / "output").exists(), "nothing should be written"

    def test_missing_site_file(self, tmp_path: Path) -> None:
        """If a site's tables file is missing, merge stops."""
        case = MergeCase(tmp_path, ["site_a"]).link(("1", "site_a", "p1"))
        assert case.run({"missing_table": {"primary_key": ["person_id"]}}) == 1

    def test_same_row_as_nonexistent_column(self, tmp_path: Path) -> None:
        """A same_row_as that names a column that does not exist is refused."""
        case = _one_site(tmp_path, "data", col_a="x")
        rules = {"col_a": {"same_row_as": "nonexistent_lead"}}
        assert case.run({"data": by_person(rules)}) == 1


class TestPersonIdReassignment:
    """The merged person_ids say nothing about where a row came from."""

    def test_no_original_ids_leak(self, tmp_path: Path) -> None:
        """No person_id from a site's data is in the output."""
        case = MergeCase(tmp_path).link(
            ("1", "site_a", "orig_001"),
            ("1", "site_b", "orig_999"),
            ("2", "site_a", "orig_002"),
        )
        case.table("data", "site_a", study_id=["orig_001", "orig_002"], val=["1", "2"])
        case.table("data", "site_b", study_id="orig_999", val="3")
        rules = {"val": ranked("highest", "val")}
        assert case.run({"data": by_person(rules)}) == 0
        result = case.output("data")
        original_ids = {"orig_001", "orig_999", "orig_002"}
        output_ids = set(result["person_id"])
        assert output_ids.isdisjoint(original_ids)
        assert all(pid.isdigit() for pid in output_ids)


class TestCompoundPrimaryKey:
    """A table whose primary key has several columns."""

    def test_groups_by_full_primary_key(self, tmp_path: Path) -> None:
        """Merge groups rows by the whole primary key, and not only by person_id."""
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        years = ["2023", "2024"]
        case.table(
            "yearly", "site_a", study_id=["p1"] * 2, year=years, score=["10", "20"]
        )
        case.table(
            "yearly", "site_b", study_id=["p2"] * 2, year=years, score=["15", "18"]
        )
        rules = {"score": ranked("highest", "score")}
        assert case.run({"yearly": by_person(rules, "year")}) == 0
        result = case.output("yearly")
        assert len(result) == 2
        row_2023 = result[result["year"] == "2023"]
        row_2024 = result[result["year"] == "2024"]
        assert row_2023["score"].iloc[0] == "15"
        assert row_2024["score"].iloc[0] == "20"


class TestKeyOnlyTable:
    """A table with only a primary key."""

    def test_key_only_output(self, tmp_path: Path) -> None:
        """Each person has one row."""
        case = MergeCase(tmp_path).link(*ONE_PERSON, ("2", "site_a", "p3"))
        case.table("ids", "site_a", study_id=["p1", "p3"])
        case.table("ids", "site_b", study_id="p2")
        assert case.run({"ids": by_person({})}) == 0
        result = case.output("ids")
        assert len(result) == 2
        assert set(result.columns) == {"person_id"}


class TestNewIds:
    """Each run gives every person a new id: a random shuffle of 1 to M."""

    def test_new_shuffle_each_run(self, tmp_path: Path) -> None:
        """Two runs merge the same rows, under ids in a new random order.

        Each person gets an id from 1 to M. The ids follow neither the linkage file nor
        the sites' study_ids.
        """
        n = 20
        case = MergeCase(tmp_path)
        study_ids = [str(i) for i in range(1, n + 1)]
        for site in SITES:
            case.link(*((i, site, i) for i in study_ids))
            case.table("data", site, study_id=study_ids, val=list(range(n)))
        tables = {"data": by_person({"val": ranked("highest", "val")})}
        runs = []
        for output in ("run1", "run2"):
            assert case.run(tables, output=output) == 0
            runs.append(case.output("data", output))
        for result in runs:
            assert sorted(result["person_id"], key=int) == study_ids
            assert sorted(result["val"], key=int) == [str(i) for i in range(n)]
        ids = [dict(zip(r["val"], r["person_id"], strict=True)) for r in runs]
        assert ids[0] != ids[1], "Each run shuffles anew"
        assert ids[0] != {str(i): str(i + 1) for i in range(n)}, "Not in group order"


class TestDropColumns:
    """Columns with drop_after_merge are not in the output."""

    def test_drop_removes_from_output(self, tmp_path: Path) -> None:
        """A dropped column is not in the merged table."""
        case = _one_site(tmp_path, "data", keep_col="7", drop_col="secret")
        rules = {
            "keep_col": ranked("highest", "keep_col"),
            "drop_col": {"drop_after_merge": True},
        }
        assert case.run({"data": by_person(rules)}) == 0
        result = case.output("data")
        assert "drop_col" not in result.columns
        assert "keep_col" in result.columns

    def test_dropped_column_chooses_the_row(self, tmp_path: Path) -> None:
        """A dropped column with prefer still decides the row that others come from.

        The whole row is kept, even if one of its values is empty.
        """
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table(
            "visits",
            "site_a",
            study_id="p1",
            day="2024-05-01",
            clinic="",
            city="Lowell",
        )
        case.table(
            "visits",
            "site_b",
            study_id="p2",
            day="2023-01-01",
            clinic="North",
            city="Salem",
        )
        rules = {
            "day": ranked("latest", "day") | {"drop_after_merge": True},
            "clinic": {"same_row_as": "day"},
            "city": {"same_row_as": "day"},
        }
        assert case.run({"visits": by_person(rules)}) == 0
        result = case.output("visits")
        assert list(result.columns) == ["person_id", "clinic", "city"]
        assert list(result.loc[0, ["clinic", "city"]]) == ["", "Lowell"]


class TestPeopleAcrossTables:
    """Each person has one person_id in every table, which no one else has."""

    def _case(self, tmp_path: Path) -> MergeCase:
        case = MergeCase(tmp_path).link(("1", "site_a", "1"), ("1", "site_b", "9"))
        case.table("person", "site_a", study_id=["1", "2", "3"], score=["5", "6", "7"])
        case.table("person", "site_b", study_id=["9", "2"], score=["8", "1"])
        case.table("visits", "site_a", study_id="3", visit="4")
        return case.table("visits", "site_b", study_id="9", visit="5")

    def test_unlinked_records_stay_apart(self, tmp_path: Path) -> None:
        """Records from different sites that do not link are different people.

        This is so even if they have the same id.
        """
        case = self._case(tmp_path)
        rules = {"score": ranked("highest", "score")}
        assert case.run({"person": by_person(rules)}) == 0
        assert sorted(case.output("person")["score"]) == ["1", "6", "7", "8"], (
            "site_a's person 2 and site_b's person 2 are not linked, so both stay"
        )

    def test_person_ids_agree_across_tables(self, tmp_path: Path) -> None:
        """A person has the same person_id in every merged table."""
        case = self._case(tmp_path)
        tables = {
            "person": by_person({"score": ranked("highest", "score")}),
            "visits": by_person({"visit": ranked("highest", "visit")}),
        }
        assert case.run(tables) == 0
        person, visits = case.output("person"), case.output("visits")
        id_of_score = dict(zip(person["score"], person["person_id"], strict=True))
        id_of_visit = dict(zip(visits["visit"], visits["person_id"], strict=True))
        assert id_of_visit["4"] == id_of_score["7"], "site_a's person 3"
        assert id_of_visit["5"] == id_of_score["8"], "the linked person"

    def test_failure_writes_nothing(self, tmp_path: Path) -> None:
        """If any table cannot be merged, no output is written."""
        case = self._case(tmp_path)
        tables = {
            "person": by_person({"score": ranked("highest", "score")}),
            "visits": by_person({"visit": ranked("newest", "visit")}),
        }
        assert case.run(tables) == 1
        assert not (tmp_path / "output").exists()


class TestMergedFile:
    """Merge writes one merged dataset file, locked to the recipient's public key.

    The key comes from the merge agent's bundle.
    """

    SITES: ClassVar = ["site_a", "site_b", "site_c"]
    RULES: ClassVar = {"scores": by_person({"score": ranked("highest", "score")})}

    def _case(self, tmp_path: Path) -> MergeCase:
        """Make a case of three sites, each with a scores table of two people."""
        case = MergeCase(tmp_path, self.SITES).link(
            *(("1", site, "p1") for site in self.SITES)
        )
        for n, site in enumerate(self.SITES):
            case.table("scores", site, study_id=["p1", "p2"], score=[str(n), "9"])
        return case

    def test_one_file(self, tmp_path: Path) -> None:
        """The recipient gets one file, which belongs to no site."""
        case = self._case(tmp_path)
        assert case.run(self.RULES) == 0
        assert files_in(tmp_path / "output") == [file_name("merged")]
        path = tmp_path / "output" / file_name("merged")
        assert _pprl_file.read_header(path)["site"] is None
        assert len(case.output("scores")) == len(self.SITES) + 1, "One row a person"

    def test_tables_named_as_members(self, tmp_path: Path) -> None:
        """A table can have any name, even one that pprl gives a member of a file."""
        names = [str(member) for member in Member if is_name(member, TABLE)]
        assert names, "Some members' names can name a table"
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        for name in names:
            case.table(name, "site_a", study_id="p1", score=name)
            case.table(name, "site_b", study_id="p2", score="")
        rules = by_person({"score": {"prefer": []}})
        assert case.run(dict.fromkeys(names, rules)) == 0
        for name in names:
            assert case.output(name)["score"].tolist() == [name]

    def test_only_the_recipient_key(self, tmp_path: Path) -> None:
        """No site's private key opens the file."""
        assert self._case(tmp_path).run(self.RULES) == 0
        merged = tmp_path / "output" / file_name("merged")
        for site in self.SITES:
            private = tmp_path / "keys" / file_name("private_key", site)
            public = tmp_path / "keys" / file_name("public_key", site)
            _locking.write_key_pairs(
                {Role.SITE: private},
                public,
                key_provenance(site),
                coordinator="00" * 32,
            )
            with pytest.raises(PprlFileError) as problem:
                _locking.unlock_merged(
                    _pprl_file.read(merged),
                    _pprl_file.read(private),
                    recipient_bundle(),
                    tmp_path / "opened",
                )
            assert shows(msg.MERGED_OTHER_KEY, str(problem.value)), site
            assert not (tmp_path / "opened").exists()

    def test_nothing_in_the_clear(self, tmp_path: Path) -> None:
        """No merged table is left as a CSV file, in the output's folder or anywhere.

        Merge leaves no working file either.
        """
        assert self._case(tmp_path).run(self.RULES) == 0
        assert not list(tmp_path.rglob("*.csv"))
        assert not list(tmp_path.rglob(".tmp.*"))

    def test_made_from_every_file(self, tmp_path: Path) -> None:
        """The file is made from every site's tables file, and from nothing else."""
        assert self._case(tmp_path).run(self.RULES) == 0
        expected = [
            _pprl_file.read_header(tmp_path / file_name("tables", site))["id"]
            for site in self.SITES
        ]
        path = tmp_path / "output" / file_name("merged")
        inputs = _pprl_file.read_header(path)["inputs"]
        assert [found["id"] for found in inputs] == expected

    def test_unusable_key(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A merge agent's bundle without a usable public key is damaged.

        Merge says so with its other checks, before it merges, and writes nothing.
        """
        case = self._case(tmp_path)
        write_bundle_file(
            tmp_path / bundle_name("merge"),
            "merge",
            {"public": unusable_public_key()},
        )
        assert case.run(self.RULES) == 1
        assert _said(capsys, msg.FILE_DAMAGED)
        assert not (tmp_path / "output").exists()

    def test_no_bundle(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Without the merge agent's bundle, merge writes nothing."""
        assert self._case(tmp_path).run(self.RULES, bundle="other.bundle.pprl") == 1
        assert _said(capsys, msg.FILE_NOT_FOUND)
        assert not (tmp_path / "output").exists()

    @pytest.mark.parametrize(
        ("header", "says"),
        [
            ({"project": OTHER_ID}, msg.FILE_OTHER_PROJECT),
            ({"bundle_set": OTHER_ID}, msg.FILE_OTHER_SET),
        ],
        ids=["project", "bundle_set"],
    )
    def test_other_bundle(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        header: dict,
        says: Message,
    ) -> None:
        """A merge agent's bundle for another project or bundle set is refused."""
        case = self._case(tmp_path)
        path = tmp_path / bundle_name("merge")
        write_bundle_file(
            path, "merge", merge_key(recipient_key_pair(tmp_path / "keys"))
        )
        rewrite_header(path, **header)
        assert case.run(self.RULES) == 1
        assert _said(capsys, says)
        assert not (tmp_path / "output").exists()


class TestLockedTables:
    """Merge unlocks each site's tables file with the merge agent's private key."""

    RULES: ClassVar = {"scores": by_person({"score": ranked("highest", "score")})}

    def _case(self, tmp_path: Path) -> MergeCase:
        """Make a case of two sites, each with a scores table of one person."""
        case = MergeCase(tmp_path).link(("1", "site_a", "p1"), ("1", "site_b", "p1"))
        for site in SITES:
            case.table("scores", site, study_id="p1", score="5")
        return case

    def _refused(
        self,
        case: MergeCase,
        capsys: pytest.CaptureFixture[str],
        says: Message,
        private_key: str = file_name("private_key", "merge"),
    ) -> str:
        """Check that the case's merge is refused with ``says``, and return the output.

        ``private_key`` is the name of the private key file. Nothing is written, and no
        working file is left.
        """
        assert case.run(self.RULES, private_key=private_key) == 1
        captured = capsys.readouterr()
        output = captured.out + captured.err
        assert shows(says, output), output
        assert not shows(msg.UNEXPECTED, output), output
        assert not (case.folder / "output").exists()
        assert not list(case.folder.glob(".tmp.*"))
        return output

    def test_merges(self, tmp_path: Path) -> None:
        """Locked tables are merged, and no unlocked copy is left."""
        case = self._case(tmp_path)
        assert case.run(self.RULES) == 0
        assert not list(tmp_path.glob(".tmp.*"))
        assert case.output("scores")["score"].tolist() == ["5"]

    def test_never_readable(self, tmp_path: Path) -> None:
        """No file that merge writes, even a working file, shows what it merges.

        This is the person keys that the sites' tables have, and every clinical value.
        """
        case = self._case(tmp_path)
        values = {site: f"CLINICAL_VALUE_{site}" for site in case.sites}
        for site, tables in case.tables.items():
            tables["scores"]["note"] = values[site]
        rules = {
            "scores": by_person(
                {
                    "score": ranked("highest", "score"),
                    "note": {"same_row_as": "score"},
                }
            )
        }
        assert case.run(rules, output="first") == 0
        with written() as found:
            assert case.run(rules) == 0
        assert set(case.output("scores")["note"]) <= set(values.values())
        assert found.working().contents, "It has working files"
        keys = [
            key
            for site, tables in case.tables.items()
            for key in case.keyed(site, tables["scores"])[PERSON_KEY]
        ]
        assert not found.holding(keys)
        assert not found.holding(values.values())

    @pytest.mark.parametrize("reading", ["_scanned_tables", "_merged_tables"])
    def test_changed_while_running(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        reading: str,
    ) -> None:
        """A tables file that changes before either time that it is read is refused.

        Here, once its seal is open, another file of the same tables replaces it. That
        file is locked with a file key of its own.
        """
        case = self._case(tmp_path)
        assert case.run(self.RULES, output="first") == 0
        site_file = tmp_path / file_name("tables", "site_a")
        scores = case.keyed("site_a", case.tables["site_a"]["scores"])
        real = getattr(_merge, reading)

        def replaced(*args: object) -> object:
            site_file.unlink()
            write_locked_tables(
                site_file, {"scores": scores}, provenance=provenance("site_a")
            )
            return real(*args)

        monkeypatch.setattr(_merge, reading, replaced)
        output = self._refused(case, capsys, msg.FILE_DAMAGED)
        assert site_file.name in output, output

    def test_other_key(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A tables file that is locked to another public key is refused, and named."""
        case = self._case(tmp_path)
        write_locked_tables(
            tmp_path / file_name("tables", "site_b"),
            {"scores": case.keyed("site_b", pd.DataFrame({STUDY_ID: ["p1"]}))},
            provenance=provenance("site_b"),
            inputs=[case.lineage("site_b")],
            merge_key=other_public_key(),
        )
        output = self._refused(case, capsys, msg.AGENT_OTHER_KEY)
        assert file_name("tables", "site_b") in output, output

    def test_without_private_key(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Without the merge agent's private key, merge stops, and names it."""
        output = self._refused(
            self._case(tmp_path),
            capsys,
            msg.FILE_NOT_FOUND,
            private_key="other.private_key.pprl",
        )
        assert "other.private_key.pprl" in output, output
        assert not shows(msg.AGENT_OTHER_KEY, output), output


class TestRuns:
    """Merge merges the sites' tables only if they come from one run of pprl link.

    Person keys from different runs of link do not join. Each tables file names its
    site's linkage file as its input, and that file names every site's hash file.
    """

    def _merge(self, case: MergeCase) -> int:
        rules = {"score": ranked("highest", "score")}
        for site in SITES:
            case.table("scores", site, study_id="1", score="5")
        return case.run({"scores": by_person(rules)})

    def test_same_run(self, tmp_path: Path) -> None:
        """Tables packed with linkage files from one run of link are merged."""
        assert self._merge(MergeCase(tmp_path)) == 0

    def test_other_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Tables packed with a linkage file from another run of link are refused."""
        case = MergeCase(tmp_path)
        other = {**case.hashes, "site_b": str(uuid.uuid4())}
        write_locked_tables(
            tmp_path / file_name("tables", "site_b"),
            {"scores": case.keyed("site_b", pd.DataFrame({STUDY_ID: ["1"]}))},
            provenance=provenance("site_b"),
            inputs=[case.lineage("site_b", other)],
        )
        assert self._merge(case) == 1
        output = capsys.readouterr().err
        assert shows(msg.MERGE_OTHER_LINKAGE, output), output
        [failed] = [
            line for line in strip_ansi(output).splitlines() if "[FAIL]" in line
        ]
        assert "site_b" in failed, failed
        assert not (tmp_path / "output").exists()

    def test_not_every_site(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Tables from a run of link without every site's hashes are refused."""
        case = MergeCase(tmp_path)
        only = {"site_a": case.hashes["site_a"]}
        for site in SITES:
            write_locked_tables(
                tmp_path / file_name("tables", site),
                {"scores": case.keyed(site, pd.DataFrame({STUDY_ID: ["1"]}))},
                provenance=provenance(site),
                inputs=[case.lineage(site, only)],
            )
        assert self._merge(case) == 1
        assert shows(msg.MERGE_OTHER_LINKAGE, capsys.readouterr().err)
        assert not (tmp_path / "output").exists()


_LEVELS = ["high", "medium", "low"]


def _random_prefer(rng: np.random.Generator) -> list:
    """Draw up to three strategies, each comparing a column of the random table."""
    choices = [
        {"highest": "score"},
        {"latest": "date"},
        {"earliest": "date"},
        first_of("level", *_LEVELS),
    ]
    picked = rng.choice(len(choices), size=rng.integers(0, 4), replace=False)
    return [choices[i] for i in picked]


def _random_rules(rng: np.random.Generator) -> dict:
    """Draw rules for score, date, level and note.

    Two of the columns have strategies, and note follows one of them. Sometimes level is
    dropped. So is date, which still decides the rows for the columns that follow it.
    """
    rules: dict[str, dict] = {
        "score": {"prefer": _random_prefer(rng)},
        "date": {"prefer": _random_prefer(rng)},
        "level": {"same_row_as": "date"},
        "note": {"same_row_as": "score" if rng.random() < 0.5 else "date"},
    }
    if rng.random() < 0.3:
        rules["level"] = {"drop_after_merge": True}
    if rng.random() < 0.3:
        rules["date"] = rules["date"] | {"drop_after_merge": True}
    return rules


def _random_table(rng: np.random.Generator, sites: list[str]) -> pd.DataFrame:
    """Draw rows of a table at ``sites``.

    There are few people and visits, so many rows have the same primary key, with ties
    and empty values.
    """
    n = int(rng.integers(20, 300))

    def sometimes_empty(values: Iterable[str]) -> list[str]:
        return [v if rng.random() > 0.2 else "" for v in values]

    dates = [f"2024-0{rng.integers(1, 4)}-0{rng.integers(1, 4)}" for _ in range(n)]
    return pd.DataFrame(
        {
            GROUP_COLUMN: [f"p{i}" for i in rng.integers(0, 15, n)],
            "visit": [f"v{i}" for i in rng.integers(0, 3, n)],
            "kind": rng.choice(["a", "b", "c"], n),
            "score": sometimes_empty([str(v) for v in rng.integers(0, 4, n)]),
            "date": sometimes_empty(dates),
            "level": sometimes_empty(rng.choice(_LEVELS, n)),
            "note": sometimes_empty([f"n{i}" for i in rng.integers(0, 3, n)]),
            SITE_COLUMN: rng.choice(sites, n),
        }
    )


def _earlier_rules(config: dict) -> dict:
    """Return a table's merge rules in the form that the reference reads."""

    def item(strategy: str | dict) -> dict:
        if isinstance(strategy, str):
            return {f"take_{strategy}": {}}
        ((name, settings),) = strategy.items()
        if name == "first_of":  # It was top_ordinal, which listed the best value last
            ((column, values),) = settings.items()
            scale = values[::-1]
            return {"take_top_ordinal": {"column": column, "scale": scale}}
        if isinstance(settings, str):
            settings = {"column": settings}
        return {f"take_{name}": settings}

    def rule(settings: dict) -> dict:
        drop = {"drop": True} if "drop_after_merge" in settings else {}
        if "prefer" in settings:
            return {"rank_by": [item(s) for s in settings["prefer"]]} | drop
        if "same_row_as" in settings:
            return {"tether": settings["same_row_as"]}
        return drop

    def part(settings: dict) -> dict:
        return {"column": {c: rule(r) for c, r in settings["columns"].items()}}

    if "columns" in config:
        return {"primary_key": config["primary_key"], **part(config)}
    parts = {value: part(spec) for value, spec in config["partitions"].items()}
    return config | {"partitions": parts}


class TestAgainstReference:
    """Merge, compared with pprl's earlier merge, which worked one group at a time."""

    @pytest.mark.parametrize("seed", range(8))
    def test_same_rows(self, seed: int) -> None:
        """On random tables and rules, merge keeps the same values as the reference.

        The tables are simple or partitioned.
        """
        rng = np.random.default_rng(seed)
        sites = ["site_a", "site_b", "site_c"][: int(rng.integers(2, 4))]
        order = list(rng.permutation(sites))
        table = _random_table(rng, sites)
        key = ["person_id", "visit"]
        if seed % 2:  # A simple table, without the partition column
            table = table.drop(columns="kind")
            config = {"primary_key": key, "columns": _random_rules(rng)}
        else:
            config = {
                "primary_key": [*key, "kind"],
                "partition_by": "kind",
                "partitions": {k: {"columns": _random_rules(rng)} for k in "abc"},
            }
        merged, _ = merge_table(table, config, order, "person_id")
        expected = merge_reference.merge_table(
            table, _earlier_rules(config), order, "person_id"
        )
        pd.testing.assert_frame_equal(  # Compare text: pandas may infer other types
            merged.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
        )


def _rows(*rows: tuple[str, ...]) -> pd.DataFrame:
    """Make a table's rows from every site, each (person, site, score, date, note)."""
    columns = [GROUP_COLUMN, SITE_COLUMN, "score", "date", "note"]
    return pd.DataFrame([dict(zip(columns, row, strict=True)) for row in rows])


_RULES = {
    "primary_key": ["person_id"],
    "columns": {
        "score": {
            "prefer": [
                {"latest": "date"},
                {"highest": "score"},
            ]
        },
        "date": {"same_row_as": "score"},
        "note": {"same_row_as": "score"},
    },
}


class TestMergeReport:
    """What merge reports about each table."""

    def test_counts(self) -> None:
        """Each column's counts are what merge did.

        They count the merged rows where the sites differed, and what decided each, the
        site values that were not kept, and the merged rows with no value.
        """
        df = _rows(
            ("1", "site_a", "5", "2024-01-01", "x"),  # Older date: not kept
            ("1", "site_b", "7", "2024-02-01", "x"),
            ("2", "site_a", "3", "2024-01-01", "y"),  # Same date: score decides
            ("2", "site_b", "4", "2024-01-01", ""),
            ("3", "site_a", "6", "", "z"),  # No dates to compare: site order decides
            ("3", "site_b", "8", "", "z"),
            ("4", "site_a", "2", "2024-03-01", "w"),  # The sites agree
            ("4", "site_b", "2", "2024-03-01", "w"),
            ("5", "site_b", "", "", ""),  # No value at all
        )
        _, report = merge_table(df, _RULES, ["site_a", "site_b"], "person_id")
        [part] = report.values()
        assert (part.rows_in, part.rows_out) == (9, 5)
        score, date, note = (part.columns[c] for c in ("score", "date", "note"))
        assert (score.conflicts, score.changed, score.empty) == (3, 3, 1)
        assert score.decided == {
            ("latest", "date"): 1,
            ("highest", "score"): 2,
        }, "score 6 and 8: no date, so highest decides"
        assert score.lead is None
        assert note.lead == "score"
        assert (date.conflicts, date.changed, date.empty) == (1, 1, 2)
        assert (note.conflicts, note.changed, note.empty) == (0, 1, 2), (
            "person 2's note comes from site_b's row, which has none: one value "
            "and an empty one do not differ, but the value is not kept"
        )

    def test_decided_by_sites(self) -> None:
        """A tie under every strategy is decided by the order of the sites.

        If the values differ, it is counted that way.
        """
        df = _rows(
            ("1", "site_a", "5", "2024-01-01", "x"),
            ("1", "site_b", "5", "2024-01-01", "y"),
        )
        merged, report = merge_table(df, _RULES, ["site_b", "site_a"], "person_id")
        assert merged["note"].tolist() == ["y"], "site_b is first"
        note = report[None].columns["note"]
        assert (note.conflicts, note.changed) == (1, 1)
        assert report[None].columns["score"].conflicts == 0, "the scores agree"

    @pytest.mark.parametrize("seed", range(10))
    def test_site_order_decides_only_its_rows(self, seed: int) -> None:
        """If the sites are in reverse, only the rows that their order decided change.

        The value of a column with a strategy changes only in rows that were counted as
        decided by the order of the sites.
        """
        rng = np.random.default_rng(seed)
        table = _random_table(rng, ["site_a", "site_b"]).drop(columns="kind")
        config = {"primary_key": ["person_id", "visit"], "columns": _random_rules(rng)}
        first, report = merge_table(table, config, ["site_a", "site_b"], "person_id")
        second, _ = merge_table(table, config, ["site_b", "site_a"], "person_id")
        for column, counts in report[None].columns.items():
            if counts.lead:
                continue
            by_sites = counts.decided.get((BY_SITES, None), 0)
            differ = int((first[column] != second[column]).sum())
            assert differ <= by_sites, (column, differ, by_sites)

    def test_no_lead_value_ranks_every_row(self) -> None:
        """A group with no value in the lead column still has a winning row.

        The strategy on another column chooses it, and every column that follows takes
        its value from that row. The report counts the merged row.
        """
        df = _rows(
            ("1", "site_a", "", "2024-01-01", "x"),
            ("1", "site_b", "", "2024-02-01", "y"),  # Later date: wins
        )
        merged, report = merge_table(df, _RULES, ["site_a", "site_b"], "person_id")
        assert merged[["score", "date", "note"]].to_numpy().tolist() == [
            ["", "2024-02-01", "y"]
        ]
        assert report[None].columns["score"].no_lead == 1
        assert inconsistency(merged, ["person_id"], report) is None

    def test_no_lead_value_ties_go_to_the_first_site(self) -> None:
        """If there is nothing else to compare, the first site's row wins."""
        df = _rows(
            ("1", "site_a", "", "", "x"),
            ("1", "site_b", "", "", "y"),
        )
        merged, report = merge_table(df, _RULES, ["site_b", "site_a"], "person_id")
        assert merged["note"].tolist() == ["y"]
        assert report[None].columns["score"].no_lead == 1

    def test_one_site_keeps_its_row(self) -> None:
        """A person at one site keeps every value, even if the lead column is empty."""
        df = _rows(("1", "site_a", "", "2024-01-01", "x"))
        merged, report = merge_table(df, _RULES, ["site_a", "site_b"], "person_id")
        assert merged[["score", "date", "note"]].to_numpy().tolist() == [
            ["", "2024-01-01", "x"]
        ]
        score, note = report[None].columns["score"], report[None].columns["note"]
        assert (score.no_lead, note.changed, note.empty) == (0, 0, 0)
        assert inconsistency(merged, ["person_id"], report) is None

    def test_rows_with_a_lead_value_win(self) -> None:
        """A row with a value in the lead column wins over a row without one.

        The other row's later date does not count.
        """
        df = _rows(
            ("1", "site_a", "", "2024-03-01", "x"),
            ("1", "site_b", "5", "2024-01-01", "y"),
        )
        merged, report = merge_table(df, _RULES, ["site_a", "site_b"], "person_id")
        assert merged[["score", "date", "note"]].to_numpy().tolist() == [
            ["5", "2024-01-01", "y"]
        ]
        assert report[None].columns["score"].no_lead == 0

    def test_no_lead_value_in_partitions_and_dropped_leads(self) -> None:
        """The same is so in each partition, and for a lead column that is dropped."""
        df = pd.DataFrame(
            {
                GROUP_COLUMN: ["1", "1", "1", "1"],
                SITE_COLUMN: ["site_a", "site_b", "site_a", "site_b"],
                "kind": ["a", "a", "b", "b"],
                "score": ["", "", "", "3"],
                "date": ["2024-01-01", "2024-02-01", "2024-05-01", "2024-01-01"],
                "note": ["x", "y", "z", "w"],
            }
        )
        columns = {
            "score": {"prefer": [{"latest": "date"}], "drop_after_merge": True},
            "date": {"same_row_as": "score"},
            "note": {"same_row_as": "score"},
        }
        config = {
            "primary_key": ["person_id", "kind"],
            "partition_by": "kind",
            "partitions": {"a": {"columns": columns}, "b": {"columns": columns}},
        }
        merged, report = merge_table(df, config, ["site_a", "site_b"], "person_id")
        assert "score" not in merged.columns
        assert merged[["kind", "date", "note"]].to_numpy().tolist() == [
            ["a", "2024-02-01", "y"],  # No score: the later date wins
            ["b", "2024-01-01", "w"],  # The row with a score wins
        ]
        assert inconsistency(merged, ["person_id", "kind"], report) is None

    @pytest.mark.parametrize(
        ("check", "counts"),
        [
            ("rows", {"rows_out": 10}),
            ("conflicts", {"conflicts": 4}),
            ("changed", {"changed": 3}),
            ("changed", {"changed": 3, "empty": 1, "lead": "date"}),
            ("sites", {"site_twice": 1}),
            ("empty", {"empty": 4}),
            ("decided", {"decided": {"x": 1}}),
        ],
    )
    def test_checks(self, check: str, counts: dict) -> None:
        """Merge's checks of its own counts find each impossible count."""
        counts = dict(counts)  # The parameter is shared by every run of the test.
        rows = {k: counts.pop(k) for k in ("rows_out", "site_twice") if k in counts}
        part = PartCounts(
            rows_in=5,
            rows_out=rows.get("rows_out", 3),
            site_twice=rows.get("site_twice", 0),
            columns={},
        )
        part.columns["score"] = ColumnCounts(counts.pop("lead", None), **counts)
        result = pd.DataFrame({"person_id": ["1", "2", "3"]})
        found = inconsistency(result, ["person_id"], {None: part})
        assert found == msg.MERGE_CHECKS[check](column="score")
        repeated = pd.DataFrame({"person_id": ["1", "1"]})
        assert inconsistency(repeated, ["person_id"], {}) == msg.MERGE_CHECKS["key"]()

    def test_failed_check_writes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed check stops merge before it writes anything.

        It also asks the user to send the log.
        """
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        case.table("scores", "site_a", study_id="p1", score="5")
        case.table("scores", "site_b", study_id="p2", score="9")
        monkeypatch.setattr(_merge, "inconsistency", lambda *_: "a test's fault")
        rc = case.run({"scores": by_person({"score": ranked("highest", "score")})})
        assert rc == 1
        assert not (tmp_path / "output").exists()

    def test_logged(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Merge logs the order of the sites and each table's counts, and shows neither.

        For each table, it logs the rows in and out, and each column's counts across its
        partitions.
        """
        case = MergeCase(tmp_path).link(*ONE_PERSON)
        for site, study_id, value in (("site_a", "p1", "5"), ("site_b", "p2", "9")):
            case.table(
                "labs",
                site,
                study_id=[study_id] * 2,
                test=["a", "b"],
                value=[value] * 2,
            )
        rule = {"columns": {"value": ranked("highest", "value")}}
        log = tmp_path / "merge.log"
        with _log.run_log(log, "merge", "pprl merge"):
            rc = case.run(
                {
                    "labs": {
                        "primary_key": ["person_id", "test"],
                        "partition_by": "test",
                        "partitions": {"a": rule, "b": rule},
                    }
                }
            )
        output = strip_ansi(capsys.readouterr().out)
        assert rc == 0, output
        logged = read_text(log)
        order = msg.MERGE_SITE_ORDER(sites="site_a, site_b")
        counts = msg.MERGE_TABLE_REPORT(table="labs", rows_in=4, rows_out=2)
        for message in (order, counts):
            assert shows(message, logged), logged
            assert not shows(message, output), output
        assert "value: 2 merged rows where the sites differed (2 by highest" in (
            logged
        ), logged


def _at_sites(case: MergeCase, table: pd.DataFrame) -> MergeCase:
    """Give ``case`` each site's rows of a random table, and the linkages.

    Each person has the same study_id at every site. The linkages have every person with
    records at more than one site.
    """
    for site in case.sites:
        rows = table[table[SITE_COLUMN] == site]
        renamed = rows.drop(columns=SITE_COLUMN).rename(
            columns={GROUP_COLUMN: "study_id"}
        )
        case.table("visits", site, renamed)
    at_sites = table.groupby(GROUP_COLUMN)[SITE_COLUMN].unique()
    return case.link(
        *(
            (str(person), site, str(person))
            for person, found in at_sites.items()
            if len(found) > 1
            for site in found
        )
    )


class TestBuckets:
    """Merging in buckets of people."""

    @pytest.mark.slow
    @pytest.mark.parametrize("seed", range(4))
    def test_same_as_one_bucket(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
    ) -> None:
        """Merging in buckets of people gives the same table as merging in one bucket.

        With a few rows in each bucket, the rows, their order and the report are the
        same.
        """
        rng = np.random.default_rng(seed)
        sites = ["site_a", "site_b"]
        table = _random_table(rng, sites)
        key = ["person_id", "visit"]
        if seed % 2:  # A simple table, without the partition column
            table = table.drop(columns="kind")
            config = {"primary_key": key, "columns": _random_rules(rng)}
        else:
            config = {
                "primary_key": [*key, "kind"],
                "partition_by": "kind",
                "partitions": {k: {"columns": _random_rules(rng)} for k in "abc"},
            }
        # pprl hash refuses two rows of a site with the same primary key.
        key = [GROUP_COLUMN if c == "person_id" else c for c in config["primary_key"]]
        table = table.drop_duplicates([*key, SITE_COLUMN])
        case = _at_sites(MergeCase(tmp_path, sites), table)
        merged = {}
        for buckets, rows in (("one", 10**9), ("many", 7)):
            monkeypatch.setattr(_merge, "BUCKET_ROWS", rows)
            monkeypatch.setattr(
                _merge.secrets, "SystemRandom", lambda: random.Random(seed)
            )
            assert case.run({"visits": config}, output=buckets) == 0
            merged[buckets] = read_text(case.unlocked(buckets) / "visits.csv")
            assert not list(tmp_path.glob(".tmp.*")), "No working file is left"
        assert merged["one"] == merged["many"]
        assert len(case.output("visits", "many")) > 0
        assert len(table) > 7, "Many buckets"


def _polluted(rng: np.random.Generator, table: pd.DataFrame) -> pd.DataFrame:
    """Return ``table`` with a share of values that pprl hash would refuse.

    They are values that merge's strategies cannot compare, primary key values that are
    empty, and partition values that no rule names.
    """
    bad = {
        "score": ["x", "1,5"],
        "date": ["2024-13-01", "soon"],
        "level": ["unknown"],
        "visit": [""],
        "kind": ["d"],
        GROUP_COLUMN: [""],
    }
    table = table.copy()
    for column, values in bad.items():
        if column in table:
            hit = rng.random(len(table)) < 0.1
            table.loc[hit, column] = rng.choice(values, int(hit.sum()))
    return table


def _accepted(rows: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Keep the ``rows`` that pprl hash accepts, as a site that fixed its export would.

    Leave out a row that lacks what merge needs, and then every row whose primary key
    another row has.
    """
    bad = pd.Series(data=False, index=rows.index)
    for requirement in _rules.requirements(settings):
        bad |= requirement.bad(rows)
    rows = rows[~bad]
    return rows[~_rules.repeats_key(settings, rows)]


class TestAcceptedData:
    """Merge merges whatever pprl hash accepts at every site."""

    @pytest.mark.parametrize("seed", range(8))
    def test_accepted_rows_merge(self, tmp_path: Path, seed: int) -> None:
        """Rows that pass every check of pprl hash, at every site, merge.

        Each site's rows are drawn with values that merge cannot compare, empty and
        repeated primary keys, and partition values that no rule names. Each site keeps
        the rows that pprl hash accepts. Merge refuses none of them, whatever the merge
        rules are.
        """
        rng = np.random.default_rng(seed)
        sites = ["site_a", "site_b", "site_c"]
        drawn = _polluted(rng, _random_table(rng, sites))
        key = ["person_id", "visit"]
        if seed % 2:  # A simple table, without the partition column
            drawn = drawn.drop(columns="kind")
            config = {"primary_key": key, "columns": _random_rules(rng)}
        else:
            config = {
                "primary_key": [*key, "kind"],
                "partition_by": "kind",
                "partitions": {k: {"columns": _random_rules(rng)} for k in "abc"},
            }
        settings = _project.site_tables({"visits": config | {"keep": []}})["visits"]
        no_keys = _rules.keys_from({}.__getitem__)  # No rule looks in another table
        accepted = []
        for site in sites:
            rows = drawn[drawn[SITE_COLUMN] == site].drop(columns=SITE_COLUMN)
            rows = _accepted(rows.rename(columns={GROUP_COLUMN: "person_id"}), settings)
            assert _rules.violations(settings, rows, no_keys) == 0, site
            accepted.append(
                rows.rename(columns={"person_id": GROUP_COLUMN}).assign(
                    **{SITE_COLUMN: site}
                )
            )
        table = pd.concat(accepted)
        assert 0 < len(table) < len(drawn), "Some rows are refused, and some kept"
        case = _at_sites(MergeCase(tmp_path, sites), table)
        assert case.run({"visits": config}) == 0
        assert len(case.output("visits")) > 0
