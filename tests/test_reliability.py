"""Test reliability.

These tests verify that commands produce consistent, deterministic output,
and that each command's output is a valid input to the next.

The PPRL test cases (exact, capitalization, missing, typos, shuffled,
disjoint) are small synth scenarios, one config file per case. Each case
runs through synth, then hash, then link. Synth output is compared with
stored files (regenerate them with UPDATE_FIXTURES=1). Linkage results are
checked against the scenario's ground truth: matching records share a
person_id. The example scenarios are also compared with stored output, and
generated histories are checked to be split between sites as their
scenario says.
"""

import contextlib
import errno
import re
import shutil
import signal
import sys
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Never
from unittest import mock

import pandas as pd
import pytest
import yaml
from bitarray import bitarray

from pprl_kit import (
    _hash,
    _inputs,
    _link,
    _pack,
    _patients,
    _pprl_file,
    _project,
    _ui,
    _wording,
)
from pprl_kit import _messages as msg
from pprl_kit._encoding import (
    FILL_MAX,
    HASH_LENGTH_MAX,
    HASH_LENGTH_MIN,
    RECORD_SALT_LENGTH_MAX,
    after_folding,
    check_settings,
    hash_from_text,
    hash_text,
    settle,
)
from pprl_kit._hash import hash_all
from pprl_kit._inputs import (
    check_hash_files,
    checked_hash_files,
)
from pprl_kit._io import (
    for_writing_together,
    read_csv_frame,
    read_text,
    write_csv_frame,
    write_text,
)
from pprl_kit._link import _candidate_pairs, _comparing
from pprl_kit._merge_rules import STRATEGIES
from pprl_kit._project import site_tables
from pprl_kit._rules import in_order
from pprl_kit._schema import MOST_FIELDS, field_problems
from pprl_kit._shared import GROUP_ID, PERSON_KEY, STUDY_ID, WORKING_COLUMNS, Member
from pprl_kit._workers import worker_pool
from tests.helpers import (
    CONFIG_DIR,
    EXAMPLES_DIR,
    EXPECTED_DIR,
    HASHING,
    LINKAGE,
    PROJECT_SETTINGS,
    SITE_TABLES,
    SITES,
    SYNTH_FIELDS,
    SYNTH_ID,
    SYNTH_SECRET,
    assert_folder_matches,
    assert_output_matches,
    assert_text_matches,
    call_kwargs,
    files_in,
    folded_hashing,
    groups_of,
    hash_both_sites,
    hash_records,
    hash_rows,
    hashed_field,
    linkage_names,
    linked_records,
    log_facts,
    log_of,
    make_workspace,
    members,
    packed_tables,
    person_keyed,
    provenance,
    run_in,
    run_scenario,
    said,
    salt_fields,
    save_public_keys,
    sent_hashes,
    shows,
    strip_ansi,
    synthesize_exports,
    synthesize_patients,
    synthesize_sites,
    two_site_scenario,
    write_again,
    write_bundle,
    write_linkage,
    write_records,
    write_yaml,
    written,
)
from tools.metrics import count_true_pairs, precision_recall
from tools.synth import synthesize
from tools.synth.clinical_modules import MODULE_CONCEPTS, MODULES
from tools.synth.omop_cdm import OMOP_TABLES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from pprl_kit._encoding import Encoding
    from pprl_kit._wording import Message
    from tests.helpers import Said

# Each test case, and the threshold its linkage runs at.
CASES = {
    "exact": 0.975,
    "caps_full": 0.975,
    "missing_heavy": 0.80,
    "typo_heavy": 0.80,
    "shuffled": 0.975,
    "disjoint": 0.975,
}


def _with_pipeline(case: str) -> pytest.MarkDecorator:
    """Run a test on the worker that runs ``case`` through the pipeline fixture.

    Each worker runs a case through the pipeline the first time one of its
    tests asks for it, so the tests of one case share one run this way.
    """
    return pytest.mark.xdist_group(f"pipeline_{case}")


# CASES as test parameters, each run with the other tests of its case.
CASE_PARAMS = [pytest.param(case, marks=_with_pipeline(case)) for case in CASES]
# Each example scenario (in examples/scenarios), and the folder its dataset is
# written to and stored under (in expected/examples).
EXAMPLE_OUTPUTS = {
    "boston": "boston_output",
    "linkage_3_sites.yml": "linkage_3_sites",
    "histories_3_sites.yml": "histories_3_sites",
}
# Cases whose sites record every shared individual identically, apart from
# letter case and row order. Linkage must find exactly the true pairs.
CLEAN_CASES = ("exact", "caps_full", "shuffled")
# The minimum (precision, recall) that each case with noisy records must reach
# at its threshold. They are set a little below what pprl reached when they
# were chosen (2026-10-27: precision 1.00 for every case; recall 0.93 with
# missing values and 1.00 with typos). This way a change that links worse is
# caught.
CRITERIA = {
    "missing_heavy": (0.95, 0.85),
    "typo_heavy": (0.95, 0.95),
}
PATIENT_COLUMNS = ["person_id", "name", "city", "state", "zip", "dob"]
# Any modules would do. These ones write conditions and measurements.
HISTORY_MODULES = ("hypertension", "blood_pressure", "fobt", "fit_dna")

# Person-level tables that hold events, as opposed to rows synth builds itself.
EVENT_TABLES = [
    table
    for table in OMOP_TABLES
    if table.is_person_level
    and table.name not in ("person", "observation_period", "visit_occurrence")
]


def _run_case(folder: Path, case: str) -> tuple[Path, list[str], pd.DataFrame]:
    """Run a test case through synth, hash and link in ``folder``.

    Each site's patient file is hashed as pprl hash hashes it, but with
    its person_ids as study_ids. This keeps the
    hashes and linkage the same every time, and the person_ids give the
    ground truth.

    Return the dataset folder, the hash file names and the records that link
    (see linked_records).
    """
    shutil.copy(CONFIG_DIR / f"synth_{case}.yml", folder)
    rc = synthesize(f"synth_{case}.yml", **call_kwargs(folder))
    assert rc == 0, f"{case}: synth returned {rc}"

    hash_config = yaml.safe_load(read_text(CONFIG_DIR / "hash.yml"))
    hashes = []
    for site in SITES:
        output = f"{case}_{site}.hashes.pprl"
        records = f"{case}_{site}.records.csv"
        patients = read_csv_frame(folder / f"synth_{case}/{site}/patients.csv")
        write_records(patients, folder / records)
        rc = hash_records(
            patients=records,
            output=output,
            provenance=provenance(site),
            **hash_config,
            **call_kwargs(folder),
        )
        assert rc == 0, f"{case}: hash {site} returned {rc}"
        hashes.append(output)

    outputs = [f"{case}_{site}.linkage.pprl" for site in SITES]
    rc = _link.link(
        hashes=hashes,
        threshold=CASES[case],
        outputs=outputs,
        sites=list(SITES),
        provenance=provenance(),
        **call_kwargs(folder),
        summary=False,
        delete_hashes=False,
        delete_key=False,
        linkage_files=True,
    )
    assert rc == 0, f"{case}: link returned {rc}"
    linked = linked_records([_pprl_file.read(folder / o) for o in outputs])
    return folder / f"synth_{case}", hashes, linked


def _numbered(linked: pd.DataFrame) -> str:
    """Write the records that link as CSV text, with their groups numbered from 1.

    Group ids are drawn at random, so the groups are numbered in the order
    of their records, by site and then study_id, so that the text is the
    same on every run.
    """
    order = linked.assign(
        place=linked["site"].map(SITES.index), number=linked[STUDY_ID].astype(int)
    ).sort_values(["place", "number"])
    numbers = {group: str(n) for n, group in enumerate(order["group_id"].unique(), 1)}
    rows = order.assign(group_id=order["group_id"].map(numbers))
    rows = rows.sort_values(["group_id", "place"], key=lambda c: c.astype(int))
    return rows[["group_id", "site", STUDY_ID]].to_csv(index=False, lineterminator="\n")


@pytest.fixture(scope="module")
def pipeline(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str], tuple[Path, list[Path], pd.DataFrame]]:
    """Run each test case through synth, hash and link once per test module.

    Return a function that takes a case name and returns the case's dataset
    folder, hash file paths and the records that link.
    """
    folder = tmp_path_factory.mktemp("cases")
    runs = {}

    def run(case: str) -> tuple[Path, list[Path], pd.DataFrame]:
        if case not in runs:
            dataset, hashes, linkages = _run_case(folder, case)
            runs[case] = dataset, [folder / h for h in hashes], linkages
        return runs[case]

    return run


def _history_scenario(
    modules: Sequence[str] = HISTORY_MODULES, **overrides: object
) -> dict:
    """Make two sites whose individuals have generated histories from ``modules``."""
    scenario = {
        "seed": "histories",
        "sites": list(SITES),
        "outputs": ["omop", "patients"],
        "birth_years": [1925, 2020],
        "measurement_years": [2023, 2024],
        "generated_individuals": [
            {
                "sites": list(SITES),
                "count": 40,
                "modules": {module: {} for module in modules},
            }
        ],
    }
    scenario.update(overrides)
    return scenario


def _events(dataset: Path, site: str, individual_of: dict | None = None) -> list:
    """List every event at ``site`` as (person, table, start date, other columns).

    The list is sorted. Ids that synth numbers per site (the row's own id and
    its visit) are left out. ``individual_of`` maps the site's person_ids to
    individual ids.
    """
    events = []
    for table in EVENT_TABLES:
        df = read_csv_frame(dataset / site / "OMOP" / f"{table.name}.csv")
        people = (
            df["person_id"].map(individual_of) if individual_of else df["person_id"]
        )
        ids = {table.primary_key, "person_id", "visit_occurrence_id"}
        others = [column for column in df.columns if column not in ids]
        for person, (_, row) in zip(people, df.iterrows(), strict=True):
            start = row[table.start_date_column]
            events.append((person, table.name, start, tuple(row[others])))
    return sorted(events)


# Each limit on a setting: the block that holds it, changes to that block's
# test settings that are at the limit, and changes just past it.
LIMITS = {
    "fewest bits": (
        "hashing",
        {"bits": HASH_LENGTH_MIN},
        {"bits": HASH_LENGTH_MIN // 2},
    ),
    "most bits": ("hashing", {"bits": HASH_LENGTH_MAX}, {"bits": HASH_LENGTH_MAX * 2}),
    "least fill": ("hashing", {"fill": 0.01}, {"fill": 0}),
    "most fill": ("hashing", {"fill": FILL_MAX}, {"fill": FILL_MAX + 0.01}),
    "most folds": (
        "hashing",
        {"bits": HASH_LENGTH_MIN, "xor_folds": 0},
        {"bits": HASH_LENGTH_MIN, "xor_folds": 1},
    ),
    "shortest record salt": (
        "hashing",
        {"record_salt": {"field": "zip", "length": 1}},
        {"record_salt": {"field": "zip", "length": 0}},
    ),
    "longest record salt": (
        "hashing",
        {"record_salt": {"field": "zip", "length": RECORD_SALT_LENGTH_MAX}},
        {"record_salt": {"field": "zip", "length": RECORD_SALT_LENGTH_MAX + 1}},
    ),
    "lowest threshold": ("linkage", {"threshold": 0.0}, {"threshold": -0.01}),
    "highest threshold": ("linkage", {"threshold": 1.0}, {"threshold": 1.01}),
}


class TestReliability:
    """The pipeline gives the same results every time."""

    @pytest.mark.parametrize("case", CASE_PARAMS)
    def test_synth(
        self,
        pipeline: Callable[[str], tuple[Path, list[Path], pd.DataFrame]],
        case: str,
    ) -> None:
        """Each test-case scenario produces the same patient files every time."""
        dataset, _, _ = pipeline(case)
        for site in SITES:
            df = read_csv_frame(dataset / site / "patients.csv")
            assert list(df.columns) == PATIENT_COLUMNS, (
                f"{case}: unexpected patient file columns {list(df.columns)}"
            )
            assert len(df) == 100, f"{case}: expected 100 rows at {site}"
        assert_folder_matches(dataset, EXPECTED_DIR / "synth" / case)

    def test_same_hashes(self, tmp_path: Path) -> None:
        """The same records, hashed with the same secret, give the stored hashes.

        They match bit for bit. Hashing must not change with any library's
        release (bitarray, cryptography), so every site's hashes
        match whichever release each site installed. The records include
        names with accents and punctuation, and empty fields.
        """
        rows = pd.DataFrame(
            {
                "person_id": [str(i) for i in range(1, 7)],
                "name": [
                    "Jo O'Example",
                    "José Surname",
                    "Sam Last",
                    "",
                    "Anne-Marie Example",
                    "Li Last-Name",
                ],
                "city": ["Boston", "Salem", "Worcester", "Lowell", "", "Quincy"],
                "state": ["MA", "MA", "NH", "MA", "RI", ""],
                "zip": ["02101", "01970", "03031", "", "02903", "02169"],
                "dob": [
                    "1990-03-15",
                    "1985-12-01",
                    "",
                    "2001-07-04",
                    "1947-01-30",
                    "1999-02-28",
                ],
            }
        )
        write_records(rows, tmp_path / "site_a.records.csv")
        rc = hash_records(
            patients="site_a.records.csv",
            secret=SYNTH_SECRET,
            fields=SYNTH_FIELDS,
            output="site_a.hashes.pprl",
            hashing=HASHING,
            provenance=provenance("site_a"),
            **call_kwargs(tmp_path),
        )
        assert rc == 0
        hashes = members(tmp_path / "site_a.hashes.pprl", "hashes")
        write_text(
            tmp_path / "hashes.csv", hashes.to_csv(index=False, lineterminator="\n")
        )
        assert_output_matches(tmp_path / "hashes.csv", EXPECTED_DIR / "same_hashes.csv")

    @pytest.mark.parametrize("case", CASE_PARAMS)
    def test_hash(
        self,
        pipeline: Callable[[str], tuple[Path, list[Path], pd.DataFrame]],
        case: str,
    ) -> None:
        """Each site's patient file hashes into one hash per record."""
        dataset, hashes, _ = pipeline(case)
        for site, name in zip(SITES, hashes, strict=True):
            hash_file = _pprl_file.read(name, "hashes", site=site)
            df = hash_file.members["hashes"]
            assert list(df.columns) == ["study_id", "hash"], (
                f"{case}: unexpected hash columns {list(df.columns)}"
            )
            patients = read_csv_frame(dataset / site / "patients.csv")
            assert list(df["study_id"]) == list(patients["person_id"]), (
                f"{case}: hash rows do not follow the patient file at {site}"
            )

    @pytest.mark.parametrize("case", CASE_PARAMS)
    def test_link(
        self,
        pipeline: Callable[[str], tuple[Path, list[Path], pd.DataFrame]],
        case: str,
    ) -> None:
        """Linkage finds the true pairs, judged by the scenario's ground truth."""
        _, hashes, linkages = pipeline(case)
        n_true = count_true_pairs([members(h, "hashes") for h in hashes])
        if case == "disjoint":
            assert n_true == 0, "disjoint: sites should share no individual"
            assert len(linkages) == 0, "disjoint: nothing should link"
        else:
            assert n_true == 100, f"{case}: expected 100 true pairs"
            pr = precision_recall(linkages, n_true)
            if case in CLEAN_CASES:
                assert pr["precision"] == 1.0, (
                    f"{case}: expected every true pair and nothing else, "
                    f"got precision={pr['precision']:.3f}, "
                    f"recall={pr['recall']:.3f}"
                )
                assert pr["recall"] == 1.0, (
                    f"{case}: expected every true pair and nothing else, "
                    f"got precision={pr['precision']:.3f}, "
                    f"recall={pr['recall']:.3f}"
                )
            else:
                precision, recall = CRITERIA[case]
                assert pr["precision"] >= precision, (
                    f"{case}: precision {pr['precision']:.3f} < {precision}"
                )
                assert pr["recall"] >= recall, (
                    f"{case}: recall {pr['recall']:.3f} < {recall}"
                )
        for group_id, group in linkages.groupby("group_id"):
            assert group["site"].is_unique, f"{case}: group {group_id} repeats a site"
        assert_text_matches(
            _numbered(linkages), EXPECTED_DIR / f"link_{case}.csv", "output"
        )

    @_with_pipeline("exact")
    def test_long_steps_say_how_to_stop(
        self,
        pipeline: Callable[[str], tuple[Path, list[Path], pd.DataFrame]],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A step that may take a while says how to stop it with Ctrl+C.

        Link also says roughly how long it will take. A short step says
        neither.
        """
        _, hashes, _ = pipeline("exact")

        def link(output: str) -> str:
            rc = _link.link(
                hashes=[h.name for h in hashes],
                threshold=CASES["exact"],
                outputs=[f"{site}.{output}" for site in SITES],
                sites=list(SITES),
                provenance=provenance(),
                **call_kwargs(hashes[0].parent, output_folder=tmp_path),
                summary=False,
                delete_hashes=False,
                delete_key=False,
                linkage_files=True,
            )
            assert rc == 0
            return strip_ansi(capsys.readouterr().out)

        capsys.readouterr()
        short = link("short.pprl")
        assert not shows(msg.STOPPABLE, short)
        assert "pairs of records" not in short
        monkeypatch.setitem(_ui.STOPPABLE_FROM, "link", 1)
        long = link("long.pprl")
        assert shows(msg.STOPPABLE, long), long

    @_with_pipeline("typo_heavy")
    def test_parallel_linkage(
        self, pipeline: Callable[[str], tuple[Path, list[Path], pd.DataFrame]]
    ) -> None:
        """Linkage in chunks and processes finds the same pairs, in the same order.

        The pairs match those of one chunk in this process. The progress bar
        counts each comparison once, whatever the chunks.
        """
        _, hashes, _ = pipeline("typo_heavy")
        clks = [
            [hash_from_text(c) for c in members(h, "hashes")["hash"]] for h in hashes
        ]
        sizes = [len(c) for c in clks]
        with _comparing(clks, 1) as compare:
            expected = _candidate_pairs(compare, sizes, 0.7, chunk_comparisons=10**9)
        assert len(expected[0]) > 100, "The test needs many candidate pairs"
        for workers, chunk in ((1, 1_000), (2, 1_000)):
            with (
                _comparing(clks, workers, min_comparisons=0) as compare,
                _ui.progress("link", ((msg.STEP_COMPARING, 1),)),
            ):
                _ui.add_work(_link.comparisons(sizes))
                found = _candidate_pairs(compare, sizes, 0.7, chunk_comparisons=chunk)
            case = f"{workers} worker(s), chunks of {chunk}"
            assert list(found[0]) == list(expected[0]), case
            assert [list(a) for a in found[1]] == [list(a) for a in expected[1]], case
            assert [list(a) for a in found[2]] == [list(a) for a in expected[2]], case

    def test_accepted_settings_hash(self) -> None:
        """Every number of bits and of folds that the checks accept can be hashed.

        Folded, a hash keeps at least the fewest bits a hash may have, and one
        fold more is refused. Numbers of bits that are not a power of 2 or are
        too many are refused, by the checks and by hashing itself. Too few
        are refused by the checks.
        """
        rows = pd.DataFrame({STUDY_ID: ["1"], "name": ["XQ ZV"]})
        fields = {"name": hashed_field(1)}

        def problems(length: int, folds: int) -> list:
            ctx = _ui.ValidationContext()
            settings = HASHING | {"bits": length, "xor_folds": folds}
            check_settings(ctx, settings, [fields])
            return ctx.rows

        lengths = [2**power for power in range(6, 17)]
        assert lengths[0] == HASH_LENGTH_MIN
        assert lengths[-1] == HASH_LENGTH_MAX
        for length in lengths:
            folds = 0
            while folds < length.bit_length() and not problems(length, folds + 1):
                folds += 1
            settled = settle(fields, HASHING | {"bits": length, "xor_folds": folds})
            (clk,) = hash_all(rows, SYNTH_SECRET, settled, workers=1)
            assert len(clk) == length >> folds == HASH_LENGTH_MIN
        assert problems(HASH_LENGTH_MIN // 2, 0)
        for length in (1000, HASH_LENGTH_MAX * 2):
            assert problems(length, 0), length
            settled = settle(fields, HASHING | {"bits": length})
            with pytest.raises(ValueError, match="power of 2"):
                hash_all(rows, SYNTH_SECRET, settled, workers=1)

    @pytest.mark.parametrize(("block", "at", "past"), LIMITS.values(), ids=LIMITS)
    def test_limits(self, block: str, at: dict, past: dict) -> None:
        """A setting at its limit is accepted, and one just past it is refused."""

        def problems(changes: dict) -> list:
            ctx = _ui.ValidationContext()
            if block == "hashing":
                check_settings(ctx, HASHING | changes, [salt_fields("zip")])
            else:
                _project._check_linkage(ctx, LINKAGE | changes)
            return ctx.rows

        assert problems(at) == []
        assert problems(past) != []

    def test_most_fields(self) -> None:
        """A record with the most fields can be hashed, and every field counts."""
        names = [f"field_{n}" for n in range(MOST_FIELDS)]
        fields = {name: hashed_field(1 / MOST_FIELDS) for name in names}
        assert field_problems(fields) == []
        rows = pd.DataFrame("XQ ZV", index=range(MOST_FIELDS + 1), columns=names)
        for place, name in enumerate(names):
            rows.loc[place, name] = "WK JB"
        settled = settle(fields, HASHING | {"bits": 4096})
        clks = hash_all(rows, SYNTH_SECRET, settled, workers=1)
        assert len({clk.tobytes() for clk in clks}) == len(rows)

    def test_parallel_hashing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hashing in chunks, in one process or several, gives the same hashes.

        The hashes match, in the same order, those of one chunk in this
        process, and those that pprl hash stores.
        """
        assert synthesize_patients(tmp_path, n=50) == 0
        hashed = {}

        def recorded(
            rows: pd.DataFrame,
            secret: str,
            settled: Encoding,
            workers: int | None = None,
            chunk_rows: int = _hash.HASH_CHUNK_ROWS,
        ) -> list:
            hashed.update(rows=rows, secret=secret, settled=settled)
            return hash_all(rows, secret, settled, workers, chunk_rows)

        monkeypatch.setattr("pprl_kit._hash.hash_all", recorded)
        rc = hash_records(
            patients="site_a.records.csv",
            secret=SYNTH_SECRET,
            fields=SYNTH_FIELDS,
            output="site_a.hashes.pprl",
            hashing=HASHING,
            provenance=provenance("site_a"),
            **call_kwargs(tmp_path),
        )
        assert rc == 0
        rows, secret, settled = hashed["rows"], hashed["secret"], hashed["settled"]
        expected = hash_all(rows, secret, settled, workers=1)
        assert len(expected) == 50
        for workers in (1, 2):
            actual = hash_all(rows, secret, settled, workers=workers, chunk_rows=7)
            assert actual == expected, f"{workers} worker(s)"
        stored = members(tmp_path / "site_a.hashes.pprl", "hashes")["hash"]
        assert [hash_from_text(c) for c in stored] == expected

    def test_workers_leave_ctrl_c(self) -> None:
        """Worker processes ignore Ctrl+C, so that only pprl reports it.

        The main process still receives it.
        """
        before = signal.getsignal(signal.SIGINT)
        with worker_pool(1) as run:
            [handler] = run(signal.getsignal, [signal.SIGINT])
            if hasattr(signal, "pthread_sigmask"):  # Not available on Windows
                [blocked] = run(signal.pthread_sigmask, [signal.SIG_BLOCK], [()])
                assert signal.SIGINT in blocked, (
                    "Blocked from the start, before the worker imports pprl"
                )
        assert handler == signal.SIG_IGN
        if hasattr(signal, "pthread_sigmask"):
            assert signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, ())
        assert signal.getsignal(signal.SIGINT) == before

    @pytest.mark.parametrize(
        ("platform", "requested", "opened"),
        [("win32", 64, 61), ("win32", 4, 4), ("linux", 64, 64), ("darwin", 64, 64)],
    )
    def test_many_processors(
        self,
        monkeypatch: pytest.MonkeyPatch,
        platform: str,
        requested: int,
        opened: int,
    ) -> None:
        """A computer with many processors can open a pool of workers.

        Python itself refuses a pool that is too large for Windows. No
        worker process starts here, because the pool is given no work.
        """
        if sys.platform == "win32" and platform != "win32":
            pytest.skip("A pool for Linux or macOS cannot be opened on Windows.")
        pool = mock.Mock(wraps=ProcessPoolExecutor)
        monkeypatch.setattr("pprl_kit._workers.ProcessPoolExecutor", pool)
        monkeypatch.setattr(sys, "platform", platform)
        with worker_pool(requested):
            pass
        assert pool.call_args.kwargs["max_workers"] == opened

    def test_exact_columns(self, tmp_path: Path) -> None:
        """Every file holds exactly the columns its command writes.

        A hash file holds study_id and hash, even when the records have a
        column that is not declared.
        """
        assert synthesize_patients(tmp_path, n=20, records=False) == 0
        assert synthesize_patients(tmp_path, n=20) == 0
        rc = hash_records(
            patients="site_a.records.csv",
            secret=SYNTH_SECRET,
            fields=SYNTH_FIELDS,
            output="site_a.hashes.pprl",
            hashing=HASHING,
            provenance=provenance("site_a"),
            **call_kwargs(tmp_path),
        )
        assert rc == 0
        hashes = members(tmp_path / "site_a.hashes.pprl", "hashes")
        assert list(hashes.columns) == ["study_id", "hash"]

        raw = read_csv_frame(tmp_path / "patients.csv")
        write_records(raw.assign(ward="7"), tmp_path / "extra.records.csv")
        rc = hash_records(
            patients="extra.records.csv",
            secret=SYNTH_SECRET,
            fields=SYNTH_FIELDS,
            output="new.hashes.pprl",
            hashing=HASHING,
            provenance=provenance("site_a"),
            **call_kwargs(tmp_path),
        )
        assert rc == 0
        hashes = members(tmp_path / "new.hashes.pprl", "hashes")
        assert list(hashes.columns) == ["study_id", "hash"]

    def test_hashes_of_uneven_length(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Link refuses a hash file whose hashes differ in length.

        pprl hash never writes one. Link stops with a message, not a crash,
        and writes nothing.
        """
        for site, bits in {"site_a": (64, 128), "site_b": (64, 64)}.items():
            rows = pd.DataFrame(
                {
                    STUDY_ID: ["1", "2"],
                    "hash": [hash_text(bitarray("1" * n)) for n in bits],
                }
            )
            _pprl_file.write(
                tmp_path / f"{site}.hashes.pprl",
                "hashes",
                {"hashes": rows},
                provenance=provenance(site),
            )
        before = files_in(tmp_path)
        capsys.readouterr()
        rc = _link.link(
            hashes=[f"{site}.hashes.pprl" for site in SITES],
            threshold=0.9,
            outputs=linkage_names(),
            **call_kwargs(tmp_path),
            provenance=provenance(),
            summary=False,
            delete_hashes=False,
            delete_key=False,
            linkage_files=True,
        )
        assert rc == 1
        shown = capsys.readouterr()
        output = shown.out + shown.err
        assert shows(msg.HASHES_UNEVEN, output), output
        assert shows("site_a.hashes.pprl has hashes of different", output), output
        assert files_in(tmp_path) == before, "Nothing is written"

    @pytest.mark.parametrize(
        ("outputs", "says"),
        [
            (
                "site_a.linkage.pprl",
                said(msg.LINK_OUTPUTS_NOT_LIST, value="site_a.linkage.pprl"),
            ),
            (
                ["site_a.linkage.pprl"],
                said(msg.LINK_OUTPUTS_NOT_LIST, value="[site_a.linkage.pprl]"),
            ),
            (
                ["../site_a.linkage.pprl", "site_b.linkage.pprl"],
                said(msg.NAME_OUTSIDE, what="`outputs`"),
            ),
        ],
        ids=["text", "list", "outside"],
    )
    def test_outputs_not_one_per_site(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        outputs: object,
        says: Said,
    ) -> None:
        """Link refuses outputs that are not a list of one file per hash file.

        pprl link always gives one, inside the workspace. Link stops with a
        message, and writes nothing.
        """
        before = files_in(tmp_path)
        capsys.readouterr()
        rc = _link.link(
            hashes=[f"{site}.hashes.pprl" for site in SITES],
            threshold=0.9,
            outputs=outputs,  # ty: ignore[invalid-argument-type]
            **call_kwargs(tmp_path),
            provenance=provenance(),
            summary=False,
            delete_hashes=False,
            delete_key=False,
            linkage_files=True,
        )
        assert rc == 1
        shown = capsys.readouterr()
        output = shown.out + shown.err
        assert shows(says, output), output
        assert files_in(tmp_path) == before, "Nothing is written"

    def test_key_of_another_project(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Link checks its own private key's project, whoever calls it.

        pprl link opens the bundle with the key first, which checks it too.
        """
        make_workspace(tmp_path, role="link")
        key = tmp_path / "link.private_key.pprl"
        found = _pprl_file.read(key)
        other = "11111111-1111-4111-8111-111111111111"
        write_again(key, found.members, found.header | {"project": other})
        capsys.readouterr()
        rc = _link.link(
            hashes=[f"{site}.hashes.pprl" for site in SITES],
            threshold=0.9,
            outputs=linkage_names(),
            private_key=key.name,
            bundle="link.bundle.pprl",
            **call_kwargs(tmp_path),
            provenance=provenance(),
            summary=False,
            delete_hashes=False,
            delete_key=False,
            linkage_files=True,
        )
        assert rc == 1
        shown = capsys.readouterr()
        output = shown.out + shown.err
        assert shows(said(msg.FILE_OTHER_PROJECT, name=key.name), output), output

    @pytest.mark.parametrize("threshold", [1.5, -0.1, "high"], ids=str)
    def test_threshold_out_of_range(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], threshold: object
    ) -> None:
        """Link refuses a threshold that is not a number from 0 to 1.

        It names the setting, stops with a message, and writes nothing.
        """
        before = files_in(tmp_path)
        capsys.readouterr()
        rc = _link.link(
            hashes=[f"{site}.hashes.pprl" for site in SITES],
            threshold=threshold,  # ty: ignore[invalid-argument-type]
            outputs=[f"{site}.linkage.pprl" for site in SITES],
            **call_kwargs(tmp_path),
            provenance=provenance(),
            summary=False,
            delete_hashes=False,
            delete_key=False,
            linkage_files=True,
        )
        assert rc == 1
        shown = capsys.readouterr()
        output = shown.out + shown.err
        assert shows(msg.THRESHOLD_INVALID, output), output
        named = [line.partition("] ")[2] for line in output.splitlines()]
        assert any(n.startswith(f"{msg.Label.THRESHOLD}: ") for n in named), output
        assert files_in(tmp_path) == before, "Nothing is written"

    def test_outputs_together(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A command writes all of its outputs or none.

        Link, if stopped between two sites' linkage files, leaves neither, so
        running it again works.
        """
        synthesize_sites(tmp_path, two_site_scenario(shared=5))
        assert hash_both_sites(tmp_path) == [0, 0]
        written = _pprl_file.write
        calls = []

        def broken(*args: Any, **kwargs: Any) -> dict:  # noqa: ANN401 (passed on)
            calls.append(args)
            if len(calls) > 1:
                reason = "the drive went away"
                raise OSError(reason)
            return written(*args, **kwargs)

        def link() -> int:
            return _link.link(
                hashes=[f"{site}.hashes.pprl" for site in SITES],
                threshold=0.9,
                outputs=linkage_names(),
                workers=1,
                **call_kwargs(tmp_path),
                provenance=provenance(),
                summary=False,
                delete_hashes=False,
                delete_key=False,
                linkage_files=True,
            )

        before = files_in(tmp_path)
        with monkeypatch.context() as patched:
            patched.setattr(_pprl_file, "write", broken)
            with pytest.raises(OSError, match="the drive went away"):
                link()
        assert files_in(tmp_path) == before, (
            "Neither output, nor any part of one, is left"
        )
        assert link() == 0

    def test_file_kept(self, tmp_path: Path) -> None:
        """A file that is already there is replaced only if the writer says so."""
        path = tmp_path / "kept.txt"
        write_text(path, "old\n")
        with pytest.raises(FileExistsError) as raised:
            write_text(path, "new\n")
        assert shows(said(msg.OUTPUT_EXISTS, name="kept.txt"), str(raised.value))
        assert read_text(path) == "old\n"
        write_text(path, "new\n", replace=True)
        assert read_text(path) == "new\n"

    @pytest.mark.parametrize("nested", [False, True])
    def test_new_folders_removed(self, tmp_path: Path, nested: bool) -> None:  # noqa: FBT001
        """Files written together that fail leave no folder that writing them made.

        A folder that was there before stays, and so does one that holds
        anything else. Within another such block, the outer block removes them.
        """
        write_text(tmp_path / "kept" / "notes.txt", "kept\n")
        first = tmp_path / "made" / "deeper" / "one.txt"
        second = tmp_path / "kept" / "made" / "two.txt"
        blocks = ([first], [second]) if nested else ([first, second],)
        with (  # noqa: PT012 (the writes fail at the end of the blocks)
            pytest.raises(OSError, match="the drive went away"),
            contextlib.ExitStack() as stack,
        ):
            for files in blocks:
                stack.enter_context(for_writing_together(*files))
            write_text(first, "one\n")
            write_text(second, "two\n")
            raise OSError(errno.EIO, "the drive went away")
        assert files_in(tmp_path) == ["kept", "kept/notes.txt"]

    @pytest.mark.parametrize("when", ["before writing", "while writing"])
    def test_output_that_appears(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
    ) -> None:
        """A file that appears while a command writes it is never overwritten.

        Here, something else writes hash's prepared file after hash has
        checked for it: just before hash starts to write it, or while hash
        writes it to a temp file. Hash leaves that file as it is, and says
        the file exists.
        """
        make_workspace(tmp_path)
        write_text(
            tmp_path / "patients.csv",
            "person_id,name,city,state,zip,dob\n1,Jo Last,Boston,MA,02101,1990-01-01\n",
        )
        write_text(tmp_path / "tables" / "scores.csv", "person_id,score\n1,5\n")
        output_path = tmp_path / "site_a.prepared.pprl"
        written, made = _pprl_file.write, tempfile.mkstemp
        writing = []

        def left_here() -> None:
            if not output_path.exists():
                output_path.write_bytes(b"left here")

        def written_meanwhile(path: Path | str, *args: Any, **kwargs: Any) -> dict:  # noqa: ANN401 (passed on)
            if Path(path).name == output_path.name:
                writing.append(path)
                if when == "before writing":
                    left_here()
            return written(path, *args, **kwargs)

        def made_meanwhile(*args: Any, **kwargs: Any) -> tuple[int, str]:  # noqa: ANN401 (passed on)
            temp = made(*args, **kwargs)
            if writing:
                left_here()
            return temp

        with monkeypatch.context() as patched:
            patched.setattr(_pprl_file, "write", written_meanwhile)
            patched.setattr(tempfile, "mkstemp", made_meanwhile)
            rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, output
        assert shows(said(msg.OUTPUT_EXISTS, name=output_path.name), output), output
        assert output_path.read_bytes() == b"left here", "The file is left as it is"
        # Hash removes the hash file's folder, which it made while writing.
        assert files_in(tmp_path) == sorted(
            [
                "outbox",
                "outbox/coordinator",
                "outbox/coordinator/site_a.public_key.pprl",
                "patients.csv",
                "pprl-workspace.yml",
                "site_a.bundle.pprl",
                "site_a.log",
                "site_a.prepared.pprl",
                "site_a.private_key.pprl",
                "tables",
                "tables/scores.csv",
            ]
        ), "No part of hash's own output is left"

    @pytest.mark.parametrize("command", ["invite", "bundles"])
    def test_files_that_appear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
    ) -> None:
        """Invite and bundles write every one of their files, or none.

        Here, something else writes one of the command's files after the
        command has checked for it. The command leaves that file as it is,
        keeps none of its own, and says the file exists. Once that file is
        gone, the command runs again. pprl invite makes the workspace, so
        its log goes too, to run it again.
        """
        if command == "bundles":
            make_workspace(tmp_path, role="coordinator")
            save_public_keys(tmp_path)
        else:
            write_yaml(tmp_path / "project.yml", PROJECT_SETTINGS)
        before = files_in(tmp_path)
        rc, output = run_in(tmp_path, [command])
        assert rc == 0, output
        written = [
            tmp_path / name
            for name in files_in(tmp_path)
            if name not in before
            and (tmp_path / name).is_file()
            and (command == "invite" or not name.endswith(".log"))
        ]
        assert len(written) > 1, written
        for path in written:
            path.unlink()
        before = files_in(tmp_path)
        stray = written[-1]
        module = f"pprl_kit._{'invite' if command == 'invite' else 'project'}"
        advanced = _ui.advance

        def written_meanwhile(count: float = 1) -> None:
            advanced(count)
            if not stray.exists():
                stray.write_bytes(b"left here")

        with monkeypatch.context() as patched:
            patched.setattr(f"{module}.advance", written_meanwhile)
            rc, output = run_in(tmp_path, [command])
        assert rc == 1, output
        assert shows(msg.OUTPUT_EXISTS, output), output
        assert stray.read_bytes() == b"left here", "The file is left as it is"
        assert files_in(tmp_path) == sorted(
            [*before, stray.relative_to(tmp_path).as_posix()]
        ), "None of the command's files, nor any part of one, is left"
        stray.unlink()
        rc, output = run_in(tmp_path, [command])
        assert rc == 0, output

    def test_sweep_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sweep writes one row per threshold, with precision and recall.

        These are judged by synth's person_ids. No patient's name or hash can
        be read in any file it writes.
        """
        hidden = []

        def recorded(rows: pd.DataFrame, *settings: Any) -> list:  # noqa: ANN401 (passed on)
            hashes = hash_all(rows, *settings)
            hidden.extend([*rows["name"], *map(hash_text, hashes)])
            return hashes

        monkeypatch.setattr("pprl_kit._hash.hash_all", recorded)
        rc = run_scenario(tmp_path, two_site_scenario(shared=20), "sites")
        assert rc == 0, "synth failed"
        write_yaml(
            tmp_path / "sweep.yml",
            {
                "patients": [f"sites/{site}/patients.csv" for site in SITES],
                "patient_id": SYNTH_ID,
                "fields": SYNTH_FIELDS,
                "hashing": HASHING,
                "thresholds": [0.90, 0.95],
                "output": "assessed.csv",
                "assessment": True,
            },
        )
        with written() as found:
            rc, output = run_in(tmp_path, ["sweep", "sweep.yml"])
        assert rc == 0, output
        assert not found.working().contents, "It works only in memory"
        for site in SITES:
            patients = read_csv_frame(tmp_path / "sites" / site / "patients.csv")
            hidden.extend(patients["name"])
        assert len(hidden) == 20 * 2 * 3, "Each name, as given and as hashed, and hash"
        assert not found.holding(hidden)
        assessed = read_csv_frame(tmp_path / "assessed.csv")
        assert len(assessed) == 2, "Should have one row per threshold"
        assert {"threshold", "matches", "precision", "recall"} <= set(assessed.columns)
        assert (assessed[["precision", "recall"]].astype(float) == 1.0).all().all(), (
            "Identical records of one person should all be found, and nothing else"
        )
        assert list(assessed["share_name"]) == ["0.36", "0.36"], "The shares as given"

    def test_sweep_required_field(self, tmp_path: Path) -> None:
        """A sweep shows what a required field costs.

        Records without a value in it are not hashed, as pprl hash leaves them,
        so their matches count as missed.
        """
        rc = run_scenario(tmp_path, two_site_scenario(shared=20), "sites")
        assert rc == 0, "synth failed"
        path = tmp_path / "sites" / "site_a" / "patients.csv"
        patients = read_csv_frame(path)
        patients.loc[patients.index[:5], "dob"] = ""
        path.unlink()
        write_csv_frame(patients, path)
        required = SYNTH_FIELDS["dob"] | {"required_for_hashing": True}
        write_yaml(
            tmp_path / "sweep.yml",
            {
                "patients": [f"sites/{site}/patients.csv" for site in SITES],
                "patient_id": SYNTH_ID,
                "fields": SYNTH_FIELDS | {"dob": required},
                "hashing": HASHING,
                "thresholds": [0.95],
                "output": "assessed.csv",
                "assessment": True,
            },
        )
        rc, output = run_in(tmp_path, ["sweep", "sweep.yml"])
        assert rc == 0, output
        [found] = read_csv_frame(tmp_path / "assessed.csv").to_dict("records")
        assert float(found["recall"]) == 0.75, "15 of 20 patients can be linked"
        assert float(found["precision"]) == 1.0

    def test_sweep_links_as_link_does(self, tmp_path: Path) -> None:
        """At each threshold, a sweep groups the records exactly as link does.

        A sweep compares the records once for all of its thresholds, in any
        order, and link compares them anew at each.
        """
        synthesize_sites(tmp_path, two_site_scenario(shared=40, only_a=10, only_b=10))
        assert hash_both_sites(tmp_path) == [0, 0]
        names = [f"{site}.hashes.pprl" for site in SITES]
        ctx = _ui.ValidationContext()
        hash_files = checked_hash_files(check_hash_files(ctx, names, tmp_path))
        thresholds = [0.95, 0.5, 0.8, 1.0]
        swept = _link.linked_at(hash_files, thresholds, workers=1)
        found = []
        for threshold, linked in zip(thresholds, swept, strict=True):
            folder = tmp_path / f"at_{threshold}"
            rc = _link.link(
                hashes=names,
                threshold=threshold,
                outputs=linkage_names(),
                workers=1,
                data_folder=tmp_path,
                output_folder=folder,
                provenance=provenance(),
                summary=False,
                delete_hashes=False,
                delete_key=False,
                linkage_files=True,
            )
            assert rc == 0
            groups = sorted(
                sorted(zip(group["site"], group[STUDY_ID], strict=True))
                for _, group in linked.groupby("group_id")
            )
            assert groups == groups_of(folder), threshold
            found.append(len(groups))
        assert len(set(found)) > 1, "The thresholds link different records"

    def test_sweep_of_folded_hashes(self, tmp_path: Path) -> None:
        """A sweep folds hashes as its xor_folds says.

        Folding lowers the hashes' density, and the results give the folded
        hashes' length and expected density.
        """
        rc = run_scenario(
            tmp_path, two_site_scenario(shared=100, only_a=20, only_b=20), "sites"
        )
        assert rc == 0, "synth failed"
        densities = []
        for folds in (0, 1):
            (tmp_path / "sweep.yml").unlink(missing_ok=True)
            write_yaml(
                tmp_path / "sweep.yml",
                {
                    "patients": [f"sites/{site}/patients.csv" for site in SITES],
                    "patient_id": SYNTH_ID,
                    "fields": SYNTH_FIELDS,
                    "hashing": folded_hashing(folds),
                    "thresholds": [0.95],
                    "output": f"assessed_{folds}.csv",
                    "assessment": True,
                },
            )
            rc, output = run_in(tmp_path, ["sweep", "sweep.yml"])
            assert rc == 0, output
            assessed = read_csv_frame(tmp_path / f"assessed_{folds}.csv")
            densities.append(float(assessed["density_mean"][0]))
            length, share = after_folding(folded_hashing(folds))
            assert int(assessed["compared_bits"][0]) == length == HASHING["bits"]
            assert float(assessed["expected_density"][0]) == pytest.approx(share)
        assert densities[1] < densities[0] - 0.1, densities

    @pytest.mark.slow
    def test_sweep_of_salted_hashes(self, tmp_path: Path) -> None:
        """A sweep uses the project's salts."""
        rc = run_scenario(
            tmp_path, two_site_scenario(shared=10, only_a=2, only_b=2), "sites"
        )
        assert rc == 0, "synth failed"
        write_yaml(
            tmp_path / "sweep.yml",
            {
                "patients": [f"sites/{site}/patients.csv" for site in SITES],
                "patient_id": SYNTH_ID,
                "fields": salt_fields("zip"),
                "hashing": HASHING | {"record_salt": {"field": "zip", "length": 3}},
                "thresholds": [0.95],
                "output": "assessed.csv",
                "assessment": True,
            },
        )
        rc, output = run_in(tmp_path, ["sweep", "sweep.yml"])
        assert rc == 0, output
        [found] = read_csv_frame(tmp_path / "assessed.csv").to_dict("records")
        assert float(found["recall"]) == 1.0

    def test_example_scenarios(self, tmp_path: Path) -> None:
        """The example scenarios produce the same dataset every time."""
        for example, output_name in EXAMPLE_OUTPUTS.items():
            source = EXAMPLES_DIR / example
            if source.is_dir():
                shutil.copytree(source, tmp_path / example)
            else:
                shutil.copy(source, tmp_path / example)
            rc = synthesize(example, **call_kwargs(tmp_path))
            assert rc == 0, f"{example}: synth returned {rc}"
            assert_folder_matches(
                tmp_path / output_name, EXPECTED_DIR / "examples" / output_name
            )

    @pytest.mark.slow
    def test_generated_histories(self, tmp_path: Path) -> None:
        """Generated histories are split between sites as the scenario says."""

        def run(
            name: str, modules: Sequence[str] = HISTORY_MODULES, **overrides: object
        ) -> Path:
            rc = run_scenario(tmp_path, _history_scenario(modules, **overrides), name)
            assert rc == 0, f"{name}: synth returned {rc}"
            return tmp_path / name

        everywhere = run("everywhere")
        a, b = (_events(everywhere, site) for site in SITES)
        assert a == b, "By default, both sites should record the whole history"
        assert len({table for _, table, _, _ in a}) > 1, (
            "By default, both sites should record the whole history"
        )

        one_site = run("one_site", event_sharing={"one_site": 1})
        split = [_events(one_site, site) for site in SITES]
        assert sorted(split[0] + split[1]) == a, (
            "With one_site, each event should be recorded at exactly one site"
        )
        assert all(split), (
            "With one_site, each event should be recorded at exactly one site"
        )

        same_month = run("same_month", same_month=1)
        a, b = (_events(same_month, site) for site in SITES)
        months = [sorted((p, t, d[:7]) for p, t, d, _ in rows) for rows in (a, b)]
        assert months[0] == months[1], (
            "With same_month, the second site should record a redrawn copy "
            "of each event in the same month"
        )
        assert a != b, (
            "With same_month, the second site should record a redrawn copy "
            "of each event in the same month"
        )

        covered_modules = ("fobt", "fit_dna")
        covered = run("coverage", site_coverage={"site_b": list(covered_modules)})
        only_covered = run("only_covered", modules=covered_modules)
        assert _events(covered, "site_b") == _events(only_covered, "site_b"), (
            "A site should record only the modules in its site_coverage"
        )

        per_site = run("per_site", person_ids="per_site")
        population = read_csv_frame(per_site / "population.csv")
        assert (population["site_a"] != population["site_b"]).all(), (
            "With per_site person ids, no individual should have the same id twice"
        )
        for site in SITES:
            individual_of = dict(
                zip(population[site], population["individual_id"], strict=True)
            )
            assert _events(per_site, site, individual_of) == _events(
                everywhere, site
            ), f"per_site person ids should only relabel {site}'s records"
            patients = read_csv_frame(per_site / site / "patients.csv")
            assert list(patients["person_id"]) == sorted(population[site], key=int), (
                f"{site}'s patient file should use its own person ids, in order"
            )
        linkages = read_csv_frame(per_site / "true_linkages.csv")
        pairs = linkages.pivot(index="group_id", columns="site", values="person_id")  # noqa: PD010 (one value each)
        assert sorted(map(tuple, pairs[list(SITES)].values)) == sorted(
            map(tuple, population[list(SITES)].values)
        ), "true_linkages.csv should link each individual's records"

        added = run("added_module", modules=(*HISTORY_MODULES, "tobacco_status"))
        added_events = _events(added, "site_a")
        tobacco_only = _events(
            run("tobacco_only", modules=["tobacco_status"]), "site_a"
        )
        assert sorted(_events(everywhere, "site_a") + tobacco_only) == added_events, (
            "Adding a module should not change what other modules draw"
        )

        boston = yaml.safe_load(read_text(EXAMPLES_DIR / "boston" / "01_preamble.yml"))
        boston_ids = {row["name"]: row["id"] for row in boston["concept"]}
        assert {
            name: boston_ids[name] for name in MODULE_CONCEPTS if name in boston_ids
        } == {
            name: id_ for name, id_ in MODULE_CONCEPTS.items() if name in boston_ids
        }, "Module concepts should have the ids the Boston scenario gives them"

    def test_every_module_runs(self, tmp_path: Path) -> None:
        """Every clinical module draws the same histories each time.

        This runs in every test run, on a few individuals. The stored copies
        of full example datasets are compared only with every test.
        """
        modules = sorted(MODULES)
        scenario = _history_scenario(modules)
        scenario["generated_individuals"][0]["count"] = 12
        runs = []
        for name in ("first", "second"):
            assert run_scenario(tmp_path, scenario, name) == 0, f"{name}: synth failed"
            runs.append(tmp_path / name)
        files = sorted(p.relative_to(runs[0]) for p in runs[0].rglob("*.csv"))
        assert files == sorted(p.relative_to(runs[1]) for p in runs[1].rglob("*.csv"))
        for path in files:
            assert (runs[0] / path).read_bytes() == (runs[1] / path).read_bytes(), (
                f"{path} differs between two runs of one scenario"
            )
        tables = {table for _, table, _, _ in _events(runs[0], "site_a")}
        assert len(tables) > 3, f"Events in only {sorted(tables)}"

    def test_site_rows_and_person_locations(self, tmp_path: Path) -> None:
        """Shared rows that list their sites are written only at those sites.

        Each site also records every person's address as a location.
        """
        scenario = _history_scenario(
            modules=["routine_exam"],
            person_ids="per_site",
            person_locations=True,
            pii={"address": {"change_rate": 0.3, "typos": {"rate": 0.3}}},
            location=[{"source_value": "campus", "city": "Boston", "zip": "02118"}],
            care_site=[
                {"source_value": "a_only", "name": "A only", "sites": ["site_a"]},
                {"source_value": "everywhere", "name": "Everywhere"},
            ],
        )
        dataset = tmp_path / "rows"
        assert run_scenario(tmp_path, scenario, "rows") == 0, "synth failed"

        def omop(site: str, table: str) -> pd.DataFrame:
            return read_csv_frame(dataset / site / "OMOP" / f"{table}.csv")

        care_sites = {
            site: set(omop(site, "care_site")["care_site_id"]) for site in SITES
        }
        assert care_sites == {"site_a": {"1", "2"}, "site_b": {"2"}}, (
            "A care site listing its sites should be written only at those sites"
        )
        visited = {
            site: set(omop(site, "visit_occurrence")["care_site_id"]) - {""}
            for site in SITES
        }
        assert visited["site_a"] == {"1", "2"}, (
            "A site should record a visit at another site's care site "
            "without a care site"
        )
        assert visited["site_b"] == {"2"}, (
            "A site should record a visit at another site's care site "
            "without a care site"
        )

        for site in SITES:
            locations = omop(site, "location").set_index("location_id")
            person = omop(site, "person").set_index("person_id")
            patients = read_csv_frame(dataset / site / "patients.csv")
            assert "1" in locations.index, (
                f"{site}: persons' locations should be numbered after the scenario's"
            )
            assert person["location_id"].ne("1").all(), (
                f"{site}: persons' locations should be numbered after the scenario's"
            )
            recorded = locations.loc[
                person.loc[patients["person_id"], "location_id"],
                ["city", "state", "zip"],
            ]
            assert (
                recorded.to_numpy().tolist()
                == patients[["city", "state", "zip"]].to_numpy().tolist()
            ), f"{site}: each person's location should be the address the site records"


# A study's three tables, with its rules. The rules keep the patients
# living in a neighborhood of the city during the study's years, and the
# measures the study uses.
# What pprl hash writes in a site's workspace.
PREPARED = "site_a.prepared.pprl"
HASHES = "outbox/link/site_a.hashes.pprl"
STUDY_TABLES = {
    "demographics": {
        "columns": ["person_id", "sex"],
        "primary_key": ["person_id"],
        "keep": [{"found_in": {"table": "residence", "on": ["person_id"]}}],
        "partitions": {},
        "compared": [],
    },
    "residence": {
        "columns": ["person_id", "year", "neighborhood"],
        "primary_key": ["person_id", "year"],
        "keep": [
            {"not_empty": "neighborhood"},
            {"one_of": {"year": ["2023", "2024", "2025"]}},
        ],
        "partitions": {},
        "compared": [],
    },
    "measures": {
        "columns": ["person_id", "year", "measure_id", "measure_name", "value"],
        "primary_key": ["person_id", "year", "measure_id"],
        "keep": [
            {"found_in": {"table": "residence", "on": ["person_id", "year"]}},
            {"one_of": {"measure_id": ["M01", "M03"]}},
        ],
        "partitions": {},
        "compared": [],
    },
}


class TestSelection:
    """What pprl hash selects from the tables, and what it and pack keep."""

    def _site(self, folder: Path) -> None:
        """Make a site's workspace with the study's tables.

        Patients 1 to 5 are in the patient file. Patient 9 is only in the tables.
        """
        make_workspace(folder)
        write_bundle(folder, tables=STUDY_TABLES)
        tables = {
            "demographics": "person_id,sex\n1,F\n2,M\n3,F\n4,M\n",
            "residence": "person_id,year,neighborhood\n"
            "1,2023,Back Bay\n1,2022,Back Bay\n2,2024,\n"
            "3,2025,Roxbury\n9,2024,Fenway\n",
            "measures": "person_id,year,measure_id,measure_name,value\n"
            "1,2023,M01,Housing,1\n1,2023,M02,Heart,0\n"
            "1,2022,M01,Housing,1\n3,2025,M03,Mood,1\n2,2024,M03,Mood,0\n",
        }
        for name, text in tables.items():
            write_text(folder / "tables" / f"{name}.csv", text)
        write_text(
            folder / "patients.csv",
            "person_id,name,city,state,zip,dob\n"
            + "".join(
                f"{i},Pat {i},Boston,MA,02101,1990-01-0{i}\n" for i in range(1, 6)
            ),
        )

    @staticmethod
    def _written(folder: Path) -> list[Path]:
        """Return the files that pprl hash has written in ``folder``."""
        paths = (PREPARED, HASHES)
        return [folder / path for path in paths if (folder / path).exists()]

    def _unwritten(self, folder: Path) -> None:
        """Delete what pprl hash has written in ``folder``, so it can run again."""
        for path in self._written(folder):
            path.unlink()

    def test_rules_in_order(self, tmp_path: Path) -> None:
        """Hash applies each table's rules in order, and pack follows it.

        Each table is selected after the tables its rules look in. Hash
        shows what each rule left out. Hash and pack keep only the study's
        patients and rows. They keep the rows of patient 9, who has no row
        in the patient file.
        """
        self._site(tmp_path)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        for line in (
            "demographics: kept 2 of 4 rows.",
            "Left out 2 rows: residence has no row with the same person_id.",
            "residence: kept 3 of 5 rows.",
            "Left out 1 row: neighborhood is empty.",
            "Left out 1 row: year is not one of 3 listed values.",
            "measures: kept 2 of 5 rows.",
            "Left out 2 rows: residence has no row with the same person_id, year.",
            "Left out 1 row: measure_id is not one of 2 listed values.",
        ):
            assert line in output, line
        facts = log_facts(tmp_path)[-1]
        assert facts is not None
        assert facts["cohort"] == 3
        assert shows(msg.PATIENTS_NOT_SELECTED, read_text(log_of(tmp_path)))
        assert "Left out 3 rows" in read_text(log_of(tmp_path))
        assert shows(msg.PATIENTS_NO_ROW, output)
        assert "1 patient in the rows kept from the tables" in output
        study_ids = members(tmp_path / PREPARED, Member.STUDY_IDS)
        assert sorted(study_ids["person_id"]) == ["1", "3"], "Only the study's"
        assert len(hash_rows(sent_hashes(tmp_path))) == 2
        keyed = person_keyed(study_ids, write_linkage(tmp_path))
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 0, output
        packed = packed_tables(tmp_path / "outbox" / "merge" / "site_a.tables.pprl")
        person = dict(zip(keyed[PERSON_KEY], keyed["person_id"], strict=True))
        rows = {
            name: sorted(
                (person.get(r[PERSON_KEY], "9"), *r.drop(PERSON_KEY))
                for _, r in df.iterrows()
            )
            for name, df in packed.items()
        }
        assert rows == {
            "demographics": [("1", "F"), ("3", "F")],
            "residence": [
                ("1", "2023", "Back Bay"),
                ("3", "2025", "Roxbury"),
                ("9", "2024", "Fenway"),
            ],
            "measures": [
                ("1", "2023", "M01", "Housing", "1"),
                ("3", "2025", "M03", "Mood", "1"),
            ],
        }

    def test_values_for_merge(self, tmp_path: Path) -> None:
        """Hash refuses the kept values that merge could not use, naming rows.

        A partition's rules apply only to its own rows. Rows that are left out
        and empty values pass, but a primary key is never empty. One
        problem hides no other, in the same table or another, not even a
        malformed row or a bad id.
        """
        make_workspace(tmp_path)
        rules = {
            "results": {
                "primary_key": ["person_id", "kind", "visit"],
                "partition_by": "kind",
                "partitions": {
                    "score": {
                        "columns": {
                            "value": {"prefer": [{"highest": "value"}]},
                            "day": {"same_row_as": "value"},
                        }
                    },
                    "level": {
                        "columns": {
                            "value": {
                                "prefer": [
                                    {"latest": "day"},
                                    {
                                        "top_ordinal": {
                                            "column": "value",
                                            "scale": ["low", "high"],
                                        }
                                    },
                                ]
                            },
                            "day": {"same_row_as": "value"},
                        }
                    },
                },
                "keep": [{"found_in": {"table": "people", "on": ["person_id"]}}],
            },
            "people": {
                "primary_key": ["person_id"],
                "keep": [],
                "columns": {"born": {"prefer": [{"earliest": "born"}]}},
            },
        }
        write_bundle(tmp_path, tables=site_tables(rules))
        write_text(
            tmp_path / "patients.csv",
            "person_id,name,city,state,zip,dob\n"
            "1,Pat,Boston,MA,02101,1990-01-01\n"
            "2,Pat,Boston,MA,02101,1990-01-02\n",
        )
        results = tmp_path / "tables" / "results.csv"
        people = tmp_path / "tables" / "people.csv"
        good = (
            "person_id,kind,visit,value,day\n"
            "1,score,a,7,yesterday\n"  # No rule compares a score's day
            "1,level,a,high,2024-03-01\n"
            "1,level,b,,\n"
            "8,other,,x,x\n"  # Left out, since 8 is not in people
        )
        write_text(results, good)
        write_text(people, "person_id,born\n1,1990-01-01\n2,\n")
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        self._unwritten(tmp_path)

        bad = (
            good + "2,score,a,high,\n"  # Row 6: not a number
            "2,level,a,7,2024-03-01 10:00:00\n"  # Row 7: not on the scale; a time
            "2,other,a,,\n"  # Row 8: no such partition
            "2,score,,1,\n"  # Rows 9 and 10: one incomplete key, twice
            "2,score,,1,\n"
            " 2,score,a,1,\n"  # Row 11
            "2,score\n"  # Row 12
            "2,score,c, 5,\n"  # Row 13: a number with a space before it
        )
        write_text(results, bad, replace=True)
        write_text(people, "person_id,born,x\n1,1990,\n2,,\n", replace=True)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, output
        number = STRATEGIES["highest"].needs
        for text in (
            f"2 rows whose value is not {number} (where kind is score): rows 6, 13 (",
            "1 row whose value is not one of low, high (where kind is level): row 7 (",
            "1 row whose day is not a date written yyyy-mm-dd (where kind is level)",
            "1 row whose kind is not one of score, level: row 8 (",
            "2 rows whose visit is empty",
            "rows 9, 10 (",
            "1 row whose born is not a date written yyyy-mm-dd: row 2 (",
        ):
            assert text in output, f"{text} in:\n{output}"
        for message in (msg.EXPORT_IDS_INVALID, msg.RAGGED_ROWS):
            assert shows(message, output), message.text
        assert not shows(msg.SELECT_KEY_REPEATED, output), output
        assert self._written(tmp_path) == [], "Nothing is written"

    def test_ids_compared_as_written(self, tmp_path: Path) -> None:
        """A site's ids are compared exactly as written, and never repaired.

        Hash refuses a table with a blank or spaced id, even in a row that
        its rules leave out, and a patient file with one. It also refuses a
        patient file with none of the study's patients. Each time, it writes
        nothing, and names rows, never ids.
        """
        self._site(tmp_path)
        residence = tmp_path / "tables" / "residence.csv"
        patients = tmp_path / "patients.csv"
        tables_text, patients_text = read_text(residence), read_text(patients)
        for bad in ("", " ", " 2", "2 "):
            write_text(
                residence,
                tables_text.replace("\n2,2024,", f"\n{bad},2024,"),
                replace=True,
            )
            rc, output = run_in(tmp_path, ["hash"])
            assert rc == 1, repr(bad)
            assert shows(msg.EXPORT_IDS_INVALID, output), output
            assert "row 4" in output, output
            assert self._written(tmp_path) == [], "Nothing is written"
        write_text(residence, tables_text, replace=True)
        for bad in ("", " ", " 2", "2 "):
            write_text(
                patients, patients_text.replace("\n2,", f"\n{bad},"), replace=True
            )
            rc, output = run_in(tmp_path, ["hash"])
            assert rc == 1, repr(bad)
            assert shows(msg.EXPORT_IDS_INVALID, output), output
            assert "row 3" in output, output
            assert self._written(tmp_path) == [], "Nothing is written"
        padded = patients_text.replace("\n", "\n0").removesuffix("0")
        write_text(patients, padded, replace=True)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, "01 is not 1"
        assert shows(msg.PATIENTS_NOBODY, output), output
        assert self._written(tmp_path) == [], "Nothing is written"

    def test_values_never_changed(self, tmp_path: Path) -> None:
        """Hash hashes each value of the study's patients exactly as exported.

        Rows of patients outside the study are left out, so nothing wrong
        with their values or ids (if not blank or spaced) stops the site.
        """
        self._site(tmp_path)
        columns = ["person_id", "name", "city", "state", "zip", "dob"]
        rows = [
            ["1", " José  O'Example ", "ST. PAUL", "MN", "02101", "1990-01-01"],
            ["3", "NULL", "", "", "", ""],
        ]
        outside = ["2", "Pat", "Boston", "Massachusetts", "2101", "3/4/90"]
        (tmp_path / "patients.csv").unlink()
        write_csv_frame(
            pd.DataFrame([*rows, outside, outside], columns=columns),
            tmp_path / "patients.csv",
        )
        # Patient 2's row in residence has no neighborhood, so no table keeps it.
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        study_ids = members(tmp_path / PREPARED, Member.STUDY_IDS)
        exported = pd.DataFrame(rows, columns=columns).merge(study_ids)
        write_csv_frame(
            exported.drop(columns="person_id"), tmp_path / "exported.records.csv"
        )
        rc = hash_records(
            patients="exported.records.csv",
            secret=SYNTH_SECRET,
            fields=SYNTH_FIELDS,
            output="exported.hashes.pprl",
            hashing=HASHING,
            provenance=provenance("site_a"),
            **call_kwargs(tmp_path),
        )
        assert rc == 0
        expected = members(tmp_path / "exported.hashes.pprl", "hashes")
        found = hash_rows(sent_hashes(tmp_path))
        assert sorted(found.to_numpy().tolist()) == sorted(expected.to_numpy().tolist())

    def test_unused_columns_ignored(self, tmp_path: Path) -> None:
        """Hash names an export's unused columns, and writes none of them.

        Such a column may have the name of one of pprl's own columns, no
        name, or another's name, and may hold a note longer than the csv
        module reads by default, with commas and line breaks. The files
        written hold the same columns and rows as without it, and the log
        does not hold its name. A repeated or
        spaced name is still refused in a column that the project uses.
        """
        own = ["study_id", "group_id", PERSON_KEY, *sorted(WORKING_COLUMNS)]
        unused = [*own, "Ward A", " Ward A", "", "note"]
        note = '"' + "A long note, on\nmany lines. " * 20_000 + '"'
        assert len(note) > 131_072
        plain, wide = tmp_path / "plain", tmp_path / "wide"
        for folder in (plain, wide):
            folder.mkdir()
            self._site(folder)
        exports = ("tables/residence.csv", "patients.csv")
        for name in exports:
            header, *rows = read_text(wide / name).splitlines()
            lines = [",".join([header, *unused])]
            values = [*["Unused7"] * (len(unused) - 1), note]
            lines += [",".join([row, *values]) for row in rows]
            write_text(wide / name, "\n".join(lines) + "\n", replace=True)
        assert run_in(plain, ["hash"])[0] == 0
        rc, output = run_in(wide, ["hash"])
        assert rc == 0, output
        assert shows(msg.IGNORED_COLUMNS, output), output
        named = ", ".join([*own, "Ward A", "note"])
        for name in exports:
            assert f"the columns {named} of {name}" in " ".join(output.split()), output
        for name, member in ((PREPARED, "residence"), (HASHES, "hashes")):
            expected, found = (
                hash_rows(sent_hashes(f))
                if name == HASHES
                else members(f / name, member)
                for f in (plain, wide)
            )
            assert list(found.columns) == list(expected.columns)
            # Hash numbers the patients at random, so their study_ids differ.
            expected, found = (
                sorted(df.drop(columns="study_id", errors="ignore").to_numpy().tolist())
                for df in (expected, found)
            )
            assert found == expected, name
        assert "Ward A" not in read_text(wide / "site_a.log")

        self._unwritten(wide)
        text = read_text(wide / "patients.csv")
        for header, message in (
            (text.replace("Ward A", "name", 1), msg.DUPLICATE_COLUMNS),
            (text.replace(",city,", ", city,", 1), msg.SPACED_COLUMNS),
        ):
            write_text(wide / "patients.csv", header, replace=True)
            rc, output = run_in(wide, ["hash"])
            assert rc == 1, output
            assert shows(message, output), output

    def test_every_problem_at_once(self, tmp_path: Path) -> None:
        """Hash reports every problem in the tables and the patient file in one run.

        No problem hides another: not the encoding, a missing column, a
        malformed row, or an id that hides whose row it is, in either file.
        Until the tables say who the study's patients are, only the patient
        file's form and ids are checked. Nothing is written.
        """
        self._site(tmp_path)
        residence = tmp_path / "tables" / "residence.csv"
        good = read_text(residence)
        bad = "person_id,year,area\n 1,2023,José\n2,2024\n"
        residence.write_bytes(bad.encode("cp1252"))
        text = (
            "person_id,name,ward,state,zip,dob\n"
            "1,José,7,ma,02101-1234,1990-01-01 00:00:00\n"
            "1 ,Pat,7,MA,02101,1990-02-30\n"
            "3,Pat,7\n"
            "\n"
            "3,Pat,7, MA,2101,1990-01-01\n"
        )
        (tmp_path / "patients.csv").write_bytes(text.encode("cp1252"))
        found_first = (
            (msg.BLANK_ROWS, "row 5"),
            (msg.RAGGED_ROWS, "row 4"),
            (msg.MISSING_COLUMNS, "city"),
            (msg.EXPORT_IDS_INVALID, "row 3"),
        )
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, output
        for message, rows in (
            (msg.FILE_NOT_UTF8, "tables/residence.csv"),
            (msg.FILE_NOT_UTF8, "patients.csv"),
            (msg.MISSING_COLUMNS, "neighborhood"),
            (msg.RAGGED_ROWS, "row 3"),
            (msg.EXPORT_IDS_INVALID, "row 2"),
            *found_first,
        ):
            assert shows(message, output), message.text
            assert rows in output, rows
        assert self._written(tmp_path) == [], "Nothing is written"

        write_text(residence, good, replace=True)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, output
        for message, rows in (
            (msg.FILE_NOT_UTF8, "patients.csv"),
            *found_first,
            (msg.EXPORT_DUPLICATE_IDS, "rows 2, 3"),
            (msg.EXPORT_BAD_FORMAT, "rows 2, 6"),
            (msg.EXPORT_BAD_FORMAT, "rows 2, 3"),
        ):
            assert shows(message, output), message.text
            assert rows in output, rows
        for column in ("dob", "zip", "state"):
            assert f"The {column} column" in output, column
        assert self._written(tmp_path) == [], "Nothing is written"

    def test_unlinked_patients_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pack keeps the rows of every patient who can't be linked, for any reason.

        Hash hashes none of them, and warns with a count for each reason,
        with row numbers but never ids. Each gets a person key of their own,
        of the same form as the others and the same in every table, and the
        same again if pack runs again.
        """
        scores = SITE_TABLES["scores"] | {"compared": []}
        tables = {
            "demographics": scores | {"columns": ["person_id", "sex"]},
            "scores": scores,
        }
        fields = {
            name: spec | {"required_for_hashing": name in ("name", "dob")}
            for name, spec in SYNTH_FIELDS.items()
        }
        make_workspace(tmp_path, tables=tables, fields=fields)
        ids = ["1", "2", "3", "4", "MRN-0451"]
        for name, column in (("demographics", "sex"), ("scores", "score")):
            frame = pd.DataFrame({"person_id": ids, column: [f"of {i}" for i in ids]})
            write_csv_frame(frame, tmp_path / "tables" / f"{name}.csv")
        write_text(
            tmp_path / "patients.csv",
            "person_id,name,city,state,zip,dob\n"
            "1,Pat,Boston,MA,02101,1990-01-01\n"
            "2, ,...,,,\n"
            "3,Pat,Boston,MA,02101,\n"
            "4,-,Boston,MA,02101,\n",
        )
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        for message, count, rows in (
            (msg.PATIENTS_NO_ROW, "1 patient in the rows kept from the tables", ""),
            (msg.PATIENTS_NO_IDENTIFIERS, "1 patient in patients.csv", "row 3"),
            (msg.PATIENTS_NO_REQUIRED, "2 patients in patients.csv", "rows 4, 5"),
            (msg.PATIENTS_NO_REQUIRED, "in the name column", "row 5"),
        ):
            assert shows(message, output), message.text
            assert count in output, output
            assert rows in output, output
        assert "MRN-0451" not in output + read_text(log_of(tmp_path))
        facts = log_facts(tmp_path)[-1]
        assert facts is not None
        assert facts["kept"] == 1
        assert facts["not_hashed"] == {
            "no_row": 1,
            "no_identifiers": 1,
            "missing_required": 2,
        }
        assert len(hash_rows(sent_hashes(tmp_path))) == 1, "Only patient 1 is hashed"
        write_linkage(tmp_path)
        # Keep pack's inputs, to pack them again.
        monkeypatch.setattr(_pack, "delete_spent", lambda *_args: None)
        packed = tmp_path / "outbox" / "merge" / "site_a.tables.pprl"
        keys_of = []
        for _ in range(2):
            rc, output = run_in(tmp_path, ["pack"])
            assert rc == 0, output
            found = packed_tables(packed)
            keys_of += [
                {v.removeprefix("of "): k for k, v in table.to_numpy().tolist()}
                for table in found.values()
            ]
            packed.unlink()
        assert all(keys == keys_of[0] for keys in keys_of), "The same in every table"
        assert sorted(keys_of[0]) == ids, "Every patient's rows are kept"
        assert len(set(keys_of[0].values())) == len(ids), "Each has their own key"
        assert all(re.fullmatch("[0-9a-f]{64}", key) for key in keys_of[0].values())

    def test_pack_checks_again(self, tmp_path: Path) -> None:
        """Pack refuses rows that the rules would not have let hash keep.

        This holds however the rows got into the prepared file. Nothing is
        written.
        """
        self._site(tmp_path)
        assert run_in(tmp_path, ["hash"])[0] == 0
        path = tmp_path / PREPARED
        prepared = _pprl_file.read(path)
        tables = dict(prepared.members)
        # The rows no longer meet the rule that a neighborhood has a value.
        tables["residence"] = tables["residence"].assign(neighborhood="")
        write_again(path, tables, prepared.header)
        write_linkage(tmp_path)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 1, output
        assert shows(msg.PACK_NOT_SELECTED, output), output
        assert "3 rows of the table residence" in output
        assert not (tmp_path / "outbox" / "merge" / "site_a.tables.pprl").exists()

    def test_order_of_tables(self) -> None:
        """A table is selected after every table its found_in rules look in.

        This holds whatever order the bundle lists them in.
        """
        assert in_order(STUDY_TABLES) == [
            "residence",
            "demographics",
            "measures",
        ]


def _hash_file(
    folder: Path, site: str, ranges: Iterable[tuple[int, int]], length: int = 1024
) -> str:
    """Make a hash file for ``site``, with one record per (first, last) range.

    Each record's hash has the bits in its range set. Two such hashes of 100
    bits each that share n bits have a Dice similarity of n / 100.
    """
    clks = []
    for first, last in ranges:
        bits = bitarray(length)
        bits.setall(0)
        bits[first : last + 1] = 1
        clks.append(hash_text(bits))
    hashes = pd.DataFrame(
        {"study_id": [str(i) for i in range(1, len(clks) + 1)], "hash": clks}
    )
    name = f"{site}.hashes.pprl"
    _pprl_file.write(
        folder / name,
        "hashes",
        {"hashes": hashes},
        provenance=provenance(site),
    )
    return name


def _groups(
    folder: Path, hashes: list[str], threshold: float, *, keep: bool = False
) -> list:
    """List the groups pprl link finds, as sets of (site, study_id).

    Unless ``keep``, the linkage files are deleted once read, so that link
    can run again.
    """
    sites = [_pprl_file.read_header(folder / h)["site"] for h in hashes]
    rc = _link.link(
        hashes=hashes,
        threshold=threshold,
        outputs=linkage_names(sites),
        provenance=provenance(),
        **call_kwargs(folder),
        summary=False,
        delete_hashes=False,
        delete_key=False,
        linkage_files=True,
    )
    assert rc == 0
    found = groups_of(folder, sites)
    if not keep:
        for name in linkage_names(sites):
            (folder / name).unlink()
    return found


class TestPackDeletes:
    """What pack deletes once it has written the tables file."""

    SPENT = (
        "patients.csv",
        *(f"tables/{name}.csv" for name in STUDY_TABLES),
        PREPARED,
        "site_a.linkage.pprl",
        "outbox/link/site_a.hashes.pprl",
    )

    def _ready(self, folder: Path) -> None:
        """Make a site's workspace that has hashed, and has its linkage file."""
        TestSelection()._site(folder)
        rc, output = run_in(folder, ["hash"])
        assert rc == 0, output
        write_linkage(folder)

    def test_spent_deleted(self, tmp_path: Path) -> None:
        """Pack deletes the exports and the files made from them, and logs each.

        A file in the tables folder that the project doesn't name stays, and
        so does the folder. The site can't then hash or pack again.
        """
        self._ready(tmp_path)
        write_text(tmp_path / "tables" / "notes.csv", "note\nkept\n")
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 0, output
        assert (tmp_path / "outbox" / "merge" / "site_a.tables.pprl").is_file()
        for name in self.SPENT:
            assert not (tmp_path / name).exists(), name
        assert not (tmp_path / "outbox" / "link").exists(), "No empty folder"
        assert (tmp_path / "tables" / "notes.csv").is_file()
        [logged] = [
            line
            for line in read_text(log_of(tmp_path)).splitlines()
            if shows(msg.DELETED_SPENT, line)
        ]
        assert all(name in logged for name in self.SPENT), logged
        assert not shows(msg.DELETED_SPENT, output), "Only logged"
        for command in ("hash", "pack"):
            rc, output = run_in(tmp_path, [command])
            assert rc == 1, output

    def test_spent_already_gone(self, tmp_path: Path) -> None:
        """A spent file that the site has already deleted is passed over.

        Pack deletes the others, and logs only those.
        """
        self._ready(tmp_path)
        (tmp_path / "patients.csv").unlink()
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 0, output
        for name in self.SPENT:
            assert not (tmp_path / name).exists(), name
        [logged] = [
            line
            for line in read_text(log_of(tmp_path)).splitlines()
            if shows(msg.DELETED_SPENT, line)
        ]
        assert "patients.csv" not in logged, logged
        assert all(name in logged for name in self.SPENT[1:]), logged

    def test_failed_pack_deletes_nothing(self, tmp_path: Path) -> None:
        """A pack that stops leaves every file it needs to run again."""
        self._ready(tmp_path)
        (tmp_path / "site_a.linkage.pprl").write_bytes(b"damaged")
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 1, output
        assert "site_a.linkage.pprl" in output, output
        for name in self.SPENT:
            assert (tmp_path / name).is_file(), name

    def test_spent_left(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A file that pack can't delete is named in a warning.

        Pack still deletes the others, and succeeds, since its tables file is
        written.
        """
        self._ready(tmp_path)
        real = _inputs.remove

        def in_use(path: Path) -> None:
            if path.name == "patients.csv":
                raise PermissionError(13, "in use")
            real(path)

        monkeypatch.setattr(_inputs, "remove", in_use)
        rc, output = run_in(tmp_path, ["pack"])
        assert rc == 0, output
        assert shows(msg.SPENT_LEFT, output), output
        assert "patients.csv" in output, output
        assert (tmp_path / "patients.csv").is_file()
        assert not (tmp_path / PREPARED).exists()


class TestSettingsRechecked:
    """A command checks the settings that its bundle gives, before using them."""

    @pytest.mark.parametrize(
        ("command", "settings", "message"),
        [
            ("hash", {"patient_id": "study_id"}, msg.ID_COLUMN_RESERVED),
            ("hash", {"patient_id": "dob"}, msg.ID_COLUMN_IS_FIELD),
            ("hash", {"patient_id": ""}, msg.ID_COLUMN_INVALID),
            (
                "hash",
                {"hashing": HASHING | {"record_salt": {"field": "ward", "length": 3}}},
                msg.RECORD_SALT_NOT_A_FIELD,
            ),
            ("pack", {"patient_id": "study_id"}, msg.ID_COLUMN_RESERVED),
            ("pack", {"patient_id": ""}, msg.ID_COLUMN_INVALID),
            (
                "pack",
                {
                    "tables": {
                        "scores": SITE_TABLES["scores"] | {"primary_key": ["score"]}
                    }
                },
                msg.SITE_TABLES_NO_ID,
            ),
        ],
        ids=[
            "hash reserved id",
            "hash id is a field",
            "hash empty id",
            "hash salted by no field",
            "pack reserved id",
            "pack empty id",
            "pack table without the id",
        ],
    )
    def test_reported_alone(
        self, tmp_path: Path, command: str, settings: dict, message: Message
    ) -> None:
        """A setting that cannot be used is reported, and nothing else about it.

        No other check uses it. pprl bundles never writes such a bundle, but
        one could be edited by hand.
        """
        make_workspace(tmp_path)
        assert synthesize_exports(tmp_path, n=5) == 0
        if command == "pack":
            rc, output = run_in(tmp_path, ["hash"])
            assert rc == 0, output
            write_linkage(tmp_path)
        write_bundle(tmp_path, **settings)
        rc, output = run_in(tmp_path, [command])
        assert rc == 1, output
        failed = [line for line in output.splitlines() if line.startswith("[FAIL]")]
        assert len(failed) == 1, output
        assert shows(message, output), output


class TestHashTells:
    """What pprl hash tells the user as it runs, and what it leaves."""

    @staticmethod
    def _ready(folder: Path) -> None:
        make_workspace(folder)
        assert synthesize_exports(folder, n=5) == 0

    @pytest.mark.parametrize(
        ("tables", "patients", "told"),
        [(1, 1, 1), (10**9, 1, 1), (1, 10**9, 1), (10**9, 10**9, 0)],
        ids=["both large", "many patients", "large tables", "neither"],
    )
    def test_cancel_told_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        tables: int,
        patients: int,
        told: int,
    ) -> None:
        """How to cancel is told once, if the tables or the patients take a while."""
        self._ready(tmp_path)
        monkeypatch.setitem(_ui.STOPPABLE_FROM, "tables", tables)
        monkeypatch.setitem(_ui.STOPPABLE_FROM, "patients", patients)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        assert output.count(msg.STOPPABLE()) == told, output

    @pytest.mark.parametrize("problem", ["patient file", "table"])
    def test_tables_reported(self, tmp_path: Path, problem: str) -> None:
        """What was kept of the tables is shown, unless a table has a problem."""
        self._ready(tmp_path)
        if problem == "patient file":
            write_text(tmp_path / "patients.csv", "person_id,name\n1,x\n", replace=True)
        else:
            path = tmp_path / "tables" / "scores.csv"
            write_text(path, read_text(path).replace("\n", "\n\n", 1), replace=True)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 1, output
        kept = "[NOTE] scores: kept 5 of 5 rows."
        assert (kept in output) == (problem == "patient file"), output

    def test_redo_names_hash_file(self, tmp_path: Path) -> None:
        """A patient who can't be hashed is told of, with the hash file not to send."""
        self._ready(tmp_path)
        path = tmp_path / "patients.csv"
        header, first, *rest = read_text(path).splitlines()
        blank = first.split(",")[0] + "," * header.count(",")
        write_text(path, "\n".join([header, blank, *rest]) + "\n", replace=True)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc == 0, output
        redo = msg.REDO_HASHED(output="outbox/link/site_a.hashes.pprl")
        assert redo in output, output

    def test_written_together(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the hash file can't be written, neither it nor the prepared file is left.

        The prepared file is written first. The folder made for the hash file
        is removed.
        """
        self._ready(tmp_path)

        def broken(path: Path, *_args: object, **_kwargs: object) -> Never:
            Path(path).write_bytes(b"part of a file")
            raise OSError(errno.EIO, "the drive went away")

        monkeypatch.setattr(_hash, "write_hashes", broken)
        rc, output = run_in(tmp_path, ["hash"])
        assert rc != 0, output
        assert not (tmp_path / "site_a.prepared.pprl").exists()
        assert not (tmp_path / "outbox" / "link").exists(), "No folder is left"

    def test_unlocked_inputs(self, tmp_path: Path) -> None:
        """A hash file that is not locked names the files it was made from too."""
        hashes = pd.DataFrame({STUDY_ID: ["1"], "hash": ["qv8="]})
        made_from = {
            "kind": "prepared",
            "id": str(uuid.uuid4()),
            "site": "site_a",
            "inputs": [],
        }
        path = tmp_path / "site_a.hashes.pprl"
        _hash.write_hashes(
            path,
            hashes,
            provenance=provenance("site_a"),
            link_key=None,
            inputs=[made_from],
        )
        assert _pprl_file.read(path).header["inputs"] == [made_from]


class TestCsvChecked:
    """What the checks of a CSV file give the command that reads it."""

    @pytest.mark.parametrize(
        ("text", "need_rows", "rows", "whole"),
        [
            ("a,b\n1,2\n", True, 1, True),
            ("a,b\n", False, 0, True),
            ("a,b\n", True, 0, False),
            ("a,b\n1,2\n3\n", False, 1, False),
        ],
        ids=["rows", "header", "needed rows", "ragged"],
    )
    def test_rows_and_whole(
        self,
        tmp_path: Path,
        text: str,
        need_rows: bool,  # noqa: FBT001
        rows: int,
        whole: bool,  # noqa: FBT001
    ) -> None:
        """The rows that could be read are given, and whether all of them were.

        Without a file, there are none.
        """
        path = tmp_path / "t.csv"
        write_text(path, text)
        ctx = _ui.ValidationContext()
        df, read = _inputs.check_csv(
            ctx, "t", path, need_rows=need_rows, supplied=False
        )
        assert df is not None
        assert (len(df), read) == (rows, whole)
        assert ctx.has_failures is not whole
        assert _inputs.check_csv(ctx, "t", None, need_rows=False, supplied=False) == (
            None,
            False,
        )

    @pytest.mark.parametrize(
        ("text", "rows"),
        [("a,b\n", 0), ("a,b\n1,2\n3\n", 1), ("a,b\n3\n", None)],
        ids=["header", "some rows", "no rows read"],
    )
    def test_input_rows(self, tmp_path: Path, text: str, rows: int | None) -> None:
        """A file's rows are given, unless a problem left none to check."""
        write_text(tmp_path / "t.csv", text)
        ctx = _ui.ValidationContext()
        path, df = _inputs.check_input_csv(
            ctx,
            ("file", "contents"),
            "file",
            "a table",
            "t.csv",
            folder=tmp_path,
            supplied=False,
        )
        assert path == tmp_path / "t.csv"
        assert (None if df is None else len(df)) == rows


class TestPatientsChecked:
    """How hash checks the rows of the patient file."""

    @pytest.mark.parametrize("whole", [True, False])
    def test_nobody_only_when_whole(self, whole: bool) -> None:  # noqa: FBT001
        """No patient can be hashed is reported only if every row could be read.

        Otherwise the study's rows may be among those that could not.
        """
        fields = SYNTH_FIELDS | {
            "dob": SYNTH_FIELDS["dob"] | {"required_for_hashing": True}
        }
        columns = [SYNTH_ID, *SYNTH_FIELDS]
        df = pd.DataFrame(
            [["1", "Pat Example", "Boston", "MA", "02101", ""]],
            columns=columns,
            dtype=str,
        )
        ctx = _ui.ValidationContext()
        _patients._check_rows(
            ctx, df, SYNTH_ID, fields, "patients.csv", study={"1", "2"}, whole=whole
        )
        nobody = [
            detail for label, detail in ctx.rows if label == msg.Label.IDENTIFIERS
        ]
        assert len(nobody) == int(whole), ctx.rows
        assert all(shows(msg.PATIENTS_NOBODY, detail) for detail in nobody), ctx.rows


class TestPreparedFileChecked:
    """Pack checks the members of the prepared file that pprl hash wrote."""

    @staticmethod
    def _members_changed(
        folder: Path, change: Callable[[dict], None]
    ) -> tuple[str, str]:
        """Hash, change the prepared file's members, then pack.

        ``change`` edits the members in place. Pack must stop, with one
        problem only. Return that problem's line, and all of the output.
        """
        make_workspace(folder)
        assert synthesize_exports(folder, n=5) == 0
        rc, output = run_in(folder, ["hash"])
        assert rc == 0, output
        write_linkage(folder)
        path = folder / "site_a.prepared.pprl"
        prepared = _pprl_file.read(path)
        members = dict(prepared.members)
        change(members)
        write_again(path, members, prepared.header)
        rc, output = run_in(folder, ["pack"])
        assert rc == 1, output
        failed = [line for line in output.splitlines() if line.startswith("[FAIL]")]
        assert len(failed) == 1, output
        return failed[0], output

    def test_column_added(self, tmp_path: Path) -> None:
        """A column that pprl hash never writes is reported."""

        def change(members: dict) -> None:
            members[Member.STUDY_IDS] = members[Member.STUDY_IDS].assign(note="x")

        failed, output = self._members_changed(tmp_path, change)
        assert failed.startswith(f"[FAIL] {msg.Label.STUDY_IDS_COLUMNS}: "), failed
        assert shows(
            said(
                msg.UNEXPECTED_COLUMNS,
                name="site_a.prepared.pprl",
                columns="column note",
            ),
            output,
        ), output

    def test_column_missing(self, tmp_path: Path) -> None:
        """A member without the patient id column is reported."""

        def change(members: dict) -> None:
            members[Member.NOT_HASHED] = members[Member.NOT_HASHED].drop(
                columns=SYNTH_ID
            )

        failed, output = self._members_changed(tmp_path, change)
        assert failed.startswith(f"[FAIL] {msg.Label.NOT_HASHED_COLUMNS}: "), failed
        missing = said(msg.MISSING_COLUMNS, name="site_a.prepared.pprl")
        assert shows(missing, output), output
        assert f"the column {SYNTH_ID}." in failed, failed

    def test_patient_twice(self, tmp_path: Path) -> None:
        """A patient who is both hashed and not hashed makes the file damaged."""

        def change(members: dict) -> None:
            first = members[Member.STUDY_IDS][SYNTH_ID].iloc[0]
            members[Member.NOT_HASHED] = pd.concat(
                [
                    members[Member.NOT_HASHED],
                    pd.DataFrame({SYNTH_ID: [first], GROUP_ID: ["g"]}),
                ],
                ignore_index=True,
            )

        failed, output = self._members_changed(tmp_path, change)
        assert failed.startswith(f"[FAIL] {msg.Label.PREPARED_FILE}: "), failed
        assert shows(said(msg.FILE_DAMAGED, name="site_a.prepared.pprl"), output)


class TestHashFileChecks:
    """Each hash file that link reads is checked, whatever the others hold."""

    HASHES: ClassVar[dict[str, list[str]]] = {
        "usable": ["qv8=", "AAA="],
        "empty": [],
        "unreadable": ["qv8=", "qv8= "],
        "uneven": ["qv8=", "qg=="],
    }

    def _checked(
        self, folder: Path, names: list[str], **held: str
    ) -> list[tuple[str, str]]:
        """Check hash files, each site's holding hashes as ``held`` names them.

        A site that ``held`` leaves out has no hash file. Return the rows of
        problems found.
        """
        for site, hashes in held.items():
            rows = pd.DataFrame(
                {STUDY_ID: [str(i) for i in range(len(self.HASHES[hashes]))]}
                | {"hash": self.HASHES[hashes]},
                dtype=str,
            )
            _pprl_file.write(
                folder / f"{site}.hashes.pprl",
                "hashes",
                {"hashes": rows},
                provenance=provenance(site),
            )
        ctx = _ui.ValidationContext()
        check_hash_files(ctx, names, folder, provenance=provenance())
        return ctx.rows

    def test_too_few(self, tmp_path: Path) -> None:
        """One hash file is too few to link."""
        names = ["site_a.hashes.pprl"]
        assert self._checked(tmp_path, names, site_a="usable") == [
            (msg.Label.HASH_FILES, msg.HASHES_NOT_LIST(value=_wording.shown(names)))
        ]

    def test_not_locked(self, tmp_path: Path) -> None:
        """Link reads only locked hash files, and reports each one that is not."""
        sites = ("site_a", "site_b", "site_c")
        for site in sites:
            self._checked(tmp_path, [], **{site: "usable"})
        ctx = _ui.ValidationContext()
        names = [f"{site}.hashes.pprl" for site in sites]
        check_hash_files(ctx, names, tmp_path, provenance=provenance(), locked=True)
        assert ctx.rows == [
            (
                msg.Label.HASH_FILE(n=n),
                msg.HASHES_NOT_LOCKED(name=name, site=site),
            )
            for n, (name, site) in enumerate(zip(names, sites, strict=True), start=1)
        ]

    def test_one_site_twice(self, tmp_path: Path) -> None:
        """A site's hash file given twice is reported once, by the site's name."""
        names = ["site_a.hashes.pprl"] * 2
        assert self._checked(tmp_path, names, site_a="usable") == [
            (msg.Label.SITE_PAIRING, msg.DUPLICATE_SITES(sites="site_a"))
        ]

    @pytest.mark.parametrize(
        "held",
        [
            {"site_a": "empty", "site_b": "uneven", "site_c": "unreadable"},
            {"site_b": "unreadable", "site_c": "uneven"},
        ],
        ids=["empty first", "missing first"],
    )
    def test_every_file_checked(self, tmp_path: Path, held: dict[str, str]) -> None:
        """A problem with one file is reported for that file, and the next is checked.

        Each problem names its file, and the file's place in the list. Every
        file is read before any file's hashes are.
        """
        names = [f"{site}.hashes.pprl" for site in ("site_a", "site_b", "site_c")]
        read, hashes = [], []
        for n, name in enumerate(names, start=1):
            held_there = held.get(name.removesuffix(".hashes.pprl"))
            if held_there is None:
                what = msg.FILE_KINDS["hashes"]
                read.append(
                    (msg.Label.HASH_FILE(n=n), msg.FILE_NOT_FOUND(what=what, name=name))
                )
            elif held_there == "empty":
                read.append((msg.Label.HASH_RECORDS(n=n), msg.FILE_NO_ROWS(name=name)))
            elif held_there == "unreadable":
                hashes.append(
                    (msg.Label.HASH_VALUES(n=n), msg.HASHES_UNREADABLE(name=name))
                )
            elif held_there == "uneven":
                hashes.append(
                    (msg.Label.HASH_VALUES(n=n), msg.HASHES_UNEVEN(name=name))
                )
        assert self._checked(tmp_path, names, **held) == read + hashes


class TestLinkageRules:
    """How link groups records."""

    def test_one_record_per_site(self, tmp_path: Path) -> None:
        """A group never holds two records from one site.

        When two records from one site both match a third record, only the
        closer pair is grouped.
        """
        hashes = [
            _hash_file(tmp_path, "site_a", [(0, 99), (15, 114)]),  # 0.95, 0.90 to b
            _hash_file(tmp_path, "site_b", [(5, 104)]),
        ]
        assert _groups(tmp_path, hashes, 0.85) == [[("site_a", "1"), ("site_b", "1")]]

    def test_same_hashes_at_one_site(self, tmp_path: Path) -> None:
        """Two records of one site never share a group id, even with the same hash.

        Only one of them links to the other site's matching record, and each
        record in the site's linkage file has a group id of its own.
        """
        hashes = [
            _hash_file(tmp_path, "site_a", [(0, 99), (0, 99)]),
            _hash_file(tmp_path, "site_b", [(0, 99)]),
        ]
        [group] = _groups(tmp_path, hashes, 0.85, keep=True)
        assert [site for site, _ in group] == ["site_a", "site_b"], group
        rows = _pprl_file.read(tmp_path / "site_a.linkage.pprl").members["linkage"]
        assert list(rows["study_id"]) == ["1", "2"]
        assert rows["group_id"].is_unique

    def test_chains(self, tmp_path: Path) -> None:
        """With three sites, a chain of two matches is grouped, but not one of three.

        A group where 1 of 2 pairs is above the threshold is formed. A fourth
        record that matches only the third is not added (1 of 3 pairs).
        """
        # Neighbors share 80 of their 100 bits (0.8). Records two apart share
        # 60 (0.6), and records three apart share 40 (0.4).
        ranges = {"site_a": (0, 99), "site_b": (20, 119), "site_c": (40, 139)}
        hashes = [_hash_file(tmp_path, s, [r]) for s, r in ranges.items()]
        chain = [("site_a", "1"), ("site_b", "1"), ("site_c", "1")]
        assert _groups(tmp_path, hashes, 0.7) == [chain]

        hashes.append(_hash_file(tmp_path, "site_d", [(60, 159)]))
        assert _groups(tmp_path, hashes, 0.7) == [chain], "site_d stays apart"

    def test_site_order_breaks_ties(self, tmp_path: Path) -> None:
        """Of two pairs with the same score, the one between earlier sites joins first.

        site_b's record scores 0.8 with both site_a's and site_c's, and site_c's
        is already grouped with site_d's (0.9). Whichever pair joins first, the
        chain rule then keeps the other record out.
        """
        ranges = {
            "site_a": (0, 99),
            "site_b": (20, 119),
            "site_c": (40, 139),
            "site_d": (50, 149),
        }
        hashes = {s: _hash_file(tmp_path, s, [r]) for s, r in ranges.items()}
        a, b, c, d = (("site_" + s, "1") for s in "abcd")
        in_order = _groups(tmp_path, list(hashes.values()), 0.75)
        assert sorted(in_order) == sorted([[a, b], [c, d]])
        reversed_order = _groups(tmp_path, list(hashes.values())[::-1], 0.75)
        assert sorted(reversed_order) == [sorted([b, c, d])]

    def test_chain_rule_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The chain rule is pprl's own setting, passed to the solver.

        The strict rule (every pair above the threshold) would split the chain.
        """
        ranges = {"site_a": (0, 99), "site_b": (20, 119), "site_c": (40, 139)}
        hashes = [_hash_file(tmp_path, s, [r]) for s, r in ranges.items()]
        monkeypatch.setattr("pprl_kit._link.CHAIN_AGREEMENT", 1.0)
        assert _groups(tmp_path, hashes, 0.7) == [[("site_a", "1"), ("site_b", "1")]]
