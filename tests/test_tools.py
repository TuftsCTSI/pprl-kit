"""Test that the developer tools refuse bad settings, and report what they measure."""

from typing import TYPE_CHECKING

import pytest

from pprl_kit import _messages as pprl_msg
from pprl_kit._io import write_text
from tests.benchmarks import report
from tests.helpers.data import run_scenario, two_site_scenario
from tests.helpers.output import shows
from tests.helpers.project import HASHING, SITES, SYNTH_FIELDS, SYNTH_ID, write_yaml
from tests.helpers.workspaces import files_in, run_in
from tools import messages as msg

if TYPE_CHECKING:
    from pathlib import Path

    from pprl_kit._wording import Message

SCENARIO = {
    "seed": 2026,
    "sites": ["site_a", "site_b"],
    "outputs": ["patients"],
    "generated_individuals": [{"sites": ["site_a", "site_b"], "count": 5}],
}


def _individual(**details: object) -> dict:
    return {"individuals": [{"source_value": "a"} | details]}


def _group(**details: object) -> dict:
    return {"generated_individuals": [{"sites": ["site_a"], "count": 1} | details]}


# Each mistake in a scenario: what is changed, where it is found, and the message.
SCENARIO_MISTAKES: list[tuple[dict, str, Message]] = [
    ({"seed": [1, 2]}, "seed:", msg.SCENARIO_BAD_SEED),
    ({"outputs": ["pii"]}, "outputs:", msg.SCENARIO_UNKNOWN_OUTPUT),
    ({"sites": ["has spaces"]}, "sites:", pprl_msg.NAMES_BAD_CHARACTERS),
    ({"colour": "teal"}, "colour:", msg.SCENARIO_UNKNOWN_KEY),
    (
        {"condition_occurrence": []},
        "write `condition`",
        msg.SCENARIO_SHORT_TABLE_NAME,
    ),
    (
        _individual(person_source_value="b"),
        "person_source_value",
        msg.SCENARIO_SHORT_COLUMN_NAME,
    ),
    (_group(count="ten"), "[1].count", msg.SCENARIO_WRONG_TYPE),
    (_group(sites=["site_z"]), "[1].sites", msg.SCENARIO_UNKNOWN_SITE),
    (
        _group(modules={"flu": {}}) | {"measurement_years": [2023, 2024]},
        "modules.flu",
        msg.SCENARIO_UNKNOWN_MODULE,
    ),
    (
        _group(modules={"hypertension": {}}),
        "`measurement_years`",
        msg.SCENARIO_MISSING,
    ),
    (
        _group(modules={"hypertension": {}}) | {"measurement_years": [2025, 2023]},
        "measurement_years:",
        msg.SCENARIO_YEAR_SPAN,
    ),
    ({"pii": {"name": {"missing": 1.5}}}, "pii.name.missing", msg.SCENARIO_RATE),
    (
        _individual(at_sites={"site_b": {"nickname": "Jo"}}),
        "at_sites.site_b.nickname",
        msg.SCENARIO_NOT_PII_OR_PERSON,
    ),
    (
        _individual(at_sites={"site_b": {"year_of_birth": 1990}}),
        "at_sites.site_b.year_of_birth",
        msg.SCENARIO_FIXED_PERSON_COLUMN,
    ),
    (
        {"event_sharing": {"one_site": 0.5, "all_sites": 0.4}},
        "not 0.9",
        msg.SCENARIO_SHARING_TOTAL,
    ),
    (
        {"relatives": {"family": 1, "twin": 0.5}},
        "up to 1.5",
        msg.SCENARIO_RELATIVES_TOTAL,
    ),
    (
        {"site_coverage": {"site_z": ["hypertension"]}},
        "site_coverage.site_z",
        msg.SCENARIO_UNKNOWN_SITE,
    ),
    ({"person_ids": "random"}, "person_ids:", msg.SCENARIO_PERSON_IDS),
    (
        {"care_site": [{"source_value": "chc", "sites": ["site_z"]}]},
        "care_site[1].sites",
        msg.SCENARIO_UNKNOWN_SITE,
    ),
    ({"sites": []}, "sites:", msg.SCENARIO_NO_SITES),
    ({"outputs": []}, "outputs:", msg.SCENARIO_NO_OUTPUTS),
    ({"measurement": []}, "measurement:", msg.SCENARIO_PERSON_ROWS_AT_TOP),
    (
        {"concept": [{"name": "flu", "id": i} for i in (1, 2)]},
        "concept[2]",
        msg.SCENARIO_NAME_TAKEN,
    ),
    ({"individuals": "a"}, "individuals:", msg.SCENARIO_NOT_LIST),
    ({"individuals": ["a"]}, "individuals[1]", msg.SCENARIO_NOT_MAPPING_VALUE),
    (
        {"individuals": [{"source_value": name, "id": 7} for name in ("a", "b")]},
        "individuals[2].id",
        msg.SCENARIO_ID_TAKEN,
    ),
    (
        {"individuals": [{"source_value": "a"}, {"source_value": "a"}]},
        "individuals:",
        msg.SCENARIO_SOURCE_VALUE_TAKEN,
    ),
    (_individual(zip=2118), "individuals[1].zip", msg.SCENARIO_ZIP_UNQUOTED),
    (
        _individual(birth_datetime="1990-01-01"),
        "[1].birth_datetime",
        msg.SCENARIO_BIRTH_DATETIME,
    ),
    (
        _individual(sites=["site_a"], at_sites={"site_b": {"city": "Boston"}}),
        "at_sites.site_b",
        msg.SCENARIO_NOT_AT_SITE,
    ),
    (_individual(visit=[]), "[1].visit", msg.SCENARIO_VISIT_TABLE),
    (
        _individual(care_site=[]),
        "[1].care_site",
        msg.SCENARIO_SHARED_TABLE_ON_INDIVIDUAL,
    ),
    (
        _individual(condition=[{"concept_id": 1}]),
        "condition[1]",
        msg.SCENARIO_NO_START_DATE,
    ),
    (
        _individual(condition=[{"concept_id": "flu", "start_date": "2023-01-05"}]),
        "condition[1].concept_id",
        msg.SCENARIO_UNKNOWN_NAME,
    ),
    (
        _individual(condition=[{"concept_id": 1, "start_date": "5 January"}]),
        "condition[1].start_date",
        msg.SCENARIO_WRONG_TYPE,
    ),
    (
        _individual(
            condition=[
                {
                    "concept_id": 1,
                    "start_date": "2023-01-05",
                    "visit": {"concept_id": i},
                }
                for i in (9201, 9202)
            ]
        ),
        "2023-01-05",
        msg.SCENARIO_VISIT_CONFLICT,
    ),
    (
        {"person_attributes": {"race_concept_id": {"pool": []}}},
        "race_concept_id.pool",
        msg.SCENARIO_EMPTY_POOL,
    ),
    (
        {
            "person_attributes": {
                "race_concept_id": {"pool": [{"value": 1, "weight": 0}]}
            }
        },
        "pool[1].weight",
        msg.SCENARIO_BAD_WEIGHT,
    ),
    (
        {
            "person_attributes": {
                "race_concept_id": {
                    "change_rate": 1,
                    "pool": [{"value": 1, "weight": 1}],
                }
            }
        },
        "race_concept_id",
        msg.SCENARIO_POOL_TOO_SMALL,
    ),
    (
        {"pii": {"name": {"typos": {"rate": 0.5, "max_edits": 0}}}},
        "typos.max_edits",
        msg.SCENARIO_BAD_MAX_EDITS,
    ),
]
# Each mistake in a scenario's files: the text of each file by name, where the
# mistake is found, and the message.
SCENARIO_FILE_MISTAKES: list[tuple[dict[str, str], str, Message]] = [
    ({"1.yml": "seed: [1\n"}, "1.yml", msg.SCENARIO_NOT_YAML),
    ({"1.yml": "seed: 1\nseed: 2\n"}, "1.yml", msg.SCENARIO_LINE_REPEATED),
    ({"1.yml": "- seed\n"}, "1.yml", msg.SCENARIO_NOT_MAPPING),
    ({"1.yml": "seed: 1\n", "2.yml": "seed: 2\n"}, "2.yml", msg.SCENARIO_KEY_REPEATED),
    ({"first.yml": "seed: 1\n"}, "first.yml", msg.SCENARIO_FILE_UNNUMBERED),
]
# Each mistake in a sweep's settings, in the same way.
SWEEP_MISTAKES: list[tuple[dict, str, Message]] = [
    ({"colour": "teal"}, "colour", pprl_msg.CONFIG_UNKNOWN_KEYS),
    ({"thresholds": [0.9, 1.5]}, "[0.9, 1.5]", msg.THRESHOLDS_INVALID),
    ({"patients": ["sites/site_a/patients.csv"]}, "", msg.SWEEP_PATIENTS_NOT_LIST),
    (
        {"patients": ["sites/site_a/patients.csv", "missing.csv"]},
        "missing.csv",
        pprl_msg.FILE_NOT_FOUND,
    ),
    ({"assessment": "yes"}, "`assessment`", msg.CONFIG_NOT_TRUE_FALSE),
    ({"fields": [SYNTH_FIELDS, "name"]}, "", pprl_msg.FIELDS_NOT_SETTINGS),
    (
        {"hashing": HASHING | {"fill": 5}},
        "is 5",
        pprl_msg.FILL_INVALID,
    ),
    ({"output": "../sweep.csv"}, "output", pprl_msg.NAME_OUTSIDE),
    ({"workers": 0}, "is 0", msg.WORKERS_INVALID),
]
# Each mistake in the rows of a patient file that a sweep reads, in the same
# way. Each row is an id, a name and a city.
PATIENT_MISTAKES: list[tuple[list[tuple[str, str, str]], str, Message]] = [
    ([], "patients.csv", pprl_msg.FILE_NO_ROWS),
    (
        [("1", "Ana Example", "Boston"), ("", "Bo Example", "Salem")],
        "row 3",
        msg.IDS_INVALID,
    ),
    (
        [("1", "Ana Example", "Boston"), ("1", "Bo Example", "Salem")],
        "rows 2, 3",
        msg.DUPLICATE_IDS,
    ),
    ([("1", "", ""), ("2", "", "")], "rows 2, 3", msg.NO_IDENTIFIERS),
]


def _refused(folder: Path, tool: str, where: str, message: Message) -> None:
    """Run ``tool``, which should show ``message`` and ``where``, and write nothing."""
    before = files_in(folder)
    rc, output = run_in(folder, [tool, f"{tool}.yml"])
    assert rc == 1, output
    assert shows(message, output), output
    assert where in " ".join(output.split()), output
    assert files_in(folder) == before


class TestTools:
    """The developer tools, given settings they cannot use."""

    @pytest.mark.parametrize(("changes", "where", "message"), SCENARIO_MISTAKES)
    def test_scenario_mistakes(
        self, tmp_path: Path, changes: dict, where: str, message: Message
    ) -> None:
        """Synth refuses a scenario with a mistake, and says where it is."""
        write_yaml(tmp_path / "synth.yml", SCENARIO | changes)
        _refused(tmp_path, "synth", where, message)

    @pytest.mark.parametrize(("files", "where", "message"), SCENARIO_FILE_MISTAKES)
    def test_scenario_file_mistakes(
        self, tmp_path: Path, files: dict[str, str], where: str, message: Message
    ) -> None:
        """Synth refuses a folder with a mistake in a file, and names the file."""
        (tmp_path / "synth.yml").mkdir()
        for name, text in files.items():
            write_text(tmp_path / "synth.yml" / name, text)
        _refused(tmp_path, "synth", where, message)

    @pytest.mark.parametrize(("rows", "where", "message"), PATIENT_MISTAKES)
    def test_patient_mistakes(
        self,
        tmp_path: Path,
        rows: list[tuple[str, str, str]],
        where: str,
        message: Message,
    ) -> None:
        """Sweep refuses a patient file with rows it cannot use, and names the rows."""
        for site in SITES:
            lines = [(SYNTH_ID, "name", "city"), *rows]
            text = "".join(f"{','.join(line)}\n" for line in lines)
            (tmp_path / site).mkdir()
            write_text(tmp_path / site / "patients.csv", text)
        fields = {name: SYNTH_FIELDS[name] for name in ("name", "city")}
        write_yaml(
            tmp_path / "sweep.yml",
            {
                "patients": [f"{site}/patients.csv" for site in SITES],
                "patient_id": SYNTH_ID,
                "fields": {
                    name: field | {"share": 0.5} for name, field in fields.items()
                },
                "hashing": HASHING,
                "thresholds": [0.9],
                "assessment": False,
            },
        )
        _refused(tmp_path, "sweep", where, message)

    def test_sweep_mistakes(self, tmp_path: Path) -> None:
        """Sweep refuses settings with a mistake, and says what it is."""
        assert run_scenario(tmp_path, two_site_scenario(shared=5), "sites") == 0
        settings = {
            "patients": [f"sites/{site}/patients.csv" for site in SITES],
            "patient_id": SYNTH_ID,
            "fields": SYNTH_FIELDS,
            "hashing": HASHING,
            "thresholds": [0.9],
            "assessment": True,
        }
        for changes, where, message in SWEEP_MISTAKES:
            (tmp_path / "sweep.yml").unlink(missing_ok=True)
            write_yaml(tmp_path / "sweep.yml", settings | changes)
            _refused(tmp_path, "sweep", where, message)
        for left_out in settings:
            (tmp_path / "sweep.yml").unlink()
            rest = {k: v for k, v in settings.items() if k != left_out}
            write_yaml(tmp_path / "sweep.yml", rest)
            rc, output = run_in(tmp_path, ["sweep", "sweep.yml"])
            assert rc == 1, output
            assert f"`{left_out}`" in output

    def test_sweep_of_shares(self, tmp_path: Path) -> None:
        """Sweep tries every set of shares, and suggests settings."""
        assert run_scenario(tmp_path, two_site_scenario(shared=5), "sites") == 0
        name, city = SYNTH_FIELDS["name"], SYNTH_FIELDS["city"]
        write_yaml(
            tmp_path / "sweep.yml",
            {
                "patients": [f"sites/{site}/patients.csv" for site in SITES],
                "patient_id": SYNTH_ID,
                "fields": [
                    {"name": name | {"share": 1}},
                    {"name": name | {"share": 0.7}, "city": city | {"share": 0.3}},
                ],
                "hashing": HASHING,
                "thresholds": [0.9, 0.95],
                "assessment": False,
            },
        )
        rc, output = run_in(tmp_path, ["sweep", "sweep.yml"])
        assert rc == 0, output
        assert "Configuration 2/2 (name=0.7, city=0.3): done" in output
        assert shows(msg.SWEEP_SUGGESTED, output), output

    @pytest.mark.parametrize("tool", ["synth", "sweep"])
    def test_no_file(self, tmp_path: Path, tool: str) -> None:
        """A tool says when it is given no file, or one that is not there."""
        for argv, message in (
            ([tool], msg.TOOL_USAGE),
            ([tool, "missing.yml"], msg.INPUT_NOT_FOUND),
        ):
            rc, output = run_in(tmp_path, argv)
            assert rc == 1, output
            assert shows(message, output), output


def _benchmark(command: str, size: int, steps: dict, memory: int | None) -> dict:
    """Make up a benchmark's result, for a command that takes a second to start."""
    return {
        "stats": {"mean": sum(steps.values()) + 1},
        "extra_info": {
            "command": command,
            "size": size,
            "memory": memory,
            "steps": steps,
        },
    }


class TestBenchmarkReport:
    """The report on the benchmarks' results."""

    def test_steps(self) -> None:
        """Each step has a row, with its time and shares at the largest size.

        A command whose peak memory is unknown is reported too.
        """
        results, expected = [], []
        for command in ("hash", "link", "pack", "merge"):
            shares = report.bar_shares(command, 1000)
            assert sum(shares.values()) == pytest.approx(1)
            each = 1 / len(shares)
            results += [
                _benchmark(command, 1000, dict.fromkeys(shares, 3.0), None),
                _benchmark(command, 100, dict.fromkeys(shares, 7.0), None),
            ]
            expected += [
                f"| {command} | {words} | 3.0 s | {each:.1%} | {share:.1%} |"
                for words, share in shares.items()
            ]
        shown = report.table({"benchmarks": results}).splitlines()
        assert [line for line in shown if line.count("%") == 2] == expected
        assert "| hash | 1,000 | 22.0 s | unknown |" in shown
