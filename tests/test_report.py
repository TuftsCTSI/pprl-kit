"""Test which receipts the final report uses, and how it shows counts."""

import json
import math
import re
from typing import TYPE_CHECKING

import pytest

from pprl_kit import _report
from pprl_kit._histogram import histogram_svg
from pprl_kit._io import write_text
from pprl_kit._log import Recorded, record
from pprl_kit._messages import REPORT_NOT_HASHED, REPORT_TIMES, REPORT_UNUSED
from pprl_kit._people import read_people
from pprl_kit._shared import now, running_build
from pprl_kit._typst import literal, pdf
from tests.helpers.project import (
    OTHER_CODE,
    OTHER_PACKAGES,
    PROJECT_SETTINGS,
    TEST_PROJECT,
    people,
    with_sites,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pprl_kit._facts import Linkage, SitePair

SITES = ["site_a", "site_b"]


def _linked(
    linked: int, weak: int, records: tuple[int, int], sites: list[str]
) -> _report._Data:
    """Make a report's data for two sites, with ``linked`` patients at both."""
    of_site = dict(zip(sites, records, strict=True))
    pair: SitePair = {
        "sites": sites,
        "linked": linked,
        "linked_pairs": linked,
        "weak": weak,
        "bit_correlation": None,
        "records": of_site,
        "candidates": dict.fromkeys(sites, linked),
        "ambiguous": dict.fromkeys(sites, 0),
        "near": {
            site: {"sample": count, "in_sample": 0, "estimate": 0}
            for site, count in of_site.items()
        },
        "false": {"estimate": 0, "low": 0, "high": 1},
    }
    linkage: Linkage = {
        "threshold": 0.9,
        "review_band": [0.85, 0.95],
        "pairs": [pair],
        "rare_combinations": {"combinations": 0, "groups": 0},
        "groups_by_sites": {"1": sum(records) - 2 * linked, "2": linked},
        "best": [0] * 99 + [sum(records)],
    }
    known: dict[str, dict] = {
        site: {
            "cohort": count,
            "kept": count,
            "not_hashed": dict.fromkeys(REPORT_NOT_HASHED, 0),
            "records": count,
        }
        for site, count in of_site.items()
    }
    return _report._Data(
        project=PROJECT_SETTINGS | {"tables": {}},
        people=read_people(with_sites(sites)),
        known={**known, "link": {"linkage": linkage}},
        received=_report._Received({}, [], []),
        coordinator=_report._read_runs([]),
    )


def _sections(
    linked: int, weak: int, records: tuple[int, int], sites: list[str] = SITES
) -> dict[str, str]:
    data = _linked(linked, weak, records, sites)
    return _report._write_sections(
        data, _report._Cells(_report._facts.counts(data.known), set())
    )


@pytest.mark.parametrize("sites", [SITES, ["report", "no_row"]])
def test_exact_counts(sites: list[str]) -> None:
    """Every count is exact, however small it is, or close to its total.

    The share and the warnings follow from the counts. This is so even for sites whose
    names are words that the report uses itself.
    """
    small, large = sites
    sections = _sections(3, 2, (9, 3000), sites)
    for section, shown in (
        ("hash", f'"{small}", "9"'),
        ("hash", f'"{large}", "3,000"'),
        ("hash", '"Total", "3,009"'),
        ("link", f'"{small}, {large}", "3", "33.3%", flag("2"), flag("66.7%")'),
        ("link", '"3,003"'),
    ):
        assert shown in sections[section], (shown, sections[section])
    link = _sections(1495, 0, (1500, 3000), sites)["link"]
    assert 'flag("1,495"), flag("99.7%")' in link, link


def test_none_linked() -> None:
    """A pair of sites that links no records is marked."""
    assert 'flag("0")' in _sections(0, 0, (9, 3000))["link"]


@pytest.mark.parametrize(
    ("threshold", "band", "named"),
    [
        (0.0, [0.0, 0.05], {"weak pairs"}),
        (0.875, [0.825, 0.925], {"near misses", "weak pairs"}),
        (1.0, [0.95, 1.0], {"near misses"}),
    ],
)
def test_histogram_names_bands(
    threshold: float, band: list[float], named: set[str]
) -> None:
    """The histogram names each band beside the threshold, unless it has no width."""
    linkage: Linkage = _linked(3, 0, (9, 9), SITES).known["link"]["linkage"]
    linkage["threshold"], linkage["review_band"] = threshold, band
    svg = histogram_svg(linkage)
    assert f">threshold {threshold:g}</text>" in svg, svg
    for name in ("near misses", "weak pairs"):
        shown = all(f">{word}</text>" in svg for word in name.split())
        assert shown == (name in named), name
    pdf(f'#image(bytes({literal(svg)}), format: "svg")', now())


def test_check_is_not_hashing() -> None:
    """A run of pprl hash that only checked the exports does not count as hashing.

    The report reads the site's hashing from its last run that hashed.
    """
    run = {"participant": "site_a", "command": "hash", "exit_code": 0}
    hashed = run | {"kept": 9, "records": 9}
    checked = run | {"kept": 8, "checked": True}
    runs = _report._Runs()
    _report._read_run(runs, checked)
    assert "hash" not in runs.ran, runs.ran
    _report._read_run(runs, hashed)
    _report._read_run(runs, checked)
    assert runs.ran["hash"] == hashed, runs.ran


def test_participant_with_roles() -> None:
    """A participant's one receipt gives the counts of every role that they have.

    The report finds them under the participant, whose label names each role as the
    diagram does.
    """
    entries = [p for p in people(SITES) if p.get("role") != "recipient"]
    [merge_agent] = [p for p in entries if p.get("role") == "merge"]
    merge_agent["role"] = ["merge", "recipient"]
    known = {
        "merge": {
            "merge": {"scores": [{"partition": None, "columns": {}}]},
            "people_by_sites": {"1": 5, "2": 7},
            "tables": {"scores": 12},
        }
    }
    data = _report._Data(
        project={"output": "merged_dataset", "tables": {}},
        people=read_people({"sites": list(SITES), "people": entries}),
        known=known,
        received=_report._Received({}, ["merge"], []),
        coordinator=_report._read_runs([]),
    )
    cells = _report._Cells(_report._facts.counts(data.known), set())
    merged = _report._merged(data, cells)
    assert '"scores", "12"' in merged, "The recipient's rows unpacked"
    assert "#missing" not in merged, merged
    summary = _report._summary(data)
    assert summary["not_received"] == 'flag("Merge agent / Recipient")', summary


def _logged(command: str, exit_code: int = 0, build: dict | None = None) -> str:
    """Return the record of one of site_a's runs.

    ``build`` has the release, the code or the packages of another build.
    """
    run = Recorded({"participant": "site_a", "command": command})
    text = record("site_a", f"pprl {command}", run, [], exit_code)
    for key, value in (build or {}).items():
        ours = f'"{key}": {json.dumps(getattr(running_build(), key))}'
        assert ours in text, text
        text = text.replace(ours, f'"{key}": {json.dumps(value)}')
    return text


def _with_facts(logged: str, facts: dict) -> str:
    """Return the record ``logged`` with ``facts`` in place of its own."""
    before, lead, rest = logged.partition(_report._facts.LEAD)
    line, end, after = rest.partition("\n")
    return before + lead + json.dumps(json.loads(line) | facts) + end + after


def _received(folder: Path, *runs: str) -> _report._Received:
    """Read site_a's receipt, with ``runs`` in it, as pprl report does."""
    write_text(folder / "site_a.receipt.txt", "".join(runs))
    saved = _report._Saved(None, {})
    return _report._receipts(folder, ["site_a"], saved, TEST_PROJECT)


@pytest.mark.parametrize(
    "differs",
    [
        {},
        {"project": "another project"},
        {"bundle_set": "another set"},
        {"participant": "site_b"},
    ],
    ids=["none", "project", "bundle set", "participant"],
)
def test_other_project(tmp_path: Path, differs: dict[str, str]) -> None:
    """A receipt is set aside if it names another project, bundle set or participant."""
    saved = _report._Saved("this set", {})
    facts = {"project": TEST_PROJECT, "bundle_set": saved.bundle_set} | differs
    text = _with_facts(_logged("destroy"), facts)
    write_text(tmp_path / "site_a.receipt.txt", text)
    received = _report._receipts(tmp_path, ["site_a"], saved, TEST_PROJECT)
    assert (list(received.used), received.unused) == (
        ([], [REPORT_UNUSED["other project"](owner="site_a")])
        if differs
        else (["site_a"], [])
    )


@pytest.mark.parametrize("build", [{"release": "0.0.1"}, {"code": OTHER_CODE}])
def test_other_build(tmp_path: Path, build: dict[str, str]) -> None:
    """A receipt is set aside if another build did any of its work.

    It is listed as such, even if the other build is of the same release.
    """
    received = _received(tmp_path, _logged("hash", build=build), _logged("destroy"))
    assert received.unused == [REPORT_UNUSED["other build"](owner="site_a")]
    assert not received.used, received.used
    assert not received.not_received, received.not_received


def test_other_packages(tmp_path: Path) -> None:
    """A receipt from a build with other package versions is set aside.

    The report names each package that differs once, with both versions. It shows
    nothing that is not a package's name or version.
    """
    ran = _logged("hash", build={"packages": OTHER_PACKAGES})
    received = _received(tmp_path, ran, ran, _logged("destroy"))
    [unused] = received.unused
    ours = running_build().packages["numpy"]
    assert unused == REPORT_UNUSED["other packages"](
        owner="site_a", theirs="numpy 0.0.1", ours=f"numpy {ours}"
    )
    assert not received.used, received.used
    (tmp_path / "site_a.receipt.txt").unlink()
    odd = _logged("hash", build={"packages": {"numpy": "some other text"}})
    received = _received(tmp_path, odd, _logged("destroy"))
    assert received.unused == [REPORT_UNUSED["other build"](owner="site_a")]


def test_other_build_refused(tmp_path: Path) -> None:
    """If another build refused to run, the receipt is not set aside.

    The participant then installed the right build, which did the work.
    """
    received = _received(
        tmp_path,
        _logged("hash", 1, {"code": OTHER_CODE}),
        _logged("hash"),
        _logged("destroy"),
    )
    assert not received.unused, received.unused
    assert "hash" in received.used["site_a"].ran, received.used


@pytest.mark.parametrize(
    ("damaged", "took"),
    [
        ({"seconds": math.inf}, ""),
        ({"seconds": math.nan}, ""),
        ({"seconds": 1e300}, ""),
        ({"seconds": 10**30}, ""),
        ({"seconds": -5}, ""),
        ({"seconds": "5"}, ""),
        ({"seconds": [5]}, ""),
        ({"seconds": True}, ""),
        ({"seconds": None}, ""),
        ({"started": "9999-12-31T23:59:59-12:00"}, "5 s"),
        ({"started": "0001-01-01T00:00:00+14:00"}, "5 s"),
        ({"started": "yesterday"}, "5 s"),
    ],
    ids=str,
)
def test_impossible_times(tmp_path: Path, damaged: dict, took: str) -> None:
    """A time that cannot be right is left blank, and the receipt is still used.

    The report does not show an earlier run's times in its place.
    """

    def timeline(*runs: str) -> str:
        data = _linked(3, 0, (9, 9), SITES)
        data.received = _received(tmp_path, *runs)
        (tmp_path / "site_a.receipt.txt").unlink()
        assert not data.received.unused, data.received.unused
        return _report._timeline(data)

    usual = {"started": "2026-01-15T12:00:00+00:00", "seconds": 5}
    good = _with_facts(_logged("hash"), usual)
    row = f'"{REPORT_TIMES["hash"]}", "site_a", '
    assert re.search(row + r'"2026-01-1\d \d\d:\d\d", "5 s"', timeline(good))
    bad = [_with_facts(_logged(c), usual | damaged) for c in ("hash", "destroy")]
    shown = timeline(good, *bad)
    assert f'{row}"", "{took}"' in shown, shown
