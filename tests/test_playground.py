"""Test that the playground shows pprl as a user would see it."""

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests import playground
from tests.helpers.output import shows
from tests.helpers.project import SITES
from tests.helpers.workspaces import run_in
from tests.usability_cases import CASES

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _own_playground(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests out of the developer's own playground."""
    folder = tmp_path / "playground"
    monkeypatch.setattr(playground, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(playground, "PLAYGROUND", folder)
    monkeypatch.setattr(playground, "OURS", folder / ".playground")
    monkeypatch.setattr(playground, "INPUTS", tmp_path / "inputs")


def _run_here(
    command: list[str],
    *,
    cwd: Path,
    input: str | None,  # noqa: A002 (subprocess.run's name)
) -> subprocess.CompletedProcess[str]:
    """Run a command of the playground's in this process, which is much faster."""
    if command[1:2] == ["-m"]:
        argv = [command[2].removeprefix("tools."), *command[3:]]
    else:
        argv = command[1:]
    code, shown = run_in(cwd, argv, answers=input)
    sys.stdout.write(shown)
    return subprocess.CompletedProcess(command, code)


@pytest.mark.parametrize("command", ["pprl", "bundles", "unpack"])
def test_errors_shows_every_rejection(
    command: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of a command's rejected cases is run, and shows its own message."""
    monkeypatch.setattr(playground, "run_text", _run_here)
    rejected = [
        case for case in CASES if case.command == command and case.outcome == "rejected"
    ]

    playground.main(["errors", command])

    shown = capsys.readouterr().out
    for case in rejected:
        assert f"the user {case.did}." in shown, "Each case should be named"
        for says in case.says_all:
            assert shows(says, shown), f"{case.did}: expected {says!r}"


def test_try_before_workspace(capfd: pytest.CaptureFixture[str]) -> None:
    """A command that makes the workspace runs in a folder that is not yet one."""
    case = next(c for c in CASES if c.command == "invite" and c.outcome == "rejected")
    case_id = next(i for i, c in playground._case_ids().items() if c is case)

    playground.main(["try", case_id])

    captured = capfd.readouterr()
    for says in case.says_all:
        assert shows(says, captured.out + captured.err), f"Expected {says!r}"


def test_messy_demo_finishes(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every site's messy export is refused once, and the project still finishes."""
    monkeypatch.setattr(playground, "run_text", _run_here)

    playground.main(["demo", "--messy"])

    shown = capsys.readouterr().out
    assert shown.count("Nothing was written.") == len(SITES)
    assert "The report and every receipt are in" in shown
