"""Test that the playground shows the usability cases as a user would see them."""

from typing import TYPE_CHECKING

import pytest

from tests import playground
from tests.helpers import shows
from tests.usability_cases import CASES

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usability


@pytest.fixture(autouse=True)
def _own_playground(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests out of the developer's own playground."""
    folder = tmp_path / "playground"
    monkeypatch.setattr(playground, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(playground, "PLAYGROUND", folder)
    monkeypatch.setattr(playground, "OURS", folder / ".playground")
    monkeypatch.setattr(playground, "INPUTS", tmp_path / "inputs")


@pytest.mark.parametrize("command", ["pprl", "bundles", "unpack"])
def test_errors_shows_every_rejection(
    command: str, capfd: pytest.CaptureFixture[str]
) -> None:
    """Each of a command's rejected cases is run, and shows its own message."""
    rejected = [
        case for case in CASES if case.command == command and case.outcome == "rejected"
    ]

    playground.main(["errors", command])

    captured = capfd.readouterr()
    for case in rejected:
        assert f"the user {case.did}." in captured.out, "Each case should be named"
        for says in case.says_all:
            assert shows(says, captured.out + captured.err), (
                f"{case.did}: expected {says!r}"
            )


def test_try_before_workspace(capfd: pytest.CaptureFixture[str]) -> None:
    """A command that makes the workspace runs in a folder that is not yet one."""
    case = next(c for c in CASES if c.command == "invite" and c.outcome == "rejected")
    case_id = next(i for i, c in playground._case_ids().items() if c is case)

    playground.main(["try", case_id])

    captured = capfd.readouterr()
    for says in case.says_all:
        assert shows(says, captured.out + captured.err), f"Expected {says!r}"
