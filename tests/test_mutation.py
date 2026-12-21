"""Test the summaries of mutation runs, without running mutmut."""

from typing import TYPE_CHECKING

import pytest

from pprl_kit._io import read_text
from tests import mutation

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.maintainability


def test_summaries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Each run leaves a summary, and one table joins them.

    A run that stops early keeps no summary of an earlier run, and the table
    says that it did not finish.
    """
    assert mutation.join_summaries(tmp_path) == 1, "There are none yet"
    survivor, killed = "pprl_kit._a.x_add__mutmut_1", "pprl_kit._a.x_add__mutmut_2"
    statuses = {survivor: "survived", killed: "killed"}
    for module in ("_a", "_b"):
        folder = tmp_path / module
        mutation.start_summary(module, folder)
        mutation.finish_summary(
            module, folder, statuses, {survivor: "- a + b\n+ a - b"}
        )
    run = mutation.Summary.load(tmp_path / "_a")
    summary = read_text(tmp_path / "_a" / mutation.SUMMARY)
    for fact in ("`_a`", run.date, run.commit, "| survived | 1 |", "| killed | 1 |"):
        assert fact in summary
    assert f"`add` (`{survivor}`)" in summary
    assert "- a + b\n+ a - b" in summary
    assert killed not in summary, "Only unnoticed changes are listed"

    mutation.start_summary("_b", tmp_path / "_b")
    assert not (tmp_path / "_b" / mutation.SUMMARY).exists()

    capsys.readouterr()
    assert mutation.join_summaries(tmp_path) == 0
    shown = capsys.readouterr().out
    assert shown in read_text(tmp_path / mutation.SUMMARY)
    [row_a, row_b] = shown.splitlines()[2:]
    assert row_a == f"| `_a` | {run.date} | {run.commit} | 2 | 1 | 1 |"
    assert "not finished" in row_b
