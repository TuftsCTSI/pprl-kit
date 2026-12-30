"""Check what pprl shows, and compare output with stored copies."""

import csv
import io
import os
import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from pprl_kit import _pprl_file, _wording
from pprl_kit._io import read_text, write_text
from pprl_kit._log import ANSI
from tests.helpers.paths import EXPECTED_DIR

if TYPE_CHECKING:
    from pprl_kit._wording import Message

# Set UPDATE_FIXTURES=1 to replace the stored copies, instead of comparing with them.
UPDATE_FIXTURES = os.environ.get("UPDATE_FIXTURES", "").lower() in ("1", "true", "yes")


def strip_ansi(text: str) -> str:
    """Remove color codes from ``text``."""
    return ANSI.sub("", text)


@dataclass(frozen=True)
class Said:
    """A message, and the text that some of its placeholders show."""

    message: Message
    details: dict[str, str]


def said(message: Message, **details: str) -> Said:
    """Return ``message`` as shown with ``details``, the text of its placeholders.

    A placeholder that is not given may show any text. Raise ValueError if the message
    has no placeholder of that name.
    """
    names = {
        name
        for template in (message.text, message.fix)
        for _, name, _, _ in string.Formatter().parse(template)
    }
    if unknown := sorted(set(details) - names):
        problem = f"The message has no placeholder {unknown[0]}: {message.text}"
        raise ValueError(problem)
    return Said(message, details)


def shows(message: Message | Said | str, output: str) -> bool:
    """Tell whether ``output`` shows ``message``, whatever its line breaks.

    A Message must be shown with its fix. The fix may come straight after its text, or
    in a table, after the summary and the labels of its problems.
    """
    output = " ".join(strip_ansi(output).split())
    details = {}
    if isinstance(message, Said):
        message, details = message.message, message.details
    if not isinstance(message, _wording.Message):
        return " ".join(message.split()) in output

    def pattern(template: str) -> str:
        return _wording.template_pattern(
            " ".join(template.split()),
            details={name: " ".join(text.split()) for name, text in details.items()},
        )

    # A problem with the settings has one fix for the coordinator, and one for others.
    for fix in dict.fromkeys((message.user_fix, message.fix)):
        later = re.escape(_wording.FIX_PREFIX) + "(?:.*?: )?" + pattern(fix)
        if re.search(
            pattern(message.text) + (f"(?: .*?)? {later}" if fix else ""), output
        ):
            return True
    return False


def markdown_cell(text: str) -> str:
    """Return ``text`` as it is written in a cell of a Markdown table."""
    return text.replace("|", "\\|").replace("\n", " ")


def markdown_page(title: str, source: str, generator: str, lines: list[str]) -> str:
    """Make a Markdown page that says that ``generator`` made it from ``source``."""
    note = f"<!-- Generated from {source} by {generator}. Do not edit by hand. -->"
    return "\n".join([f"# {title}", "", note, "", *lines]) + "\n"


_TIMER_RE = re.compile(r"\(\d{2}:\d{2}:\d{2}\)")
_RELEASE_DATE_COLUMNS = ("source_release_date", "cdm_release_date")


def _normalize_terminal(text: str) -> str:
    """Remove color codes, and what changes between runs."""
    text = strip_ansi(text)
    text = _TIMER_RE.sub("(ELAPSED)", text)
    lines = text.splitlines()
    lines = [line.rsplit("\r", 1)[-1] for line in lines]
    lines = [line for line in lines if line.strip()]
    return "\n".join(lines) + "\n" if lines else ""


def assert_text_matches(actual: str, expected_path: Path, what: str) -> None:
    """Check that ``actual`` is the text of a stored file."""
    if UPDATE_FIXTURES:
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        write_text(expected_path, actual, replace=True)
        return
    if not expected_path.exists():
        pytest.fail(
            f"Expected {what} file does not exist: {expected_path}\n"
            f"Run with UPDATE_FIXTURES=1 to create it."
        )
    assert actual == read_text(expected_path), (
        f"{what.capitalize()} differs from {expected_path}.\n"
        f"Run with UPDATE_FIXTURES=1 to update."
    )


def assert_terminal_output_matches(captured_output: str, name: str) -> None:
    """Check what was shown against the stored expected/<name>.txt.

    Color codes and the time on a [DONE] line are left out.
    """
    assert_text_matches(
        _normalize_terminal(captured_output),
        EXPECTED_DIR / f"{name}.txt",
        "terminal output",
    )


def assert_output_matches(output_path: Path | str, expected_path: Path) -> None:
    """Check an output file against its stored copy.

    A pprl file's header has a new id and time on each run. So only its one member is
    compared, as CSV.
    """
    path = Path(output_path)
    if path.suffix == ".pprl":
        [member] = _pprl_file.read(path).members.values()
        text = member.to_csv(index=False, lineterminator="\n")
    else:
        text = read_text(path)
    assert_text_matches(text, expected_path, "output")


def _normalized_fixture_text(path: Path) -> str:
    """Return a file's text, without the release dates in cdm_source, always today."""
    text = read_text(Path(path))
    if Path(path).name != "cdm_source.csv":
        return text
    rows = list(csv.reader(io.StringIO(text)))
    positions = [rows[0].index(column) for column in _RELEASE_DATE_COLUMNS]
    for row in rows[1:]:
        for i in positions:
            row[i] = "(release date)"
    normalized = io.StringIO()
    csv.writer(normalized, lineterminator="\n").writerows(rows)
    return normalized.getvalue()


def assert_folder_matches(actual_dir: Path | str, expected_dir: Path | str) -> None:
    """Check every file in a dataset's folder against its stored copy."""
    actual_dir, expected_dir = Path(actual_dir), Path(expected_dir)
    actual = {p.relative_to(actual_dir) for p in actual_dir.rglob("*") if p.is_file()}

    if UPDATE_FIXTURES:
        if expected_dir.exists():
            for old in sorted(expected_dir.rglob("*"), reverse=True):
                old.unlink() if old.is_file() else old.rmdir()
        for relative in sorted(actual):
            target = expected_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            write_text(
                target, _normalized_fixture_text(actual_dir / relative), replace=True
            )
        return

    if not expected_dir.exists():
        pytest.fail(
            f"Expected folder does not exist: {expected_dir}\n"
            f"Run with UPDATE_FIXTURES=1 to create it."
        )
    expected = {
        p.relative_to(expected_dir) for p in expected_dir.rglob("*") if p.is_file()
    }
    assert actual == expected, (
        f"Files differ from {expected_dir}: "
        f"missing {sorted(map(str, expected - actual))}, "
        f"unexpected {sorted(map(str, actual - expected))}"
    )
    for relative in sorted(actual):
        assert _normalized_fixture_text(actual_dir / relative) == read_text(
            expected_dir / relative
        ), (
            f"{relative} differs from {expected_dir / relative}. "
            f"Run with UPDATE_FIXTURES=1 to update."
        )
