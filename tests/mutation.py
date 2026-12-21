"""Run mutmut on pprl, and report each change that no test noticed.

    uv run --group mutation python tests/mutation.py --module MODULE COMMAND
    uv run --group mutation python tests/mutation.py --module MODULE \
        --tests "PATH ..." COMMAND
    uv run python tests/mutation.py summary

COMMAND is report (see ``report``) or any of mutmut's own commands, such as
run, results, show NAME or browse, with its arguments. ``make mutate
MODULE=...`` runs ``run`` and then ``report``, which also saves a summary in
the module's results. ``summary`` joins the modules' summaries into one table.

MODULE is a module's path in the package, without .py, such as _locking.
mutmut reads its settings only from [tool.mutmut] in pyproject.toml, so this
tool replaces some of them for MODULE: which file changes, which tests may
notice, and where the results go (build/mutants/MODULE), so that each module
keeps its own. It also has mutmut fork its workers from a server process: a
worker forked from mutmut's own process hangs when a test starts processes, as
pprl link does, and so counts as timed out. The server is forked from this
process, so the workers see the same settings; this does not work where mutmut
must spawn them instead, as on Windows.

This file runs as a script, not as tests.mutation, and imports neither pprl
nor the tests: mutmut runs the tests on its own copy of the project, and a
package already imported from the project would take that copy's place.

The tests for MODULE are its own examples and, unless --tests names others,
the test files in DEFAULT_TESTS, without the tests in DESELECTED. A test that
runs pprl in a subprocess runs it unchanged, so it could never notice a change.
"""

import argparse
import dataclasses
import datetime as dt
import importlib
import json
import os
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

pytestmark = pytest.mark.maintainability

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "pprl_kit"
# Where each module's results go, in a folder of their own.
RESULTS = Path("build") / "mutants"
# In each of those folders, the summary to read and the same facts as data.
# The table of every module's summary has the first name too, in RESULTS.
SUMMARY = "summary.md"
SUMMARY_DATA = "summary.json"
# The test files left out by default. Each starts pprl, or Python, in a
# subprocess for at least one test, except test_fuzz.py: mutmut runs the
# tests more than once in one process, which Hypothesis refuses.
LEFT_OUT = {
    "test_fuzz.py",
    "test_log.py",
    "test_maintainability.py",
}
DEFAULT_TESTS = sorted(
    f"tests/{path.name}"
    for path in (ROOT / "tests").glob("test_*.py")
    if path.name not in LEFT_OUT
)
# The tests left out of every run, from files that are otherwise worth
# running. Each prepares a workspace with mutmut's copy of pprl, then runs the
# unchanged pprl on it in a subprocess. pprl refuses a workspace that other
# code made, so the test fails before mutmut has changed anything, and mutmut
# stops.
DESELECTED = ["tests/test_locking.py::TestNeverReadable::test_killed"]
# What mutmut says of a change that no test noticed: a test ran and passed,
# or mutmut found no test that runs the function. mutmut sees only what runs
# in the tests' own process, so a function that only a worker process runs
# has no tests, even when a test starts workers that run it.
UNNOTICED = {
    "survived": "No test noticed this change to {function} ({name}):",
    "no tests": "No test runs {function} in its own process, so this change to "
    "it was not tried ({name}):",
}
# What it says of a change it has not finished checking.
UNCHECKED = {"not checked", "check was interrupted by user"}


@dataclasses.dataclass
class Summary:
    """What a mutation run of ``module`` found.

    ``date`` and ``commit`` are those of the run's start. ``statuses`` counts
    the changes by what mutmut said of them, and is empty until the run is
    reported.
    """

    module: str
    date: str = "unknown"
    commit: str = "unknown"
    statuses: dict[str, int] = dataclasses.field(default_factory=dict)

    def save(self, folder: Path) -> None:
        """Save the facts in ``folder``, the module's results."""
        folder.mkdir(parents=True, exist_ok=True)
        data = json.dumps(dataclasses.asdict(self), indent=2)
        (folder / SUMMARY_DATA).write_bytes(f"{data}\n".encode())

    @classmethod
    def load(cls, folder: Path) -> Summary:
        """Read the facts saved in ``folder``."""
        return cls(**json.loads((folder / SUMMARY_DATA).read_bytes()))


def _commit() -> str:
    """Name the current commit, and say if a tracked file differs from it."""
    command = ["git", "describe", "--always", "--exclude=*", "--dirty"]
    result = subprocess.run(  # noqa: S603 (a fixed command)
        command, cwd=ROOT, check=True, capture_output=True
    )
    commit, _, dirty = result.stdout.decode().strip().partition("-")
    return f"{commit} with uncommitted changes" if dirty else commit


def start_summary(module: str, folder: Path) -> None:
    """Record that a run of ``module`` starts now, with results in ``folder``.

    Delete the summary of an earlier run, so that a run that fails does not
    leave one that seems to be its own.
    """
    (folder / SUMMARY).unlink(missing_ok=True)
    today = dt.datetime.now().astimezone().date().isoformat()
    Summary(module, today, _commit()).save(folder)


def finish_summary(
    module: str, folder: Path, statuses: dict[str, str], diffs: dict[str, str]
) -> None:
    """Write the summary of a run of ``module`` in ``folder``.

    ``statuses`` gives what mutmut said of each change, by its name, and
    ``diffs`` the lines of each change that no test noticed.
    """
    recorded = (folder / SUMMARY_DATA).is_file()
    summary = Summary.load(folder) if recorded else Summary(module)
    summary.statuses = dict(Counter(statuses.values()).most_common())
    summary.save(folder)
    lines = [
        f"# Mutation run of `{module}`",
        "",
        f"- Date: {summary.date}",
        f"- Commit: {summary.commit}",
        "",
        *_table(["Status", "Changes"], [*summary.statuses.items()]),
        "",
        "## Changes that no test noticed",
        "",
    ]
    for name, diff in diffs.items():
        said = UNNOTICED[statuses[name]]
        lines += [
            said.format(function=f"`{_function(name)}`", name=f"`{name}`"),
            "",
            "```diff",
            diff,
            "```",
            "",
        ]
    if not diffs:
        lines += ["None.", ""]
    (folder / SUMMARY).write_bytes("\n".join(lines).encode())


def _table(header: list[str], rows: Sequence[Sequence[object]]) -> list[str]:
    """Lay out a Markdown table, a line at a time.

    >>> _table(["Status", "Changes"], [["killed", 18]])
    ['| Status | Changes |', '| --- | --- |', '| killed | 18 |']
    """
    cells = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(map(str, row))} |" for row in cells]


def join_summaries(results: Path) -> int:
    """Show one table of the summaries in ``results``, and save it there.

    A run that was not reported, such as one that failed, has a row that says
    so. Return 1 if there are no summaries.
    """
    summaries = [Summary.load(p.parent) for p in sorted(results.rglob(SUMMARY_DATA))]
    if not summaries:
        _say("There are no summaries yet. Run make mutate MODULE=... first.")
        return 1
    found = list(dict.fromkeys(status for s in summaries for status in s.statuses))
    rows = [
        [
            f"`{s.module}`",
            s.date,
            s.commit,
            sum(s.statuses.values()) if s.statuses else "not finished",
            *(s.statuses.get(status, 0) if s.statuses else "" for status in found),
        ]
        for s in summaries
    ]
    table = "\n".join(_table(["Module", "Date", "Commit", "Changes", *found], rows))
    (results / SUMMARY).write_bytes(f"# Mutation runs\n\n{table}\n".encode())
    _say(table)
    return 0


def _function(name: str) -> str:
    """Name the function that mutant ``name`` changes, as the source does.

    >>> _function("pprl_kit._locking.x_unlock__mutmut_37")
    'unlock'
    >>> _function("pprl_kit._link.xǁLinkerǁ_pairs__mutmut_2")
    'Linker._pairs'
    """
    mangled = name.rpartition("__mutmut_")[0].rpartition(".")[2]
    if mangled.startswith("x_"):
        return mangled[2:]
    return mangled[1:].replace("ǁ", ".").strip(".")


def _shown(diff: str) -> str:
    r"""Show the lines that a mutant's ``diff`` removes and adds.

    >>> print(_shown("--- a\n+++ b\n@@ -1 +1 @@\n-    a(4, 'big')\n+    a(4, )"))
    - a(4, 'big')
    + a(4, )
    """
    lines = [line for line in diff.splitlines() if line[:3] not in ("---", "+++")]
    return "\n".join(
        f"{line[0]} {line[1:].strip()}" for line in lines if line[:1] in "-+"
    )


def _say(text: str = "") -> None:
    """Write ``text`` and a new line to the terminal."""
    sys.stdout.write(f"{text}\n")


def _results(mutmut: ModuleType, path: Path) -> dict[str, str]:
    """Read what mutmut found of each change to the file at ``path``."""
    data = mutmut.SourceFileMutationData(path=path)
    data.load()
    return {
        name: mutmut.status_by_exit_code[code]
        for name, code in data.exit_code_by_key.items()
    }


def report(folder: Path) -> int:
    """Show each change that no test noticed, and return 1 if there is any.

    Also write the summary of the run in ``folder``, the module's results. A
    change that mutmut has not checked yet counts as a problem too, since a test
    may not notice it.
    """
    mutmut = importlib.import_module("mutmut.__main__")
    problems = 0
    for path in mutmut.walk_mutatable_files():
        module = Path(path).relative_to("src/pprl_kit").with_suffix("").as_posix()
        statuses = _results(mutmut, path)
        if not statuses:
            _say(f"There are no results for {module} yet. Run mutmut first.")
            problems += 1
            continue
        unchecked = [name for name, status in statuses.items() if status in UNCHECKED]
        unnoticed = [name for name, status in statuses.items() if status in UNNOTICED]
        if unchecked:
            _say(f"{len(unchecked)} changes to {module} are not checked yet.\n")
        diffs = {
            name: _shown(mutmut.get_diff_for_mutant(name, path=path))
            for name in unnoticed
        }
        for name, diff in diffs.items():
            _say(UNNOTICED[statuses[name]].format(function=_function(name), name=name))
            _say(f"{textwrap.indent(diff, '    ')}\n")
        _say(
            f"The tests noticed {len(statuses) - len(unnoticed) - len(unchecked)} "
            f"of the {len(statuses)} changes to {module}."
        )
        finish_summary(module, folder, statuses, diffs)
        problems += len(unchecked) + len(unnoticed)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Run the command in ``argv``, on the module that it names."""
    parser = argparse.ArgumentParser(prog="python tests/mutation.py")
    parser.add_argument("--module", help="the module to change, such as _locking")
    parser.add_argument(
        "--tests",
        metavar="PATHS",
        help="the test files or folders that may notice a change, separated by "
        "spaces (default: DEFAULT_TESTS)",
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="report, summary, or a mutmut command"
    )
    args = parser.parse_args(argv)
    if not args.command:
        parser.error("give a command, such as run or report")
    if args.command == ["summary"]:
        return join_summaries(ROOT / RESULTS)
    if not args.module:
        parser.error("give the module to change, such as --module _locking")
    source = PACKAGE / f"{args.module}.py"
    if not source.is_file():
        parser.error(f"pprl has no module {args.module} ({source} is not a file)")
    os.chdir(ROOT)
    # Python put this file's folder on the path, where tests' own modules
    # would shadow any of the same name.
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != here]
    # Imported by name, since only the mutation dependency group installs it,
    # so the type checker cannot know what it holds.
    configuration: Any = importlib.import_module("mutmut.configuration")
    module = source.relative_to(ROOT).as_posix()
    tests = args.tests.split() if args.tests else DEFAULT_TESTS
    results = RESULTS / args.module
    # mutmut takes no settings but its own file's, so they are replaced here.
    settings = configuration.config()
    configuration._config = dataclasses.replace(
        settings,
        only_mutate=[module],
        pytest_add_cli_args=[
            *settings.pytest_add_cli_args,
            *(f"--deselect={test}" for test in DESELECTED),
        ],
        pytest_add_cli_args_test_selection=[module, *tests],
        mutants_dir=results,
        log_file_path=str(results / "mutmut-debug.log"),
        process_isolation=configuration.ProcessIsolation.FORKSERVER,
    )
    if args.command == ["report"]:
        return report(results)
    if args.command[0] == "run":
        start_summary(args.module, results)
    importlib.import_module("mutmut.__main__").cli.main(
        args=args.command, prog_name="mutmut"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
