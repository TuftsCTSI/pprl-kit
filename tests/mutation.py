"""Run mutmut on pprl, and report each change that no test noticed.

    uv run --group mutation python tests/mutation.py --module MODULE COMMAND
    uv run --group mutation python tests/mutation.py --module MODULE \
        --tests "PATH ..." COMMAND
    uv run --group mutation python tests/mutation.py --module MODULE,... \
        --sample COUNT [--seed SEED] COMMAND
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

With --sample, run checks only COUNT changes to one or more modules, drawn at
random from those that type checking keeps, and report shows only those. The
same seed draws the same changes from the same code and settings. Without
--seed, run draws from a new seed and shows it. A sampled run's results go in
build/mutants/sample.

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
import random
import shutil
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "pprl_kit"
# Where each module's results go, in a folder of their own.
RESULTS = Path("build") / "mutants"
# In each of those folders, the summary to read and the same facts as data.
# The table of every module's summary has the first name too, in RESULTS.
SUMMARY = "summary.md"
SUMMARY_DATA = "summary.json"
# Where a sampled run's results go, in RESULTS, and the file there that names
# the changes in its sample
SAMPLED = "sample"
SAMPLE = "sample.json"
# The test files left out by default. test_maintainability.py starts pprl,
# or Python, in a subprocess for many of its tests, and checks the source
# rather than what pprl does. mutmut runs the tests more than once in one
# process, which Hypothesis, in test_fuzz.py, refuses.
LEFT_OUT = {
    "test_fuzz.py",
    "test_maintainability.py",
}
DEFAULT_TESTS = sorted(
    f"tests/{path.name}"
    for path in (ROOT / "tests").glob("test_*.py")
    if path.name not in LEFT_OUT
)
# The tests left out of every run, from files that are otherwise worth
# running. Each runs the unchanged pprl in a subprocess, so it could never
# notice a change. test_killed also prepares a workspace with mutmut's copy
# of pprl first. pprl refuses a workspace that other code made, so that test
# fails before mutmut has changed anything, and mutmut stops.
DESELECTED = [
    "tests/test_locking.py::TestNeverReadable::test_killed",
    "tests/test_log.py::TestInterruptions::test_ctrl_c_while_starting",
    "tests/test_log.py::TestInterruptions::test_ctrl_c_after_starting_line",
]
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

    ``module`` names one module, or several separated by commas. ``date`` and
    ``commit`` are those of the run's start, and ``seed`` is the seed of its
    sample, if it checked only a sample. ``statuses`` counts the changes by
    what mutmut said of them, and is empty until the run is reported.
    """

    module: str
    date: str = "unknown"
    commit: str = "unknown"
    statuses: dict[str, int] = dataclasses.field(default_factory=dict)
    seed: int | None = None

    def title(self) -> str:
        """Name the modules that the run changed, and the seed of its sample.

        >>> Summary("_link,_locking", seed=7).title()
        '`_link`, `_locking` (a sample from seed 7)'
        """
        modules = ", ".join(f"`{module}`" for module in self.module.split(","))
        return (
            modules
            if self.seed is None
            else f"{modules} (a sample from seed {self.seed})"
        )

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


def start_summary(module: str, folder: Path, seed: int | None = None) -> None:
    """Record that a run of ``module`` starts now, with results in ``folder``.

    ``seed`` is the seed of the run's sample, if it checks only a sample.
    Delete the summary of an earlier run, so that a run that fails does not
    leave one that seems to be its own.
    """
    (folder / SUMMARY).unlink(missing_ok=True)
    today = dt.datetime.now().astimezone().date().isoformat()
    Summary(module, today, _commit(), seed=seed).save(folder)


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
        f"# Mutation run of {summary.title()}",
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
            s.title(),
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


def draw_sample(size: int, seed: int) -> list[str]:
    """Make every change to the modules, and draw ``size`` of them from ``seed``.

    Each change that type checking discards is left out, since no test runs
    for it. The same seed draws the same changes from the same code and
    settings.
    """
    mutmut = importlib.import_module("mutmut.__main__")
    Path(mutmut.get_mutants_dir()).mkdir(parents=True, exist_ok=True)
    with mutmut.CatchOutput(spinner_title="Generating mutants"):
        mutmut.copy_src_dir()
        mutmut.copy_also_copy_files()
        mutmut.setup_source_paths()
        mutmut.create_mutants(os.cpu_count() or 1)
    caught = {}
    if mutmut.config().type_check_command:
        with mutmut.CatchOutput(spinner_title="Filtering mutations with type checker"):
            caught = mutmut.filter_mutants_with_type_checker()
    names = sorted(
        name
        for path in mutmut.walk_mutatable_files()
        for name in _results(mutmut, path)
        if name not in caught
    )
    return sorted(random.Random(seed).sample(names, min(size, len(names))))


def report(folder: Path, module: str) -> int:
    """Show each change that no test noticed, and return 1 if there is any.

    Also write the summary of the run of ``module`` in ``folder``, its results.
    A change that mutmut has not checked yet counts as a problem too, since a
    test may not notice it. If the run checked a sample, report only on the
    changes in it.
    """
    mutmut = importlib.import_module("mutmut.__main__")
    sample = None
    if (folder / SAMPLE).is_file():
        sample = set(json.loads((folder / SAMPLE).read_bytes())["names"])
    problems = 0
    every_status: dict[str, str] = {}
    every_diff: dict[str, str] = {}
    for path in mutmut.walk_mutatable_files():
        changed = Path(path).relative_to("src/pprl_kit").with_suffix("").as_posix()
        statuses = _results(mutmut, path)
        if sample is not None:
            statuses = {key: s for key, s in statuses.items() if key in sample}
            if not statuses:
                continue
        if not statuses:
            _say(f"There are no results for {changed} yet. Run mutmut first.")
            problems += 1
            continue
        unchecked = [name for name, status in statuses.items() if status in UNCHECKED]
        unnoticed = [name for name, status in statuses.items() if status in UNNOTICED]
        if unchecked:
            _say(f"{len(unchecked)} changes to {changed} are not checked yet.\n")
        diffs = {
            name: _shown(mutmut.get_diff_for_mutant(name, path=path))
            for name in unnoticed
        }
        for name, diff in diffs.items():
            _say(UNNOTICED[statuses[name]].format(function=_function(name), name=name))
            _say(f"{textwrap.indent(diff, '    ')}\n")
        _say(
            f"The tests noticed {len(statuses) - len(unnoticed) - len(unchecked)} "
            f"of the {len(statuses)} changes to {changed}."
        )
        every_status |= statuses
        every_diff |= diffs
        problems += len(unchecked) + len(unnoticed)
    if every_status:
        finish_summary(module, folder, every_status, every_diff)
    return 1 if problems else 0


def _sources(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[Path]:
    """Return the files of the modules that ``args`` names, or stop if any is wrong."""
    if not args.module:
        parser.error("give the module to change, such as --module _locking")
    names = args.module.split(",")
    if len(names) > 1 and args.sample is None:
        parser.error("give --sample to change more than one module")
    if args.seed is not None and args.sample is None:
        parser.error("give --sample to draw a sample from --seed")
    if args.sample is not None and args.sample < 1:
        parser.error("give a --sample of at least 1")
    sources = [PACKAGE / f"{name}.py" for name in names]
    for name, source in zip(names, sources, strict=True):
        if not source.is_file():
            parser.error(f"pprl has no module {name} ({source} is not a file)")
    return sources


def _changed(results: Path, module: str) -> bool:
    """Say if ``results`` hold mutmut's changes to ``module``, and to no other."""
    recorded = (results / SUMMARY_DATA).is_file()
    if not recorded or Summary.load(results).module != module:
        return False
    copy = results / PACKAGE.relative_to(ROOT)
    return all((copy / f"{name}.py.meta").is_file() for name in module.split(","))


def start_run(args: argparse.Namespace, results: Path) -> list[str]:
    """Start the summary of a run, and return the changes for mutmut to check.

    Draw the sample, if ``args`` asks for one, and save it in ``results``, so
    that report can find it. Otherwise return no names, so that mutmut checks
    every change. Before a sample of other modules than the last, delete the
    results: mutmut changes a file only if it is newer than the copy in them,
    so the copy of a module that the last run did not change would stay as it
    is.
    """
    (results / SAMPLE).unlink(missing_ok=True)
    if args.sample is None:
        start_summary(args.module, results)
        return []
    if not _changed(results, args.module):
        shutil.rmtree(results, ignore_errors=True)
    seed = args.seed
    if seed is None:
        seed = random.SystemRandom().randrange(10**6)
    sample = draw_sample(args.sample, seed)
    if not sample:
        sys.exit(
            f"Type checking discards every change to {args.module}, so there is "
            "no change to check."
        )
    data = json.dumps({"seed": seed, "names": sample}, indent=2)
    (results / SAMPLE).write_bytes(f"{data}\n".encode())
    start_summary(args.module, results, seed)
    _say(
        f"Checking {len(sample)} changes, drawn from seed {seed}. mutmut counts "
        "every change to the modules, but checks only these."
    )
    return sample


def main(argv: list[str] | None = None) -> int:
    """Run the command in ``argv``, on the module that it names."""
    parser = argparse.ArgumentParser(prog="python tests/mutation.py")
    parser.add_argument(
        "--module",
        help="the module to change, such as _locking, or with --sample several, "
        "separated by commas",
    )
    parser.add_argument(
        "--tests",
        metavar="PATHS",
        help="the test files or folders that may notice a change, separated by "
        "spaces (default: DEFAULT_TESTS)",
    )
    parser.add_argument(
        "--sample",
        metavar="COUNT",
        type=int,
        help="check only COUNT changes, drawn at random from those that type "
        "checking keeps",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="the seed to draw the sample from (default: a new one, which is shown)",
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="report, summary, or a mutmut command"
    )
    args = parser.parse_args(argv)
    if not args.command:
        parser.error("give a command, such as run or report")
    if args.command == ["summary"]:
        return join_summaries(ROOT / RESULTS)
    sources = _sources(parser, args)
    if args.sample is not None:
        # The same modules, in any order, share their results.
        args.module = ",".join(sorted(set(args.module.split(","))))
        sources = [PACKAGE / f"{name}.py" for name in args.module.split(",")]
    os.chdir(ROOT)
    # Python put this file's folder on the path, where tests' own modules
    # would shadow any of the same name.
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != here]
    # Imported by name, since only the mutation dependency group installs it,
    # so the type checker cannot know what it holds.
    configuration: Any = importlib.import_module("mutmut.configuration")
    modules = [source.relative_to(ROOT).as_posix() for source in sources]
    tests = args.tests.split() if args.tests else DEFAULT_TESTS
    results = RESULTS / (args.module if args.sample is None else SAMPLED)
    # mutmut takes no settings but its own file's, so they are replaced here.
    settings = configuration.config()
    configuration._config = dataclasses.replace(
        settings,
        only_mutate=modules,
        pytest_add_cli_args=[
            *settings.pytest_add_cli_args,
            *(f"--deselect={test}" for test in DESELECTED),
        ],
        pytest_add_cli_args_test_selection=[*modules, *tests],
        mutants_dir=results,
        log_file_path=str(results / "mutmut-debug.log"),
        process_isolation=configuration.ProcessIsolation.FORKSERVER,
    )
    if args.command == ["report"]:
        return report(results, args.module)
    command = args.command
    if command[0] == "run":
        command = [*command, *start_run(args, results)]
    importlib.import_module("mutmut.__main__").cli.main(
        args=command, prog_name="mutmut"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
