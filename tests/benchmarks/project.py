"""Set up a project at a given size, for the benchmarks.

The project has every role's workspace, filled with made-up records. Each
command runs as a user runs it: the pprl command, in a process of its own.

A separate process gives each command its own peak memory, which pprl logs in
the run's data line, with the seconds that each step of the progress bar took.
It also measures the time a user would wait, including pprl's startup.
"""

import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pprl_kit._io import for_appending, write_csv_frame
from pprl_kit._pprl_file import file_name
from tests.benchmarks import records
from tests.commands import run_text
from tests.helpers.logs import log_facts
from tests.helpers.project import SITES
from tests.helpers.workspaces import make_workspace

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd

# Each command, in the order they run, and the workspace it runs in.
WORKSPACES = {"hash": "site", "link": "link", "pack": "site", "merge": "merge"}


def _append(
    df: pd.DataFrame,
    path: Path,
    header: bool,  # noqa: FBT001 (write_tables calls it this way)
) -> None:
    """Append ``df``'s rows to the CSV file at ``path``.

    Write the header first if ``header`` is true (for the file's first rows).
    """
    with for_appending(path, newline="\n") as handle:
        df.to_csv(handle, header=header, index=False, lineterminator="\n")


def pprl_command() -> list:
    """Find the pprl command installed next to this Python."""
    found = shutil.which("pprl", path=str(Path(sys.executable).parent))
    return [found] if found else [sys.executable, "-m", "pprl_kit.cli"]


@dataclass
class Measure:
    """How long a command took from start to finish, and what pprl logged of it.

    ``memory`` is its peak memory in bytes, or None if unknown. ``steps``
    gives the seconds of each step of its progress bar, by the step's words.
    """

    seconds: float
    memory: int | None
    steps: dict[str, float]


@dataclass
class Project:
    """Every role's workspace, for ``size`` records per site, in ``folder``.

    Each command runs once, the first time it is needed (see ``run``).
    """

    folder: Path
    size: int
    done: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Record that no command has run yet."""
        files = records.sites(self.size)
        for i, site in enumerate(SITES):
            workspace = self.folder / site
            make_workspace(workspace, site=site, tables=records.SITE_TABLES)
            write_csv_frame(files[site], workspace / "patients.csv")
            (workspace / "tables").mkdir()
            records.write_tables(files[site], workspace / "tables", _append, seed=i)
        make_workspace(self.folder / "link", role="link")
        make_workspace(self.folder / "merge", role="merge", tables=records.MERGE_TABLES)

    def prepare(self, command: str) -> None:
        """Run every command before ``command`` that has not run yet."""
        for earlier in list(WORKSPACES)[: list(WORKSPACES).index(command)]:
            self.run(earlier)

    def run(self, command: str) -> Measure:
        """Run ``command``, after any earlier commands that haven't run yet.

        Return its measurements. For a command run at each site, return the
        slower site's.
        """
        if command in self.done:
            return self.done[command]
        self.prepare(command)
        where = WORKSPACES[command]
        folders = (
            [self.folder / s for s in SITES]
            if where == "site"
            else [self.folder / where]
        )
        if command == "link":
            self._receive("link", [file_name("hashes", s) for s in SITES])
        if command == "pack":
            for site in SITES:
                name = file_name("linkage", site)
                shutil.copy(
                    self.folder / "link" / "outbox" / site / name,
                    self.folder / site / name,
                )
        if command == "merge":
            self._receive("merge", [file_name("tables", s) for s in SITES])
        self.done[command] = max(
            (self._timed(folder, command) for folder in folders),
            key=lambda m: m.seconds,
        )
        return self.done[command]

    def _receive(self, role: str, names: Iterable[str]) -> None:
        """Copy each site's ``names`` from its outbox into ``role``'s workspace.

        This stands in for a transfer between roles.
        """
        for site, name in zip(SITES, names, strict=True):
            shutil.copy(
                self.folder / site / "outbox" / role / name, self.folder / role / name
            )

    def _timed(self, folder: Path, command: str) -> Measure:
        started = time.perf_counter()
        result = run_text([*pprl_command(), command], cwd=folder, capture_output=True)
        seconds = time.perf_counter() - started
        assert result.returncode == 0, f"{command} in {folder.name}:\n{result.stdout}"
        facts = log_facts(folder)[-1]
        assert facts is not None, f"{command} in {folder.name} logged no data line"
        return Measure(seconds, facts["peak_memory"], facts["steps"])
