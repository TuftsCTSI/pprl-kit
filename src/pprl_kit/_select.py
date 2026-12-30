"""Keep the rows of a site's tables that are in the study, for ``pprl hash``.

pprl hash first keeps only the rows that the project's rules keep. The patients of those
rows are the study's, and only they are hashed.

- Ids are compared exactly as they are written, here and in the patient file.
- Each kept row must have what merge needs. If not, merge would find the problem only
  after the sites have hashed, linked and sent their tables.
- Any other column is ignored, so that a site's export can gain one.
- One problem hides no other. Every row that can be read is checked, even if its table
  has another problem. The rows that cannot be read can only make found_in keep fewer
  rows, so each problem reported is real.
- The rows that are left out are not written anywhere that can be read.

A table can be far larger than memory, so it is read in chunks, and written into
encrypted buckets on disk. Each bucket holds the same patients in every table. The rules
are then applied one bucket at a time, and the kept rows go into buckets of their own.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from . import _messages as msg
from . import _pprl_file, _wording
from ._inputs import (
    badly_written,
    check_columns,
    ignored_columns,
    log_csv,
    note_ignored_columns,
)
from ._io import (
    FIRST_DATA_ROW,
    csv_chunks,
    display_name,
    spreadsheet_rows,
)
from ._log import fact
from ._messages import Label
from ._progress import add_work, advance, step
from ._rules import (
    bucket_keys,
    check_site_tables,
    described,
    in_order,
    kept,
    looked_in,
    repeats_key,
    requirements,
)
from ._shared import ROW_COLUMN, paired, present
from ._ui import note_user, show
from ._working import Buckets

if TYPE_CHECKING:
    import numpy as np

    from ._checks import ValidationContext
    from ._pprl_file import Spooled
    from ._rules import Requirement
    from ._working import WorkingFile, WorkingFiles

# How much of the largest table's export goes in a bucket. This is about a million rows,
# or a few hundred MB once read.
BUCKET_BYTES = 64 * 1024**2
# Matches a byte that could not be read as UTF-8, as csv_chunks writes it.
_ESCAPE = r"\\x[0-9a-f]{2}"


@dataclass
class Selection:
    """The rows kept from each of a site's tables, and the study's patients.

    ``tables`` holds every table that could be read. ``cohort`` holds the site ids of
    the patients of the kept rows. ``complete`` says whether every table was read and
    its rules applied.
    """

    tables: dict[str, _Table]
    cohort: set[str]
    complete: bool


def select(
    ctx: ValidationContext,
    tables: dict | None,
    id_column: str | None,
    exports: str,
    folder: Path | str,
    *,
    working: WorkingFiles,
) -> Selection | None:
    """Check a site's tables, and keep the rows that the project's rules keep.

    ``tables`` gives each table's settings, from the bundle. ``exports`` is the folder
    of the tables in ``folder``. Return None if the settings cannot be used, and so
    nothing could be read.
    """
    if not check_site_tables(ctx, tables, id_column) or id_column is None:
        return None
    tables = present(tables)
    sizes = _export_sizes(tables, exports, folder)
    add_work(sum(sizes))
    count = _bucket_count(sizes)
    exported = {}
    for name, settings in tables.items():
        table = _read_table(
            ctx,
            name,
            settings,
            exports,
            folder,
            id_column=id_column,
            count=count,
            working=working,
        )
        if table is not None:
            exported[name] = table
    cohort, selected = _selected(
        ctx, tables, exported, id_column=id_column, count=count
    )
    if not cohort and not ctx.has_failures:
        ctx.fail(Label.TABLES, msg.SELECT_NOTHING_KEPT())
    return Selection(exported, cohort, complete=selected == set(tables))


def export_size(tables: dict | None, exports: str, folder: Path | str) -> int:
    """Return the size in bytes of the site's table exports that exist."""
    if not isinstance(tables, dict):
        return 0
    return sum(_export_sizes(tables, exports, folder))


def _selected(
    ctx: ValidationContext,
    tables: dict,
    exported: dict[str, _Table],
    *,
    id_column: str,
    count: int,
) -> tuple[set[str], set[str]]:
    """Apply every table's rules in order, and check its kept rows.

    Skip a table that is not in ``exported``, and any whose rules look in a skipped
    table. Return the cohort, and the names of the tables that were not skipped.
    """
    cohort: set[str] = set()
    selected = []
    for name in in_order(tables):
        if name in exported and looked_in({name: tables[name]}) <= set(selected):
            selected.append(name)
    step(msg.STEP_SELECTING, count * len(selected))
    for name in selected:
        _select(exported, name, id_column, cohort)
    for name, table in exported.items():
        if name in selected:
            _check_kept(ctx, name, table)
    return cohort, set(selected)


def report(selection: Selection) -> None:
    """Show, for each table, the columns ignored, and the rows kept and left out."""
    for name, table in selection.tables.items():
        note_ignored_columns(table.path, table.ignored)
        note_user(
            msg.SELECT_TABLE_REPORT(
                table=name, kept=table.kept_buckets.rows, rows=table.rows
            )
        )
        for rule, left_out in paired(table.settings["keep"], table.left_out):
            show(msg.SELECT_RULE_REPORT(count=left_out, rule=described(rule)))


def record(selection: Selection) -> None:
    """Record in the run's data line what selecting counted."""
    fact(
        "select",
        {
            name: {
                "rows": table.rows,
                "kept": table.kept_buckets.rows,
                "left_out": list(table.left_out),
            }
            for name, table in selection.tables.items()
        },
    )
    fact("cohort", len(selection.cohort))


def kept_rows(selection: Selection, working: WorkingFiles) -> dict[str, Spooled]:
    """Return each table's kept rows, ready to write as members of a file."""
    return {
        name: _spooled(table, working.new()) for name, table in selection.tables.items()
    }


def kept_count(selection: Selection) -> int:
    """Count the rows kept from every table."""
    return sum(t.kept_buckets.rows for t in selection.tables.values())


@dataclass
class _Table:
    """A table that has been read and checked, and then selected.

    - ``buckets`` holds its rows, each with its row number in the export.
    - ``left_out`` counts the rows that each rule left out.
    - ``repeated`` gives the kept rows that share a primary key.
    - ``unmet`` gives each thing that merge needs, with the kept rows that lack it.
    - ``all_read`` says whether every row of the export could be read.
    """

    path: Path
    settings: dict
    buckets: Buckets
    kept_buckets: Buckets
    ignored: list[str] = field(default_factory=list)
    rows: int = 0
    left_out: list = field(default_factory=list)
    repeated: _wording.Some = field(default_factory=_wording.Some)
    unmet: list[tuple[Requirement, _wording.Some]] = field(default_factory=list)
    all_read: bool = True


def _export_sizes(tables: dict, exports: str, folder: Path | str) -> list[int]:
    """Return the size in bytes of each table export that exists."""
    return [
        path.stat().st_size
        for name in tables
        if (path := Path(folder) / exports / f"{name}.csv").is_file()
    ]


def _bucket_count(sizes: list[int]) -> int:
    """Return how many buckets each table needs, from the sizes of the exports."""
    return max(1, math.ceil(max(sizes, default=0) / BUCKET_BYTES))


def bucket_of(ids: pd.Series, count: int) -> np.ndarray:
    """Find the bucket for each of ``ids``, which are text.

    Every row of a patient goes into the same bucket, in every table.
    """
    # pandas' type stubs leave pd.util untyped.
    hashes = pd.util.hash_array(ids.to_numpy(dtype=object))  # ty: ignore[call-non-callable]
    return hashes % count


def _read_table(
    ctx: ValidationContext,
    name: str,
    settings: dict,
    exports: str,
    folder: Path | str,
    *,
    id_column: str,
    count: int,
    working: WorkingFiles,
) -> _Table | None:
    """Read a site's table ``name`` into buckets, one chunk at a time.

    Return None only if the rows cannot be checked further, because the table cannot be
    read or lacks a column.
    """
    label = Label.TABLE(table=name)
    path = Path(folder) / exports / f"{name}.csv"
    if not path.is_file():
        ctx.fail(
            label,
            msg.SELECT_TABLE_MISSING(name=f"{exports}/{name}.csv", folder=exports),
        )
        return None
    columns = settings["columns"]
    table = _Table(
        path,
        settings,
        Buckets(working, count, [ROW_COLUMN, *columns]),
        Buckets(working, count, columns),
    )
    header, has_columns = None, False
    bad_ids = _wording.Some()
    with ctx.attempt(label, ValueError) as attempt:
        for chunk in csv_chunks(path, needed=columns, on_read=advance):
            if header is None:
                header = chunk.columns
                table.ignored = ignored_columns(header, columns)
                has_columns = check_columns(
                    ctx,
                    Label.TABLE_COLUMNS(table=name),
                    chunk,
                    columns,
                    path,
                )
            table.rows += len(chunk)
            if id_column in chunk.columns:
                bad = badly_written(chunk[id_column])
                bad_ids.extend(spreadsheet_rows(chunk.index[bad]))
            if has_columns:
                rows = (
                    chunk[columns]
                    .set_axis(chunk.index + FIRST_DATA_ROW)
                    .reset_index(names=ROW_COLUMN)
                )
                table.buckets.append(rows, bucket_of(rows[id_column], count))
        if header is None:  # Never: csv_chunks yields at least one chunk.
            raise AssertionError
        log_csv(path, table.rows, len(header), supplied=False)
    if len(bad_ids):
        ctx.fail(
            label,
            msg.EXPORT_IDS_INVALID(
                name=display_name(path),
                column=id_column,
                count=len(bad_ids),
                rows=bad_ids,
            ),
        )
    table.all_read = not attempt.failed
    return table if has_columns else None


def _select(
    exported: dict[str, _Table], name: str, id_column: str, cohort: set[str]
) -> None:
    """Apply the rules of the table ``name`` to its rows, one bucket at a time.

    Every table that these rules look in must already be selected. Add the patients of
    the kept rows to ``cohort``.
    """
    table = exported[name]
    settings = table.settings
    table.left_out = [0] * len(settings["keep"])
    table.unmet = [
        (requirement, _wording.Some())
        for requirement in requirements(settings)
        if requirement.column != id_column  # Already checked in every row
    ]
    kept_buckets = {other: t.kept_buckets for other, t in exported.items()}
    for b, bucket in enumerate(table.buckets):
        rows = bucket
        keys = bucket_keys(kept_buckets, b)
        for n, rule in enumerate(settings["keep"]):
            meets = kept(rule, rows, keys)
            table.left_out[n] += int((~meets).sum())
            rows = rows[meets]
        _note_rows(table.repeated, rows, repeats_key(settings, rows))
        for requirement, found in table.unmet:
            bad = requirement.bad(rows)
            if requirement.listed and not table.all_read:
                # A value that could not be read cannot be compared with a list.
                bad &= ~rows[requirement.column].str.contains(_ESCAPE)
            _note_rows(found, rows, bad)
        cohort.update(rows[id_column])
        table.kept_buckets.append(rows, b)
        advance()


def _note_rows(found: _wording.Some, rows: pd.DataFrame, bad: pd.Series) -> None:
    """Add to ``found`` the numbers, in the export, of the ``rows`` that are ``bad``."""
    found.extend(sorted(rows.loc[bad, ROW_COLUMN].astype(int)))


def _check_kept(ctx: ValidationContext, name: str, table: _Table) -> None:
    """Report the kept rows that share a primary key, or lack what merge needs."""
    label = Label.TABLE_KEY(table=name)
    columns = _wording.listed(table.settings["primary_key"])
    if len(table.repeated):
        ctx.fail(
            label,
            msg.SELECT_KEY_REPEATED(
                count=len(table.repeated),
                name=display_name(table.path),
                columns=columns,
                rows=table.repeated,
            ),
        )
    for requirement, found in table.unmet:
        if len(found):
            ctx.fail(
                Label.TABLE(table=name),
                requirement.problem(display_name(table.path), found),
            )


def _spooled(table: _Table, file: WorkingFile) -> Spooled:
    """Write a table's kept rows to ``file``, as a member of the prepared file."""
    rows = table.kept_buckets.spool(file.write, on_rows=advance)
    return _pprl_file.Spooled(file, rows, table.settings["columns"])
