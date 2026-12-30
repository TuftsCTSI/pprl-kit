"""Run ``pprl merge``: combine linked records from several sites, one row per person.

Rows with the same person key, at any site, belong to the same person. This is so only
if every site packed its tables with linkage files from the same run of pprl link, so
merge checks that first.

If several sites' records belong to the same person, each column's rule chooses which
value to keep. The strategies in ``prefer`` are tried in order. A tie under one goes to
the next, and a tie under every one goes to the first site.

- Each site's tables are locked to the merge agent's public key. merge decrypts them in
  memory, one chunk at a time. What it writes to disk as it works is encrypted too.
- The merged dataset file is locked to the recipient's public key, and signed with the
  merge agent's signing key.
- Each person gets a new random id in place of the person key.
- A merge agent who is also the link agent must not hold the sites' hashes with the
  sites' tables. So merge stops if a hash file or the link agent's private key is still
  in the workspace.
"""

import math
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from . import _locking, _wording
from . import _messages as msg
from ._checks import ValidationContext
from ._inputs import (
    check_columns,
    check_output,
    check_pprl_input,
    check_sites,
    checked_key_file,
    opened_bundle,
)
from ._io import CHUNK_ROWS
from ._locking import Compressed
from ._log import fact, info_log
from ._merge_checks import TableFacts, check_table, check_tables
from ._merge_rules import (
    Strategy,
    column_rules,
    has_value,
    merged_columns,
    strategy_of,
    table_partitions,
)
from ._messages import Label
from ._pprl_file import PprlFileError, file_name, lineage_ids
from ._progress import advance, finish_progress, step, stoppable
from ._schema import check_id_column
from ._shared import GROUP_COLUMN, PERSON_KEY, SITE_COLUMN, Role, paired, present
from ._ui import fail, ok_user
from ._working import Buckets, working_files

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ._locking import Unlocked
    from ._pprl_file import PprlFile
    from ._working import WorkingFiles


# ---------------------------------------------------------------------------
# The merge command
# ---------------------------------------------------------------------------


def merge(
    sites: list[str],
    id_column: str,
    tables: dict,
    bundle: str,
    output: str,
    *,
    private_key: str,
    link_files: Sequence[str] = (),
    provenance: dict,
    folder: Path | str,
) -> int:
    """Merge linked records from several sites into one dataset.

    Parameters
    ----------
    sites : list of str
        The sites. A tie goes to the first.
    id_column : str
        The project's `patient_id`. The merged tables use this name for each person's
        new id.
    tables : dict
        The primary key and column rules of each table.
    bundle : str
        Filename of the merge agent's bundle, which holds the recipient's public key.
    output : str
        Filename of the merged dataset file.
    private_key : str
        Filename of the merge agent's private key file, which unlocks the sites' tables.
    link_files : list of str, optional
        For a merge agent who is also the link agent: the filenames of every hash file
        and of the link agent's private key. merge stops if any of them exists.
    provenance : dict
        The ``project`` and ``bundle_set`` of the files.
    folder : Path or str
        The workspace. It holds every file named here.

    Returns
    -------
    int
        0 on success, 1 on failure.
    """
    inputs = _checked_inputs(
        sites,
        id_column,
        tables,
        bundle,
        output,
        private_key=private_key,
        link_files=link_files,
        provenance=provenance,
        folder=folder,
    )
    if inputs is None:
        return 1
    stoppable("merge", _rows_to_merge(inputs.unlocked, tables))

    sources = _Sources(inputs.unlocked, id_column)
    people: set[str] = set()
    scanned = _scanned_tables(tables, sources, people)
    if scanned is None:
        return 1
    sources.person_ids = _merged_person_ids(people)

    info_log(msg.MERGE_SITE_ORDER(sites=_wording.listed(sites)))
    with working_files(folder) as working:
        try:
            reports, compressed, by_sites = _merged_tables(
                inputs, scanned, sources, working
            )
        except _InconsistentError as problem:
            return fail(
                msg.MERGE_INCONSISTENT(table=problem.table, check=problem.check)
            )
        except PprlFileError as problem:  # A file changed after it was checked.
            return fail(str(problem))
        step(msg.STEP_WRITING_MERGED)
        _locking.write_merged(
            inputs.out_path,
            compressed,
            inputs.merge_bundle,
            inputs.private_file,
            provenance=provenance,
            inputs=[site_file.file for site_file in inputs.unlocked.values()],
        )
    finish_progress()
    _report_merged(reports, output)
    fact("people_by_sites", by_sites)
    return 0


@dataclass(frozen=True)
class _Inputs:
    """The checked inputs of merge, except the rows of the tables.

    ``unlocked`` holds each site's unlocked tables file, in the order of ``sites``.
    ``merge_bundle`` is the opened bundle.
    """

    sites: list[str]
    tables: dict
    unlocked: dict[str, Unlocked]
    private_file: PprlFile
    merge_bundle: PprlFile
    out_path: Path


def _checked_inputs(
    sites: list[str],
    id_column: str,
    tables: dict,
    bundle: str,
    output: str,
    *,
    private_key: str,
    link_files: Sequence[str],
    provenance: dict,
    folder: Path | str,
) -> _Inputs | None:
    """Check every input of merge but the tables' rows. Return None if a check fails."""
    ctx = ValidationContext()
    check_sites(ctx, sites, msg.MERGE_SITES_NOT_LIST)
    id_ok = check_id_column(ctx, id_column)
    check_tables(ctx, tables, id_column if id_ok else None)
    out_path = check_output(ctx, Label.OUTPUT, "output", output, folder)
    _check_link_files_gone(ctx, link_files, folder)
    site_files = _site_files(ctx, sites, folder, provenance)
    _check_same_linkage(ctx, site_files)
    private_file = checked_key_file(
        ctx,
        Label.PRIVATE_KEY,
        private_key,
        folder,
        "private_key",
        check=_locking.check_signer,
        provenance=provenance,
    )
    merge_bundle = opened_bundle(
        ctx,
        bundle,
        private_file,
        folder,
        provenance,
        role=Role.MERGE,
        check=_locking.check_public_key,
    )
    unlocked = _unlocked_sites(ctx, site_files, private_file)
    if ctx.conclude():
        return None
    if list(unlocked) != sites:  # Never: a failure would have stopped the run.
        raise AssertionError
    return _Inputs(
        sites=sites,
        tables=tables,
        unlocked=unlocked,
        private_file=present(private_file),
        merge_bundle=present(merge_bundle),
        out_path=present(out_path),
    )


def _check_link_files_gone(
    ctx: ValidationContext, link_files: Sequence[str], folder: Path | str
) -> None:
    """Check that none of ``link_files`` is in ``folder``."""
    if left := [name for name in link_files if (Path(folder) / name).exists()]:
        ctx.fail(
            Label.HASH_FILES, msg.MERGE_LINK_FILES_LEFT(names=_wording.listed(left))
        )


def _site_files(
    ctx: ValidationContext,
    sites: object,
    folder: Path | str,
    provenance: dict,
) -> dict[str, PprlFile | None]:
    """Check each site's packed tables file, and return them by site."""
    if not isinstance(sites, list):
        return {}
    return {
        site: check_pprl_input(
            ctx,
            Label.SITE_FILE(site=site),
            file_name("tables", site),
            folder,
            "tables",
            provenance=provenance,
            site=site,
            lazy=True,
        )
        for site in sites
    }


def _check_same_linkage(
    ctx: ValidationContext, site_files: dict[str, PprlFile | None]
) -> None:
    """Check that every site packed with linkage files from one run of pprl link.

    A tables file names its linkage file as its input, and that names every site's hash
    file. So every tables file must name the same hash files, one from each site.
    """
    linked = {
        site: lineage_ids(site_file.header["inputs"], "hashes")
        for site, site_file in site_files.items()
        if site_file is not None
    }
    if not linked:
        return
    first, expected = next(iter(linked.items()))
    other = [
        site
        for site, hashes in linked.items()
        if hashes != expected or set(hashes) != set(site_files)
    ]
    if other:
        ctx.fail(
            Label.SITES,
            msg.MERGE_OTHER_LINKAGE(sites=_wording.listed(other), first=first),
        )


def _unlocked_sites(
    ctx: ValidationContext,
    site_files: dict[str, PprlFile | None],
    private_file: PprlFile | None,
) -> dict[str, Unlocked]:
    """Unlock each site's tables file with the merge agent's ``private_file``.

    Skip each file that failed its own check. The tables are decrypted, and checked,
    only as they are read.
    """
    unlocked: dict[str, Unlocked] = {}
    if private_file is None:  # Its own check failed.
        return unlocked
    for site, site_file in site_files.items():
        if site_file is None:
            continue
        with ctx.attempt(Label.SITE_FILE(site=site), PprlFileError):
            unlocked[site] = _locking.unlock_for_agent(site_file, private_file)
    return unlocked


def _rows_to_merge(site_files: dict[str, Unlocked], tables: dict) -> int:
    """Count the table rows that merge reads, across every site."""
    return sum(
        rows
        for site_tables in site_files.values()
        for name, (rows, _columns) in site_tables.tables.items()
        if name in tables
    )


def _scanned_tables(
    tables: dict, sources: _Sources, people: set[str]
) -> dict[str, _Scanned] | None:
    """Read and check every table, before any is merged. Return None if one fails.

    Add each row's person to ``people``.
    """
    ctx = ValidationContext()
    step(msg.STEP_SCANNING, _rows_to_merge(sources.site_files, tables))
    scanned = {}
    for name, config in tables.items():
        found = _scan(ctx, name, config, sources, people)
        if found is not None:
            scanned[name] = found
    if ctx.conclude():
        return None
    return scanned


def _merged_tables(
    inputs: _Inputs,
    scanned: dict[str, _Scanned],
    sources: _Sources,
    working: WorkingFiles,
) -> tuple[dict, dict[str, Compressed], dict]:
    """Merge and compress every table, into ``working`` files.

    Return what merging did and the compressed table, each by table name, and how many
    people have rows from each number of sites, in any table. Raise _InconsistentError
    if a table fails merge's check of its own counts.
    """
    reports, compressed = {}, {}
    # Whether each person, by new id, has rows from each site, in any table.
    held = np.zeros((len(sources.person_ids) + 1, len(inputs.sites)), dtype=bool)
    # Each row counts twice: when it goes into a bucket, and when its bucket is merged.
    step(msg.STEP_MERGING, 2 * sum(table.facts.rows for table in scanned.values()))
    for name, config in inputs.tables.items():
        reports[name], compressed[name] = _merge_in_buckets(
            name,
            config,
            scanned[name],
            sources,
            inputs.sites,
            working=working,
            held=held,
        )
    return reports, compressed, _people_by_sites(held[1:])


def _people_by_sites(held: np.ndarray) -> dict:
    """Count the people with rows from each number of sites.

    ``held`` has a row for each person and a column for each site, and is true where the
    site has rows for the person.

    >>> _people_by_sites(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]], dtype=bool))
    {'1': 1, '2': 2, '3': 0}
    """
    sites = held.shape[1]
    found = np.bincount(held.sum(axis=1), minlength=sites + 1)
    return {str(count): int(found[count]) for count in range(1, sites + 1)}


def _report_merged(reports: dict, written: str) -> None:
    """Report and record what merging each table did, and the file ``written``."""
    for name, report in reports.items():
        _log_report(name, report)
    fact(
        "merge",
        {
            name: [
                {"partition": part_value, **_part_facts(part)}
                for part_value, part in report.items()
            ]
            for name, report in reports.items()
        },
    )
    ok_user(msg.WROTE_MERGED(name=written))


# How many rows a bucket holds, from all sites together. merge holds one bucket in
# memory at a time.
BUCKET_ROWS = 1_000_000


class _InconsistentError(Exception):
    """Raised when a merged table fails merge's check of its own counts."""

    table: str
    check: str

    def __init__(self, table: str, check: str) -> None:
        super().__init__(table, check)
        self.table, self.check = table, check


@dataclass
class _Scanned:
    """A table that has been read and checked.

    ``columns`` are the columns of every site's rows together. ``numeric`` says which
    columns of the primary key hold only numbers.
    """

    facts: TableFacts
    columns: list
    numeric: dict


@dataclass
class _Sources:
    """Where merge reads every site's rows, and each person's new id.

    ``person_ids`` is empty until every table is scanned.
    """

    site_files: dict[str, Unlocked]
    id_column: str
    person_ids: dict = field(default_factory=dict)

    def people(self, rows: pd.DataFrame) -> pd.Series:
        """Return the person key of each of ``rows``."""
        return rows[self.id_column]

    def chunks(self, table_name: str) -> Iterator[pd.DataFrame]:
        """Read every site's rows of a table, one chunk at a time, site by site.

        Each chunk also has SITE_COLUMN, and its person key is in the id column.
        """
        for site, site_file in self.site_files.items():
            for chunk in site_file.chunks(table_name, CHUNK_ROWS):
                yield chunk.rename(columns={PERSON_KEY: self.id_column}).assign(
                    **{SITE_COLUMN: site}
                )


def _site_columns(
    ctx: ValidationContext, table_name: str, sources: _Sources
) -> list[str] | None:
    """Return the columns of every site's copy of a table, with the id column.

    Return None if a site's table is missing, or not as pack wrote it.
    """
    id_column = sources.id_column
    columns, ok = [], True
    for site, site_file in sources.site_files.items():
        names = {"table": table_name, "site": site}
        if table_name not in site_file.tables:
            ctx.fail(
                Label.TABLE_SITE(**names),
                msg.SITE_TABLE_MISSING(name=file_name("tables", site), **names),
            )
            ok = False
            continue
        _rows, described = site_file.tables[table_name]
        header = pd.DataFrame(columns=described)
        if not check_columns(
            ctx,
            Label.TABLE_SITE_COLUMNS(**names),
            header,
            (PERSON_KEY,),
            table_name,
        ):
            ok = False
            continue
        for name in header.columns:
            column = id_column if name == PERSON_KEY else name
            if column not in columns:
                columns.append(column)
    return columns if ok else None


def _scan(
    ctx: ValidationContext,
    table_name: str,
    config: dict,
    sources: _Sources,
    people: set[str],
) -> _Scanned | None:
    """Read and check every site's rows of a table, one chunk at a time.

    Add each row's person to ``people``. Return None if a site's table is missing, or
    not as pack wrote it.
    """
    id_column = sources.id_column
    columns = _site_columns(ctx, table_name, sources)
    if columns is None:
        return None
    columns.append(SITE_COLUMN)
    rules = config if isinstance(config, dict) else {}
    partition_by = rules.get("partition_by")
    if not isinstance(partition_by, str) or partition_by not in columns:
        partition_by = None
    facts = TableFacts(columns, config, partition_by)
    key = rules.get("primary_key")
    if not isinstance(key, list):
        key = []
    numeric = {c: True for c in key if c != id_column and c in columns}
    label = Label.TABLE(table=table_name)
    with ctx.attempt(label, PprlFileError) as attempt:
        for chunk in sources.chunks(table_name):
            advance(len(chunk))
            facts.add(chunk)
            people.update(sources.people(chunk).unique())
            for column, so_far in numeric.items():
                numbers = pd.to_numeric(chunk[column], errors="coerce").notna()
                numeric[column] = so_far and bool(numbers.all())
    if attempt.failed:
        return None
    check_table(ctx, table_name, config, id_column, facts=facts)
    return _Scanned(facts, columns, numeric)


def _merge_in_buckets(
    table_name: str,
    config: dict,
    scanned: _Scanned,
    sources: _Sources,
    sites: list[str],
    *,
    working: WorkingFiles,
    held: np.ndarray,
) -> tuple[dict[str | None, PartCounts], Compressed]:
    """Merge a table, and compress it, one bucket of people at a time.

    Return what merging did, and the merged table. In ``held``, mark each site that has
    rows for each person.

    All of a person's rows go into one bucket, and each bucket covers a range of new
    ids. So if the primary key starts with the id column, the rows come out in the same
    order as if the whole table was merged at once. If it starts with another column,
    there is only one bucket.
    """
    id_column, primary_key = sources.id_column, config["primary_key"]
    count = 1
    if primary_key[0] == id_column:
        count = max(1, math.ceil(scanned.facts.rows / BUCKET_ROWS))
    stored = [c for c in scanned.columns if c != id_column] + [GROUP_COLUMN]
    buckets = Buckets(working, count, stored)
    people = len(sources.person_ids)
    site_of = {site: place for place, site in enumerate(sites)}
    for chunk in sources.chunks(table_name):
        ids = sources.people(chunk).map(sources.person_ids)
        rows = chunk.reindex(columns=stored[:-1]).assign(
            **{GROUP_COLUMN: ids.to_numpy()}
        )
        numbers = ids.astype(int)
        at_site = chunk[SITE_COLUMN].map(site_of).to_numpy(dtype=np.int64)
        held[numbers.to_numpy(), at_site] = True
        buckets.append(rows, (numbers - 1) * count // people)
        advance(len(chunk))

    report = {}
    numeric = {id_column: True, **scanned.numeric}

    def merged(df: pd.DataFrame) -> pd.DataFrame:
        advance(len(df))
        result, found = merge_table(df, config, sites, id_column)
        check = inconsistency(result, primary_key, found)
        if check:
            raise _InconsistentError(table_name, check)
        for part, counts in found.items():
            report.setdefault(part, PartCounts()).add(counts)
        return _sorted_by_key(result, primary_key, numeric)

    columns = merged_columns(primary_key, column_rules(config))
    file = working.new()
    with _locking.compressing(file) as write:
        rows = buckets.spool(write, columns, merged)
    return report, Compressed(file, rows, columns)


def inconsistency(
    result: pd.DataFrame, primary_key: list[str], report: dict[str | None, PartCounts]
) -> str | None:
    """Describe what is wrong with a merged table, or return None if nothing is.

    Each check must hold for any data, so a failure is a fault in pprl:

    - Each primary key appears once.
    - No more rows come out than went in.
    - No merged row holds two rows from the same site.
    - For each column, the rows that differed, and the rows with no value, are each no
      more than the number of rows.
    - The values not kept are no more than the rows merged into others, because each
      merged row keeps every value of its winning row.
    - Every row that differed has a recorded decision.
    """
    if len(result.columns) and result.duplicated(primary_key).any():
        return msg.MERGE_CHECKS["key"]()
    for part in report.values():
        if part.rows_out > part.rows_in:
            return msg.MERGE_CHECKS["rows"]()
        if part.site_twice:
            return msg.MERGE_CHECKS["sites"]()
        for column, counts in part.columns.items():
            merged_away = part.rows_in - part.rows_out
            for check, broken in (
                ("conflicts", counts.conflicts > part.rows_out),
                ("changed", counts.changed > merged_away),
                ("empty", counts.empty > part.rows_out),
                (
                    "decided",
                    counts.lead is None
                    and sum(counts.decided.values()) != counts.conflicts,
                ),
            ):
                if broken:
                    return msg.MERGE_CHECKS[check](column=column)
    return None


def _described(criterion: tuple[str, str | None]) -> str:
    """Describe what decided a conflict."""
    strategy, column = criterion
    if strategy == BY_SITES:
        return msg.MERGE_BY_SITES
    if column is None:
        return strategy
    return msg.MERGE_BY_STRATEGY(strategy=strategy, column=column)


def _how(counts: ColumnCounts) -> str:
    """Describe, in brackets, what decided a column's conflicts."""
    if not counts.conflicts:
        return ""
    if counts.lead is not None:
        return f" ({msg.MERGE_SAME_ROW(lead=counts.lead)})"
    decided = sorted(counts.decided.items(), key=lambda item: -item[1])
    return (
        " ("
        + _wording.listed(
            msg.MERGE_DECIDED(count=count, criterion=_described(criterion))
            for criterion, count in decided
        )
        + ")"
    )


def _no_lead(counts: ColumnCounts) -> str:
    """Describe the merged rows whose sites had no value in a column, if any."""
    if not counts.no_lead:
        return ""
    return f"; {msg.MERGE_NO_LEAD(count=counts.no_lead)}"


def _part_facts(part: PartCounts) -> dict:
    """Write a table's or partition's counts for the run's data line."""
    return {
        "rows_in": part.rows_in,
        "rows_out": part.rows_out,
        "rows_by_site": part.rows_by_site,
        "people": part.people,
        "people_by_site": part.people_by_site,
        "several_sites": part.several_sites,
        "columns": {
            column: {
                "conflicts": counts.conflicts,
                "changed": counts.changed,
                "empty": counts.empty,
                "no_lead": counts.no_lead,
                "decided": [
                    [strategy, on, count]
                    for (strategy, on), count in counts.decided.items()
                ],
            }
            for column, counts in part.columns.items()
        },
    }


def _log_report(table_name: str, report: dict[str | None, PartCounts]) -> None:
    """Log what merging a table did, column by column, across its partitions."""
    total = PartCounts()
    for part in report.values():
        total.add(part)
    info_log(
        msg.MERGE_TABLE_REPORT(
            table=table_name, rows_in=total.rows_in, rows_out=total.rows_out
        )
    )
    for column, counts in total.columns.items():
        info_log(
            msg.MERGE_COLUMN_REPORT(
                column=column,
                conflicts=counts.conflicts,
                how=_how(counts),
                changed=counts.changed,
                empty=counts.empty,
                no_lead=_no_lead(counts),
            )
        )


def _merged_person_ids(people: set[str]) -> dict[str, str]:
    """Give each person key a new id, the same in every merged table.

    The ids are a random shuffle of 1 to M, from the operating system's randomness. So
    they reveal nothing about the sites or the person keys.
    """
    ordered = sorted(people)
    ids = secrets.SystemRandom().sample(range(1, len(ordered) + 1), len(ordered))
    return dict(paired(ordered, map(str, ids)))


def _sorted_by_key(
    result: pd.DataFrame, primary_key: list[str], numeric: dict[str, bool]
) -> pd.DataFrame:
    """Sort rows by primary key, comparing ``numeric`` columns as numbers.

    ``numeric`` is for the whole table, so that every bucket is sorted the same way.
    """
    sort_cols = [c for c in primary_key if c in result.columns]
    keys = {
        col: pd.to_numeric(result[col], errors="coerce")
        if numeric[col]
        else result[col]
        for col in sort_cols
    }
    order = pd.DataFrame(keys).sort_values(sort_cols, kind="stable").index
    return result.loc[order].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Merging one table
# ---------------------------------------------------------------------------


BY_SITES = "sites"  # Says that the order of the sites decided a conflict


class _Winners(NamedTuple):
    """Which row wins in each group, and why.

    - ``rows`` gives the index label of each group's winning row.
    - ``decided`` gives, for each group whose values differ, the position of the
      strategy that decided it, or BY_SITES.
    - ``no_lead`` counts the groups with two or more rows and no value.
    """

    rows: pd.Series
    decided: pd.Series
    no_lead: int


def _winners(
    df: pd.DataFrame,
    groups: pd.Series,
    column: str,
    criteria: list[tuple[Strategy, dict]],
    site_order: list[str],
) -> _Winners:
    """Find the row whose ``column`` value wins in each group, and why.

    ``groups`` gives each row's group number. The rows of a group are ranked by these,
    in order, and the first row wins:

    1. Whether they have a value in ``column``. If no row of a group has one, every row
       takes part, and the strategies that rank by other columns still decide.
    2. Each strategy. Rows that a strategy cannot rank at all stay tied.
    3. The site's place in ``site_order``. This settles every tie that is left, because
       a group holds at most one row from each site.
    """
    filled = has_value(df[column])
    any_filled = filled.groupby(groups).transform("any")
    taking_part = filled | ~any_filled
    rows, keys = df[taking_part], groups[taking_part]
    differ = df.loc[filled, column].groupby(groups[filled]).nunique() > 1  # noqa: PD101 (per group)
    decided = pd.Series(BY_SITES, index=differ.index[differ], dtype=object)
    no_lead = int((groups[~any_filled].value_counts() > 1).sum())
    for position, (strategy, settings) in enumerate(criteria):
        ranks = strategy.ranks(rows, settings)
        best = ranks.groupby(keys).transform("max")
        kept = best.isna() | (ranks == best)
        rows, keys = rows[kept], keys[kept]
        agreed = rows[column].groupby(keys).nunique() == 1  # noqa: PD101 (per group)
        settled = agreed.index[agreed].intersection(decided.index)
        settled = settled[decided[settled] == BY_SITES]
        decided[settled] = position
    order = pd.DataFrame(
        {
            "group": keys.to_numpy(),
            "site": rows[SITE_COLUMN].map({s: i for i, s in enumerate(site_order)}),
            "position": range(len(rows)),
        },
        index=rows.index,
    ).sort_values(["group", "site", "position"], kind="stable")
    first = ~order["group"].duplicated()
    winners = pd.Series(order.index[first], index=order["group"][first].to_numpy())
    return _Winners(winners, decided, no_lead)


class _LeadRule(NamedTuple):
    """How to choose a lead column's row, and the columns that follow it."""

    criteria: list[tuple[Strategy, dict]]
    followers: list[str]


def _lead_rules(column_config: dict) -> dict[str, _LeadRule]:
    """Return the rule of each column that has ``prefer``."""
    return {
        name: _LeadRule(
            criteria=[strategy_of(item) for item in spec["prefer"]],
            followers=[
                f for f, fs in column_config.items() if fs.get("same_row_as") == name
            ],
        )
        for name, spec in column_config.items()
        if "prefer" in spec
    }


@dataclass
class ColumnCounts:
    """What merging decided for one column of a table or partition.

    - ``lead`` is the column that this one follows, or None.
    - ``conflicts`` counts the merged rows whose sites had different values.
    - ``changed`` counts the sites' values that differ from the merged row's value.
    - ``empty`` counts the merged rows with no value.
    - ``decided`` counts the conflicts that each criterion decided, by (strategy, the
      column it ranks by). The order of the sites is (BY_SITES, None).
    - ``no_lead`` counts the merged rows from two or more sites where no site has a
      value, so that the other criteria chose the row.
    """

    lead: str | None
    conflicts: int = 0
    changed: int = 0
    empty: int = 0
    decided: dict = field(default_factory=dict)
    no_lead: int = 0

    def add(self, other: ColumnCounts) -> None:
        """Add the counts from ``other``, the same column in another partition."""
        self.conflicts += other.conflicts
        self.changed += other.changed
        self.empty += other.empty
        self.no_lead += other.no_lead
        for reason, count in other.decided.items():
            self.decided[reason] = self.decided.get(reason, 0) + count


@dataclass
class PartCounts:
    """What merging one table, or one partition of it, did.

    ``people`` counts the people with rows, and ``several_sites`` those with rows from
    two or more sites. ``site_twice`` counts the rows that merge into another row of the
    same site, which only a fault in pprl can cause.

    The counts of people add up across buckets, which hold different people. They do not
    add up across partitions, which can hold the same people.
    """

    rows_in: int = 0
    rows_out: int = 0
    columns: dict = field(default_factory=dict)
    rows_by_site: dict = field(default_factory=dict)
    people: int = 0
    people_by_site: dict = field(default_factory=dict)
    several_sites: int = 0
    site_twice: int = 0

    def add(self, other: PartCounts) -> None:
        """Add the counts from ``other``, another bucket or partition."""
        self.rows_in += other.rows_in
        self.rows_out += other.rows_out
        for column, counts in other.columns.items():
            self.columns.setdefault(column, ColumnCounts(counts.lead)).add(counts)
        for mine, theirs in (
            (self.rows_by_site, other.rows_by_site),
            (self.people_by_site, other.people_by_site),
        ):
            for site, count in theirs.items():
                mine[site] = mine.get(site, 0) + count
        self.people += other.people
        self.several_sites += other.several_sites
        self.site_twice += other.site_twice


def _criterion(
    position: object, criteria: Sequence[tuple[Strategy, dict]]
) -> tuple[str, str | None]:
    """Name what decided a conflict, as (strategy, the column it ranks by).

    ``position`` is as in _Winners. For the order of the sites, return (BY_SITES, None).
    """
    if not isinstance(position, int):  # BY_SITES
        return BY_SITES, None
    strategy, settings = criteria[position]
    return strategy.name, settings["column"]


def _counted(
    df: pd.DataFrame,
    groups: pd.Series,
    column: str,
    merged: pd.Series,
    lead: str | None,
    *,
    decided: pd.Series | None = None,
    criteria: Sequence[tuple[Strategy, dict]] = (),
) -> ColumnCounts:
    """Count what merging one column did. ``merged`` holds each group's value.

    The column either has ``criteria``, with what ``decided`` each conflict, or follows
    ``lead``.
    """
    filled = has_value(df[column])
    values, keys = df.loc[filled, column], groups[filled].to_numpy()
    kept = merged.to_numpy()[keys]
    counts = ColumnCounts(
        lead=lead,
        conflicts=int((values.groupby(keys).nunique() > 1).sum()),  # noqa: PD101 (per group)
        changed=int((values.to_numpy() != kept).sum()),
        empty=int((merged == "").sum()),
    )
    if decided is not None:
        for position, count in decided.value_counts().items():
            counts.add(
                ColumnCounts(None, decided={_criterion(position, criteria): count})
            )
    return counts


def _site_counts(df: pd.DataFrame, site_order: list[str]) -> PartCounts:
    """Count the rows in ``df`` and their people, for every site in ``site_order``."""
    rows = df[SITE_COLUMN].value_counts()
    held = df[[GROUP_COLUMN, SITE_COLUMN]].drop_duplicates()
    people = held[SITE_COLUMN].value_counts()
    sites_each = held[GROUP_COLUMN].value_counts()
    return PartCounts(
        rows_in=len(df),
        rows_by_site={site: int(rows.get(site, 0)) for site in site_order},
        people=len(sites_each),
        people_by_site={site: int(people.get(site, 0)) for site in site_order},
        several_sites=int((sites_each > 1).sum()),
    )


def merge_table(
    df: pd.DataFrame, table_config: dict, site_order: list[str], id_column: str
) -> tuple[pd.DataFrame, dict[str | None, PartCounts]]:
    """Merge every site's rows of one table, which check_table has checked.

    ``df`` has GROUP_COLUMN and SITE_COLUMN. In the result, ``id_column`` holds the
    values of GROUP_COLUMN. ``site_order`` breaks ties.

    Return the merged rows, and what merging did, by partition value. A partition with
    no rows is left out. The key is None for a table without partitions.
    """
    primary_key = table_config["primary_key"]
    report = {}
    if "columns" in table_config:
        column_config = table_config["columns"]
        result, report[None] = _merge_simple_table(
            df, column_config, primary_key, site_order, id_column
        )
        return result, report

    partition_by = table_config["partition_by"]
    partition_results = []
    for partition_value, partition_spec in table_partitions(table_config).items():
        partition_df = df[df[partition_by] == partition_value]
        if len(partition_df) == 0:
            continue
        column_config = partition_spec["columns"]
        result, report[partition_value] = _merge_simple_table(
            partition_df, column_config, primary_key, site_order, id_column
        )
        partition_results.append(result)
    if not partition_results:
        return pd.DataFrame(), report
    return pd.concat(partition_results, ignore_index=True), report


def _merge_simple_table(
    df: pd.DataFrame,
    column_config: dict,
    primary_key: list[str],
    site_order: list[str],
    id_column: str,
) -> tuple[pd.DataFrame, PartCounts]:
    """Merge a table, or one partition of it, with one set of column rules.

    Return the merged rows, in the order that each primary key first appears, and what
    merging did.
    """
    group_cols = [GROUP_COLUMN if c == id_column else c for c in primary_key]
    groups = df.groupby(group_cols, sort=False).ngroup()
    result = df.loc[~groups.duplicated(), group_cols].reset_index(drop=True)
    counts = _site_counts(df, site_order)
    counts.rows_out = len(result)
    counts.site_twice = int(df.duplicated([*group_cols, SITE_COLUMN]).sum())

    for lead, rule in _lead_rules(column_config).items():
        winners = _winners(df, groups, lead, rule.criteria, site_order)
        for column in (lead, *rule.followers):
            if "drop_after_merge" in column_config[column]:
                continue
            merged = pd.Series("", index=result.index, dtype=object)
            merged[winners.rows.index] = df.loc[
                winners.rows.to_numpy(), column
            ].to_numpy()
            result[column] = merged
            if column == lead:
                found = _counted(
                    df,
                    groups,
                    column,
                    merged,
                    None,
                    decided=winners.decided,
                    criteria=rule.criteria,
                )
                found.no_lead = winners.no_lead
            else:
                found = _counted(df, groups, column, merged, lead)
            counts.columns[column] = found

    result = result.rename(columns={GROUP_COLUMN: id_column})
    columns = merged_columns(primary_key, [column_config])
    return result[[c for c in columns if c in result.columns]], counts
