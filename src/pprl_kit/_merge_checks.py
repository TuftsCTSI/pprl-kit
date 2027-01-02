"""Check the merge rules in project.yml, alone and against the sites' data.

pprl invite checks the rules alone. pprl merge checks them again, with every site's
rows, before it merges anything.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from . import _messages as msg
from . import _wording
from ._merge_rules import (
    Comparison,
    column_rules,
    comparisons_of,
    has_value,
    listed_values,
    ranking_problem,
    table_columns,
    table_partitions,
)
from ._messages import Label
from ._names import TABLE, check_names
from ._pprl_file import file_name
from ._settings import form_problems, values_problem
from ._shared import (
    GROUP_COLUMN,
    LONGEST_COLUMN,
    SITE_COLUMN,
    is_column_name,
    is_own_column,
    paired,
    repeated,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pandas as pd

    from ._checks import ValidationContext

# The table settings that pprl hash applies. Only project.yml gives them with the merge
# rules.
SELECTION_KEYS = ("keep",)
# A table gives its column rules in one of these two forms.
_RULES = ("columns",)
_PARTITIONED_RULES = ("partition_by", "partitions")
# A column's rule has exactly one of these, or the two in _HIDDEN_LEAD.
_COLUMN_KEYS = ("prefer", "same_row_as", "drop_after_merge")
# A column that is left out of the merged table can still choose the row for other
# columns.
_HIDDEN_LEAD = {"prefer", "drop_after_merge"}
MOST_TABLES = 50
MOST_COLUMNS = 1_000  # In each table, with its primary key
MOST_PARTITIONS = 100  # In each table
MOST_PREFER = 20  # Strategies in each `prefer`


def check_tables(
    ctx: ValidationContext, tables: object, id_column: str | None = None
) -> bool:
    """Check the names and primary keys of `tables`, and return whether to go on.

    Each primary key must include ``id_column``, if it is given.
    """
    if not isinstance(tables, dict) or len(tables) == 0:
        ctx.fail(Label.TABLES, msg.TABLES_NOT_SETTINGS(value=_wording.shown(tables)))
        return False
    if len(tables) > MOST_TABLES:
        problem = msg.TABLES_TOO_MANY(most=MOST_TABLES, count=len(tables))
        ctx.fail(Label.TABLES, problem)
        return False
    if not check_names(ctx, Label.TABLES, tables, TABLE):
        return False
    if id_column is not None:
        for name, config in tables.items():
            key = config.get("primary_key") if isinstance(config, dict) else None
            if not is_primary_key(key, id_column):
                ctx.fail(
                    Label.TABLES, msg.PRIMARY_KEY_INVALID(table=name, column=id_column)
                )
                return False
    return True


def is_primary_key(value: object, id_column: str | None) -> bool:
    """Tell whether ``value`` is a list of columns that includes any ``id_column``.

    >>> [is_primary_key(v, "id") for v in (["id", "day"], ["day"], "id", [])]
    [True, False, False, False]
    """
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(column, str) for column in value)
        and (id_column is None or id_column in value)
    )


class TableFacts:
    """What the checks of a table's rules need to know about its rows.

    The facts are gathered one chunk at a time, so a table is never held in memory at
    once. ``empty`` counts the rows with no partition value, and ``values`` holds the
    other partition values. ``bad`` gives, for each comparison in the rules, the values
    that it cannot compare.
    """

    columns: list[str]
    partition_by: str | None
    rows: int
    empty: int
    values: set[str]
    bad: dict[tuple, _Uncompared]

    def __init__(
        self, columns: list[str], config: dict, partition_by: str | None = None
    ) -> None:
        self.columns, self.partition_by = list(columns), partition_by
        self.rows = self.empty = 0
        self.values = set()
        self.bad = {}
        for scope, comparison in _comparisons(config, self.columns, partition_by):
            key = _compared(scope, comparison)
            self.bad.setdefault(key, _Uncompared(comparison))

    def add(self, chunk: pd.DataFrame) -> None:
        """Add a chunk of rows, with SITE_COLUMN."""
        self.rows += len(chunk)
        parts = {None: chunk}
        if self.partition_by:
            filled = has_value(chunk[self.partition_by])
            self.empty += int((~filled).sum())
            self.values.update(chunk.loc[filled, self.partition_by])
            parts = dict(list(chunk.groupby(self.partition_by, sort=False)))
        for (scope, *_), found in self.bad.items():
            rows = parts.get(scope)
            if rows is None:  # No row of the chunk is in this partition.
                continue
            compared = found.comparison.column
            if compared not in rows.columns:
                continue
            bad = found.comparison.bad(rows[compared])
            found.count += int(bad.sum())
            _note_sites(found.sites, rows.loc[bad, SITE_COLUMN])

    def whole(self) -> _PartFacts:
        """Return the facts of the whole table."""
        return _PartFacts(self, None)

    def part(self, scope: str | None) -> _PartFacts | None:
        """Return the facts of one partition, or None if it has no rows."""
        if scope is not None and scope not in self.values:
            return None
        return _PartFacts(self, scope)


def _note_sites(sites: list[str], found: pd.Series) -> None:
    """Add the sites in ``found`` to ``sites``, in the order they were found."""
    for site in found.unique():
        if site not in sites:
            sites.append(site)


@dataclass
class _Uncompared:
    """How many values one comparison cannot compare, and their sites."""

    comparison: Comparison
    count: int = 0
    sites: list = field(default_factory=list)


class _PartFacts:
    """The facts of one partition of a table, or of the whole table."""

    facts: TableFacts
    scope: str | None
    columns: list[str]

    def __init__(self, facts: TableFacts, scope: str | None) -> None:
        self.facts, self.scope, self.columns = facts, scope, facts.columns

    def bad(self, comparison: Comparison) -> tuple[int, list[str]]:
        """Count the values ``comparison`` cannot compare, and list their sites."""
        found = self.facts.bad[_compared(self.scope, comparison)]
        return found.count, found.sites


def _compared(scope: str | None, comparison: Comparison) -> tuple:
    """Return the key for what a comparison compares, in a partition or the whole table.

    Comparisons of the same values have the same key, so that each bad value counts
    once.
    """
    return scope, comparison.strategy.key(comparison.settings), comparison.skip


def _comparisons(
    config: dict, columns: list[str], partition_by: str | None
) -> Iterator[tuple[str | None, Comparison]]:
    """List a table's comparisons that can meet a value they cannot compare.

    Each has its partition, or None for every row. The rules can be unchecked, so
    the list can include a rule that is wrong for another reason.
    """
    if not isinstance(config, dict):
        return
    parts = {None: config.get("columns")}
    if partition_by:
        parts = {
            value: spec.get("columns")
            for value, spec in table_partitions(config).items()
            if isinstance(spec, dict)
        }
    for scope, column_config in parts.items():
        if not isinstance(column_config, dict):
            continue
        for column, spec in column_config.items():
            prefer = spec.get("prefer") if isinstance(spec, dict) else None
            if not isinstance(prefer, list):
                continue
            valid = [
                item
                for position, item in enumerate(prefer, start=1)
                if ranking_problem(column, position, item, columns) is None
            ]
            for comparison in comparisons_of(valid):
                if comparison.strategy.unreadable is not None:
                    yield scope, comparison


def site_comparisons(config: dict) -> dict:
    """Return what merge will compare in a table, for a site's bundle.

    ``partitions`` gives the values of the partition column, by its name. ``compared``
    gives each comparison as a ``prefer`` item, with its partition, or None for every
    row, and the values that it skips. Comparisons that need the same values of the same
    rows are listed once, with the values that all of them skip.

    >>> site_comparisons({"primary_key": ["id"], "columns": {
    ...     "a": {"prefer": [{"latest": "day"}]},
    ...     "b": {"prefer": [{"earliest": "day"}]}, "day": {},
    ... }})["compared"]
    [{'partition': None, 'compare': {'latest': 'day'}, 'skip': []}]
    """
    columns = table_columns(config)
    partition_by = config.get("partition_by")
    if not isinstance(partition_by, str) or partition_by not in columns:
        partition_by = None
    compared = {}
    for scope, comparison in _comparisons(config, columns, partition_by):
        strategy, settings, skip = comparison
        listed = tuple(listed_values(settings)) if strategy.lists_values else ()
        item = compared.setdefault(
            (scope, strategy.unreadable, comparison.column, listed),
            {
                "partition": scope,
                "compare": strategy.written(settings),
                "skip": list(skip),
            },
        )
        item["skip"] = [value for value in item["skip"] if value in skip]
    return {
        "partitions": (
            {partition_by: list(table_partitions(config))} if partition_by else {}
        ),
        "compared": list(compared.values()),
    }


def _form_problems(
    table_name: str, config: object, *, selection: bool
) -> Iterator[tuple[str, str]]:
    """List what is wrong with the form of a table's settings, at every level.

    Each problem is a label and a message. ``selection`` says whether the settings also
    need SELECTION_KEYS.
    """
    label = Label.TABLE(table=table_name)
    place = msg.PLACE_TABLE(table=table_name)
    common = ("primary_key", *(SELECTION_KEYS if selection else ()))
    allowed = (*common, *_RULES, *_PARTITIONED_RULES)
    given = config if isinstance(config, dict) else {}
    partitioned = any(key in given for key in _PARTITIONED_RULES)
    both = partitioned and "columns" in given
    rules = _PARTITIONED_RULES if partitioned else _RULES
    needed = common if both else (*common, *rules)
    for problem in form_problems(place, config, needed, allowed):
        yield label, problem
    if both:
        yield label, msg.COLUMNS_AND_PARTITIONS(table=table_name)
    if "columns" in given:
        yield from _column_form_problems(table_name, given["columns"])
    if "partitions" not in given:
        return
    if not isinstance(given["partitions"], dict) or not given["partitions"]:
        yield label, msg.PARTITIONS_NOT_SETTINGS(table=table_name)
        return
    for value, spec in given["partitions"].items():
        shown = _wording.shown_listed(value)
        part = Label.PARTITION(table=table_name, value=shown)
        place = msg.PLACE_PARTITION(table=table_name, value=shown)
        for problem in form_problems(place, spec, _RULES):
            yield part, problem
        if isinstance(spec, dict) and "columns" in spec:
            yield from _column_form_problems(part, spec["columns"])


def _well_formed(rule: object) -> bool:
    """Tell whether a column's rule has one of _COLUMN_KEYS, or is a _HIDDEN_LEAD.

    >>> [_well_formed(r) for r in ({"prefer": []}, {}, {"keep": True}, None)]
    [True, False, False, False]
    """
    return isinstance(rule, dict) and (
        (len(rule) == 1 and set(rule) <= set(_COLUMN_KEYS))
        or rule.keys() == _HIDDEN_LEAD
    )


def _column_form_problems(
    part_name: str, column_config: object
) -> Iterator[tuple[str, str]]:
    """List what is wrong with the form of a table's or partition's `columns`.

    ``part_name`` names the table, or the table and partition, for messages.
    """
    if not isinstance(column_config, dict):
        yield (
            Label.TABLE(table=part_name),
            msg.COLUMNS_NOT_SETTINGS(table=part_name),
        )
        return
    for column, rule in column_config.items():
        if _well_formed(rule):
            continue
        label = Label.TABLE_COLUMN(table=part_name, column=column)
        place = msg.PLACE_COLUMN(column=column)
        problems = form_problems(place, rule, (), _COLUMN_KEYS)
        for problem in problems:
            yield label, problem
        if problems or not isinstance(rule, dict):
            continue
        yield (
            label,
            msg.COLUMN_RULE_INVALID(
                column=column, found=_wording.listed(rule) or msg.COLUMN_RULE_EMPTY
            ),
        )


def _named(config: object) -> list:
    """List every column that a table's settings name, however wrong they are.

    >>> _named({"primary_key": ["id", "day"], "partition_by": "day",
    ...         "partitions": {"a": {"columns": {"score": {}}}}})
    ['id', 'day', 'score']
    """
    if not isinstance(config, dict):
        return []
    key = config.get("primary_key")
    named = list(key) if isinstance(key, list) else []
    if "partition_by" in config:
        named.append(config["partition_by"])
    for rules in column_rules(config):
        named += rules
    once = []  # Not a set, which cannot hold a setting that is a list or a block.
    for column in named:
        if column not in once:
            once.append(column)
    return once


def _check_form(
    ctx: ValidationContext,
    table_name: str,
    config: object,
    id_column: str | None,
    *,
    selection: bool,
) -> bool:
    """Check the form of a table's settings, its column names and its primary key.

    Return whether the table's rules can be checked. If a column's name is wrong, check
    nothing else.
    """
    if misnamed := [c for c in _named(config) if not is_column_name(c)]:
        names = (_wording.written(c, LONGEST_COLUMN) for c in misnamed)
        ctx.fail(
            Label.TABLE(table=table_name),
            msg.TABLE_COLUMN_NAMES_INVALID(
                table=table_name,
                columns=_wording.supplied_list(names),
                longest=LONGEST_COLUMN,
            ),
        )
        return False
    problems = list(_form_problems(table_name, config, selection=selection))
    usable = False
    if isinstance(config, dict) and "primary_key" in config:
        key, label = config["primary_key"], Label.TABLE(table=table_name)
        usable = is_primary_key(key, id_column)
        if usable and (twice := repeated(key)):
            problem = msg.PRIMARY_KEY_REPEATED(table=table_name, columns=twice)
            problems.append((label, problem))
        if not usable and id_column is not None:
            problem = msg.PRIMARY_KEY_INVALID(table=table_name, column=id_column)
            problems.append((label, problem))
    for label, problem in problems:
        ctx.fail(label, problem)
    return usable and not problems


def check_table(
    ctx: ValidationContext,
    table_name: str,
    table_config: object,
    id_column: str | None,
    *,
    selection: bool = False,
    facts: TableFacts | None = None,
) -> bool:
    """Check a table's merge rules, and, given ``facts``, check them against its data.

    Anything that the settings leave unclear is an error, such as a column with no rule.
    With ``facts``, the data must have exactly the columns that the rules name, and the
    strategies must be able to compare every value.

    Return whether the settings have the right form. If not, the rules are not checked.

    Parameters
    ----------
    ctx : ValidationContext
        Collects the results.
    table_name : str
        The table's name, for messages.
    table_config : dict
        The table's settings.
    id_column : str or None
        The id column, or None if the project has no usable one.
    selection : bool
        Whether the settings must also have SELECTION_KEYS, whose values are not checked
        here.
    facts : TableFacts, optional
        What every site's rows hold.
    """
    if not _check_form(ctx, table_name, table_config, id_column, selection=selection):
        return False
    table_config = cast("dict", table_config)
    label = Label.TABLE(table=table_name)
    primary_key = table_config["primary_key"]
    named = table_columns(table_config)
    if len(named) > MOST_COLUMNS:
        ctx.fail(
            label,
            msg.TABLE_COLUMNS_TOO_MANY(
                table=table_name, most=MOST_COLUMNS, count=len(named)
            ),
        )
    # The id column can be named PERSON_KEY.
    if used := [c for c in named if is_own_column(c) and c != id_column]:
        columns = [_wording.supplied(c) for c in used]
        ctx.fail(label, msg.TABLE_COLUMNS_RESERVED(table=table_name, columns=columns))
    if facts is not None:
        missing = [c for c in primary_key if c != id_column and c not in facts.columns]
        if missing:
            ctx.fail(
                label, msg.PRIMARY_KEY_NOT_IN_DATA(table=table_name, columns=missing)
            )
            return True

    columns = named if facts is None else facts.columns
    if "columns" in table_config:
        _check_columns(
            ctx,
            table_name,
            table_name,
            table_config["columns"],
            primary_key,
            columns=columns,
            part=None if facts is None else facts.whole(),
            id_column=id_column,
        )
        return True
    partition_by = table_config["partition_by"]
    if partition_by not in primary_key:
        ctx.fail(
            label,
            msg.PARTITION_BY_NOT_IN_KEY(
                table=table_name, column=_wording.shown(partition_by)
            ),
        )
        return True
    _check_partitions(
        ctx, table_name, table_config, columns, facts=facts, id_column=id_column
    )
    return True


def _where(sites: list[str], table_name: str) -> str:
    """Name the rows of ``table_name`` in each of the ``sites``' files."""
    return _wording.listed(
        msg.ROWS_IN_TABLE(name=file_name("tables", site), table=table_name)
        for site in sites
    )


def _check_columns(
    ctx: ValidationContext,
    table_name: str,
    part_name: str,
    column_config: dict,
    primary_key: list[str],
    *,
    columns: list[str],
    part: _PartFacts | None,
    id_column: str | None,
) -> None:
    """Check the rules of a table's or partition's columns.

    ``part_name`` names the table, or the table and partition, for messages. A strategy
    can compare any of ``columns``.
    """
    if ruled := [c for c in column_config if c in primary_key]:
        ctx.fail(
            Label.TABLE(table=part_name),
            msg.PRIMARY_KEY_RULES(table=part_name, columns=ruled),
        )
    if part is not None:
        _check_declared(
            ctx, part_name, column_config, primary_key, part=part, id_column=id_column
        )

    for col_name, col_spec in column_config.items():
        _check_column(
            ctx,
            Label.TABLE_COLUMN(table=part_name, column=col_name),
            col_name,
            col_spec,
            column_config,
            columns=columns,
            part=part,
            table_name=table_name,
        )


def _check_declared(
    ctx: ValidationContext,
    part_name: str,
    column_config: dict,
    primary_key: list[str],
    *,
    part: _PartFacts,
    id_column: str | None,
) -> None:
    """Check that each column of the data has a rule, and each rule has a column.

    The columns of ``primary_key`` need no rule, because merge never chooses between
    their values.
    """
    label = Label.TABLE(table=part_name)
    internal_cols = {SITE_COLUMN, GROUP_COLUMN}
    data_cols = set(part.columns) - set(primary_key) - internal_cols
    data_cols -= {id_column}
    declared_cols = set(column_config.keys())

    undeclared = data_cols - declared_cols
    if undeclared:
        ctx.fail(
            label,
            msg.COLUMNS_UNDECLARED(table=part_name, columns=sorted(undeclared)),
        )
    absent = declared_cols - data_cols - set(primary_key)
    if absent:
        ctx.fail(
            label,
            msg.COLUMNS_NOT_IN_DATA(table=part_name, columns=sorted(map(str, absent))),
        )


def _check_column(
    ctx: ValidationContext,
    label: str,
    column: str,
    rule: dict,
    column_config: dict,
    *,
    columns: list[str],
    part: _PartFacts | None,
    table_name: str,
) -> None:
    """Check each setting in a column's ``rule``, in a table's ``column_config``."""
    if "prefer" in rule:
        _check_prefer(
            ctx,
            label,
            column,
            rule["prefer"],
            columns=columns,
            part=part,
            table_name=table_name,
        )
    if "same_row_as" in rule:
        lead = rule["same_row_as"]
        if not isinstance(lead, str) or lead not in column_config:
            ctx.fail(
                label, msg.SAME_ROW_UNKNOWN(column=column, target=_wording.shown(lead))
            )
        elif "prefer" not in column_config[lead]:
            ctx.fail(label, msg.SAME_ROW_NO_PREFER(column=column, target=lead))
    if "drop_after_merge" in rule and rule["drop_after_merge"] is not True:
        ctx.fail(
            label,
            msg.COLUMN_BAD_DROP(
                column=column, value=_wording.shown(rule["drop_after_merge"])
            ),
        )


def _check_prefer(
    ctx: ValidationContext,
    label: str,
    column: str,
    prefer: object,
    *,
    columns: list[str],
    part: _PartFacts | None,
    table_name: str,
) -> None:
    """Check each strategy in a column's ``prefer``. It can compare any of ``columns``.

    For values that a strategy cannot compare, show how many there are and the sites'
    files. Never show a value or a person key.
    """
    if not isinstance(prefer, list):
        ctx.fail(label, msg.PREFER_NOT_LIST(column=column))
        return
    if len(prefer) > MOST_PREFER:
        problem = msg.PREFER_TOO_MANY(
            column=column, most=MOST_PREFER, count=len(prefer)
        )
        ctx.fail(label, problem)
        return
    problems = [
        ranking_problem(column, position, item, columns)
        for position, item in enumerate(prefer, start=1)
    ]
    valid = [item for item, problem in paired(prefer, problems) if problem is None]
    comparisons = iter(comparisons_of(valid))
    first = {}  # The position of the first item with each key
    for position, invalid in enumerate(problems, start=1):
        if invalid is not None:
            ctx.fail(label, invalid)
            continue
        comparison = next(comparisons)
        strategy, settings, _ = comparison
        same = first.setdefault(strategy.key(settings), position)
        if same != position:
            problem = msg.PREFER_REPEATED(column=column, position=position, first=same)
            ctx.fail(label, problem)
            continue
        if part is None or strategy.unreadable is None:
            continue
        count, sites = part.bad(comparison)
        if count:
            problem = strategy.unreadable(
                count=count,
                where=_where(sites, table_name),
                strategy=strategy.name,
                needs=strategy.needs,
                column=comparison.column,
            )
            ctx.fail(label, problem)


def _check_partitions(
    ctx: ValidationContext,
    table_name: str,
    table_config: dict,
    columns: list[str],
    *,
    facts: TableFacts | None,
    id_column: str | None,
) -> None:
    """Check each partition's rules. Skip a partition with no rows in ``facts``."""
    label = Label.TABLE(table=table_name)
    partition_by = table_config["partition_by"]
    primary_key = table_config["primary_key"]

    place = msg.PLACE_PARTITIONS(table=table_name)
    values = list(table_config["partitions"])
    if problem := values_problem(place, values, MOST_PARTITIONS, empty_allowed=False):
        ctx.fail(label, problem)
        return
    partitions_config = table_partitions(table_config)
    if facts is not None:
        _check_partition_values(ctx, table_name, partition_by, partitions_config, facts)

    for partition_value, partition_spec in partitions_config.items():
        part_label = Label.PARTITION(table=table_name, value=partition_value)
        part = None
        if facts is not None:
            part = facts.part(partition_value)
            if part is None:  # No rows to merge
                continue
        _check_columns(
            ctx,
            table_name,
            part_label,
            partition_spec["columns"],
            primary_key,
            columns=columns,
            part=part,
            id_column=id_column,
        )


def _check_partition_values(
    ctx: ValidationContext,
    table_name: str,
    partition_by: str,
    partitions_config: dict[str, Any],
    facts: TableFacts,
) -> None:
    """Check that every row of the data is in a partition that has rules."""
    label = Label.TABLE(table=table_name)
    if facts.empty:
        ctx.fail(
            label,
            msg.PARTITION_VALUES_EMPTY(
                table=table_name, count=facts.empty, column=partition_by
            ),
        )
    undeclared = facts.values - set(partitions_config.keys())  # noqa: PD011 (a set)
    if undeclared:
        ctx.fail(
            label,
            msg.PARTITIONS_UNDECLARED(
                table=table_name, count=len(undeclared), column=partition_by
            ),
        )
