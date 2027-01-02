"""Read a table's merge rules, and define the strategies that ``prefer`` names.

A table has a rule for each column, for the whole table or for each value of a partition
column. A rule is one of:

* ``prefer: [<strategy>, ...]``: keep one site's value. Rows with a value come first. A
  tie under one strategy goes to the next, and a tie under every one goes to the first
  site. Values that ``not_one_of`` lists count as empty in the
  strategies after it.
* ``same_row_as: <column>``: take the value from the same row as another column's value.
  That column must have ``prefer``.
* ``drop_after_merge: true``: leave the column out of the merged table. It is still sent
  to the merge agent. With ``prefer`` too, it still chooses the row for other columns.

Except where a function says otherwise, the rules must already be checked.
"""

from typing import TYPE_CHECKING, Any, NamedTuple, override

import pandas as pd

from . import _messages as msg
from . import _wording
from ._dates import are_dates, as_dates
from ._settings import value_texts, values_problem
from ._shared import paired

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import TypeIs

    from ._wording import Message


def merged_columns(primary_key: list[str], rules: list[dict]) -> list[str]:
    """List a merged table's columns: its primary key, then those that any part keeps.

    ``rules`` holds the column rules of every part of the table, even one with no rows.

    >>> dropped = {"a": {"drop_after_merge": True}, "b": {}}
    >>> merged_columns(["person_id"], [dropped, {"a": {}}])
    ['person_id', 'b', 'a']
    """
    columns = list(primary_key)
    for column_config in rules:
        columns += [
            name
            for name, spec in column_config.items()
            if "drop_after_merge" not in spec and name not in columns
        ]
    return columns


def table_columns(config: dict) -> list:
    """List the columns that a table's merge rules name, in order.

    A site packs exactly these columns, with a person key in place of the id. pprl hash
    leaves out any others in the site's export.

    >>> table_columns({"primary_key": ["person_id"], "columns": {"score": {}}})
    ['person_id', 'score']
    """
    columns = list(config["primary_key"])
    for rules in column_rules(config):
        columns += [c for c in rules if c not in columns]
    return columns


def table_partitions(config: dict) -> dict[str, Any]:
    """Return a table's ``partitions``, keyed by each value as text.

    YAML reads a key such as ``1`` or ``2024-01-01`` as a number or a date, but every
    value in the data is text. The rules can be unchecked. Return {} if ``partitions``
    is not a dict.

    >>> table_partitions({"partitions": {1: {}, "b": {}}})
    {'1': {}, 'b': {}}
    """
    partitions = config.get("partitions")
    if not isinstance(partitions, dict):
        return {}
    return dict(paired(value_texts(partitions), partitions.values()))


def column_rules(config: dict) -> list:
    """List a table's column rules: the table's, then each partition's, in order.

    The rules can be unchecked. An entry is {} where there are none.

    >>> column_rules({"columns": {"a": {}}, "partitions": {"p": {}}})
    [{'a': {}}, {}]
    """

    def block(settings: dict) -> dict:
        rules = settings.get("columns") if isinstance(settings, dict) else None
        return rules if isinstance(rules, dict) else {}

    partitions = config.get("partitions")
    partitions = partitions.values() if isinstance(partitions, dict) else []
    return [block(config), *map(block, partitions)]


def has_value(series: pd.Series) -> pd.Series:
    """Return which values are present, meaning not missing and not empty."""
    return series.notna() & (series != "")


_ONE_COLUMN = ("column",)  # The settings of a strategy that takes only a column
_LISTED_VALUES = ("column", "values")  # Of one that takes {<column>: [<value>, ...]}
MOST_SCALE = 100
MOST_PREFERRED = 100  # Values in a one_of or not_one_of


class Strategy:
    """A ``prefer`` strategy.

    ``unreadable`` is the message for values that it cannot compare. ``needs`` describes
    the values that it needs, unless its settings list them.
    """

    name: str
    settings: tuple[str, ...] = _ONE_COLUMN
    unreadable: Message | None = None
    needs: str | None = None

    def written(self, settings: dict) -> str | dict:
        """Write the strategy as a ``prefer`` item, with listed values as text.

        This is the opposite of ``strategy_of``.
        """
        if self.settings == _ONE_COLUMN:
            return {self.name: settings["column"]}
        return {self.name: settings}

    def key(self, settings: dict) -> tuple:
        """Return a key that is the same for items that rank every row the same way."""
        return self.name, settings.get("column")

    def problem(
        self,
        settings: dict,  # noqa: ARG002 (subclasses use it)
        column: str,  # noqa: ARG002 (as above)
    ) -> str | None:
        """Describe what is wrong with ``settings``, or return None if nothing is.

        The settings have the expected names, in the rule for ``column``.
        """
        return

    def skipped_after(
        self,
        settings: dict,  # noqa: ARG002 (subclasses use it)
    ) -> list[str]:
        """List the values that later strategies on the same column skip."""
        return []

    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        """Return how each of ``values`` ranks. Empty values are missing ones here."""
        raise NotImplementedError

    def comparable(self, values: pd.Series, settings: dict) -> pd.Series:
        """Return which ``values`` the strategy can compare. Empty ones are missing."""
        raise NotImplementedError


# The largest number that highest and lowest compare, above or below zero. A float holds
# every whole number up to this exactly, so no two of them tie.
LARGEST_NUMBER = 10 * 10**12


def _as_numbers(values: pd.Series) -> pd.Series:
    """Convert numbers to floats, and everything else to NaN.

    A number with spaces around it is not a number, as for an id or a date, although
    pandas would read it.

    Without ``errors="coerce"``, pandas returns some columns of very large whole numbers
    as text, and raises an error for very long ones.
    """
    text = values.astype(str)
    padded = text != text.str.strip()
    return pd.to_numeric(values.mask(padded), errors="coerce").astype(float)


class _Highest(Strategy):
    """``highest: <column>``: keep the largest number."""

    name = "highest"
    unreadable = msg.VALUES_NOT_NUMBERS
    needs = msg.NEEDS_NUMBER(most=f"{LARGEST_NUMBER:,}")

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        return _as_numbers(values)

    @override
    def comparable(self, values: pd.Series, settings: dict) -> pd.Series:
        return _as_numbers(values).abs() <= LARGEST_NUMBER


class _Lowest(_Highest):
    """``lowest: <column>``: keep the smallest number. No number still loses."""

    name = "lowest"

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        return -_as_numbers(values)


class _Latest(Strategy):
    """``latest: <column>``: keep the latest date."""

    name = "latest"
    unreadable = msg.VALUES_NOT_DATES
    needs = msg.NEEDS_DATE

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        return as_dates(values)

    @override
    def comparable(self, values: pd.Series, settings: dict) -> pd.Series:
        return are_dates(values)


class _Earliest(_Latest):
    """``earliest: <column>``: keep the earliest date. No date still loses."""

    name = "earliest"

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        dates = as_dates(values)
        return -(dates - dates.min())


class _TopOrdinal(Strategy):
    """``top_ordinal: {column: <column>, scale: [<value>, ...]}``.

    Keep the highest value on the scale, which lists the lowest first.
    """

    name = "top_ordinal"
    settings = ("column", "scale")
    unreadable = msg.VALUES_NOT_IN_SCALE

    @override
    def problem(self, settings: dict, column: str) -> str | None:
        scale = settings["scale"]
        if not isinstance(scale, list) or not scale:
            return msg.SCALE_MISSING(column=column)
        place = msg.PLACE_SCALE(column=column)
        return values_problem(place, scale, MOST_SCALE, empty_allowed=False)

    @override
    def key(self, settings: dict) -> tuple:
        return *super().key(settings), tuple(scale_of(settings))

    @override
    def written(self, settings: dict) -> dict:
        return {self.name: settings | {"scale": scale_of(settings)}}

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        ranks = {value: place for place, value in enumerate(scale_of(settings))}
        return values.map(ranks)

    @override
    def comparable(self, values: pd.Series, settings: dict) -> pd.Series:
        return values.isin(scale_of(settings))


class _OneOf(Strategy):
    """``one_of: {<column>: [<value>, ...]}``.

    Keep a listed value over any other, and any other over an empty value.
    """

    name = "one_of"
    settings = _LISTED_VALUES

    @override
    def problem(self, settings: dict, column: str) -> str | None:
        place = msg.PLACE_STRATEGY(strategy=self.name, column=column)
        return values_problem(
            place, settings["values"], MOST_PREFERRED, empty_allowed=False
        )

    @override
    def key(self, settings: dict) -> tuple:
        return *super().key(settings), frozenset(value_texts(settings["values"]))

    @override
    def written(self, settings: dict) -> dict:
        return {self.name: {settings["column"]: value_texts(settings["values"])}}

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        listed = values.isin(value_texts(settings["values"]))
        return listed.astype(float).where(values.notna())


class _NotOneOf(_OneOf):
    """``not_one_of: {<column>: [<value>, ...]}``.

    Keep any other value over a listed one, and a listed one over an empty value.
    """

    name = "not_one_of"

    @override
    def skipped_after(self, settings: dict) -> list[str]:
        return value_texts(settings["values"])

    @override
    def ranked(self, values: pd.Series, settings: dict) -> pd.Series:
        return -super().ranked(values, settings)


STRATEGIES = {
    strategy.name: strategy
    for strategy in (
        _Highest(),
        _Lowest(),
        _Latest(),
        _Earliest(),
        _TopOrdinal(),
        _OneOf(),
        _NotOneOf(),
    )
}


def scale_of(settings: dict) -> list[str]:
    """Return a top_ordinal's scale as text, which is how every value is read."""
    return value_texts(settings["scale"])


def strategy_of(item: dict) -> tuple[Strategy, dict]:
    """Return the strategy that a ``prefer`` item names, and its settings by name.

    >>> strategy, settings = strategy_of({"highest": "score"})
    >>> strategy.name, settings
    ('highest', {'column': 'score'})
    """
    ((name, settings),) = item.items()
    strategy = STRATEGIES[name]
    if strategy.settings == _ONE_COLUMN:
        settings = {"column": settings}
    elif strategy.settings == _LISTED_VALUES:
        ((column, values),) = settings.items()
        settings = {"column": column, "values": values}
    return strategy, settings


class Comparison(NamedTuple):
    """A ``prefer`` item, and the values of its column that it skips."""

    strategy: Strategy
    settings: dict
    skip: tuple[str, ...] = ()

    @property
    def column(self) -> str:
        """The column that it compares."""
        return self.settings["column"]

    def _usable(self, values: pd.Series) -> pd.Series:
        """Return which ``values`` it compares: neither empty nor skipped."""
        return has_value(values) & ~values.isin(self.skip)

    def ranks(self, rows: pd.DataFrame) -> pd.Series:
        """Rank each of ``rows``. A higher rank wins.

        An empty or skipped value has no rank, so any other value wins. For example, a
        row without a date counts as older than any dated row.
        """
        values = rows[self.column]
        return self.strategy.ranked(values.where(self._usable(values)), self.settings)

    def bad(self, values: pd.Series) -> pd.Series:
        """Return which ``values`` it cannot compare, except empty or skipped ones."""
        usable = self._usable(values)
        return usable & ~self.strategy.comparable(values.where(usable), self.settings)


def comparisons_of(prefer: Iterable[dict]) -> list[Comparison]:
    """Return the comparison that each item of a ``prefer`` makes, in order.

    >>> first = {"not_one_of": {"score": [999]}}
    >>> prefer = [first, {"lowest": "score"}, {"latest": "day"}]
    >>> [comparison.skip for comparison in comparisons_of(prefer)]
    [(), ('999',), ()]
    """
    skipped: dict[str, tuple[str, ...]] = {}
    comparisons = []
    for strategy, settings in map(strategy_of, prefer):
        column = settings["column"]
        skip = skipped.get(column, ())
        comparisons.append(Comparison(strategy, settings, skip))
        listed = strategy.skipped_after(settings)
        skipped[column] = tuple(dict.fromkeys([*skip, *listed]))
    return comparisons


def rules_as_text(config: dict) -> dict:
    """Return a table's settings with each value of a scale or partition as text.

    So a bundle can hold them. It cannot hold a date.

    >>> rules_as_text({"partition_by": "year", "partitions": {2024: {"columns": {
    ...     "a": {"prefer": [{"top_ordinal": {"column": "a", "scale": [0, 1]}}]},
    ... }}}})["partitions"]
    {'2024': {'columns': {'a': {'prefer': [{'top_ordinal': \
{'column': 'a', 'scale': ['0', '1']}}]}}}}
    """

    def rule(spec: dict) -> dict:
        if "prefer" not in spec:
            return spec
        items = [strategy_of(item) for item in spec["prefer"]]
        prefer = [strategy.written(settings) for strategy, settings in items]
        return spec | {"prefer": prefer}

    def block(settings: dict) -> dict:
        columns = {column: rule(spec) for column, spec in settings["columns"].items()}
        return settings | {"columns": columns}

    if "columns" in config:
        return block(config)
    partitions = table_partitions(config)
    return config | {"partitions": {v: block(part) for v, part in partitions.items()}}


def ranking_problem(
    column: str, position: int, item: object, columns: list[str]
) -> str | None:
    """Describe what is wrong with an item of a ``prefer``, or return None.

    The item is at ``position`` in the ``prefer`` of ``column``. It can compare any of
    ``columns``.
    """
    if isinstance(item, dict) and len(item) == 1:
        ((name, settings),) = item.items()
    elif isinstance(item, str):
        name, settings = item, None
    else:
        return msg.PREFER_ITEM(column=column, position=position)
    strategy = STRATEGIES.get(name)
    if strategy is None:
        return msg.STRATEGY_UNKNOWN(
            column=column,
            strategy=_wording.shown(name),
            strategies=_wording.listed(STRATEGIES),
        )
    return _settings_problem(column, strategy, settings, columns)


def _lists_values(settings: object) -> TypeIs[dict]:
    """Tell whether ``settings`` gives one column a list with something in it."""
    if not isinstance(settings, dict) or len(settings) != 1:
        return False
    ((column, values),) = settings.items()
    return isinstance(column, str) and isinstance(values, list) and bool(values)


def _settings_problem(
    column: str, strategy: Strategy, settings: object, columns: list[str]
) -> str | None:
    """Describe what is wrong with a ``strategy``'s settings, as an item gives them."""
    name = strategy.name
    if strategy.settings == _ONE_COLUMN:
        if not isinstance(settings, str):
            return msg.STRATEGY_COLUMN(column=column, strategy=name)
        settings = {"column": settings}
    elif strategy.settings == _LISTED_VALUES:
        if not _lists_values(settings):
            return msg.STRATEGY_VALUES(column=column, strategy=name)
        _, settings = strategy_of({name: settings})
    if not isinstance(settings, dict) or set(settings) != set(strategy.settings):
        return msg.STRATEGY_SETTINGS(
            column=column, strategy=name, settings=_wording.listed(strategy.settings)
        )
    compared = settings["column"]
    if compared not in columns:
        return msg.STRATEGY_COLUMN_NOT_IN_DATA(
            column=column, strategy=name, compared=_wording.shown(compared)
        )
    return strategy.problem(settings, column)
