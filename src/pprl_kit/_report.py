"""Write the final report with ``pprl report``, from the receipts the coordinator saved.

At the end of a project, every other participant sends the coordinator their one
receipt. ``pprl report`` reads the data line of each run in those receipts and in the
coordinator's own log, and nothing else in them. The report holds counts and times, for
readers inside and outside the organization. It holds no identifier, hash or supplied
text: its names come from pprl, project.yml and the data lines, which hold none.

A participant's one receipt has the counts of every role that they hold. If the
coordinator is also a site's participant, those counts are in the coordinator's log.

Every count is exact, however small. The report says so, because the rules for some data
limit who can see a small count.

A missing receipt never stops the report. Each section that needs it says so. If another
participant logged the same count, the report shows that count, marked ‡.

The report lists a receipt, and does not use it, if it comes from any of these:

- another project
- another build of pprl
- a workspace whose bundle is not from the coordinator's last ``pprl bundles``
- a workspace with a key that is not in the public key file that the coordinator saved

A failed run of another build does not count, because pprl refuses to work in a
workspace that another build made, and logs that it refused.
"""

import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from string import Template
from typing import TYPE_CHECKING

from . import _builds, _encoding, _facts, _quality
from . import _messages as msg
from ._checks import ValidationContext
from ._diagram import lane_label
from ._files import FILES, REPORT, receipt_owner
from ._histogram import histogram_svg
from ._io import display_name, for_writing, read_text
from ._log import logged_runs
from ._messages import Label
from ._people import Person, invited, read_people, sites_of
from ._pprl_file import PprlFileError, read
from ._process import MERGED_DATASET
from ._progress import add_work, advance, finish_progress
from ._project import fixed_project
from ._rules import rendered
from ._shared import (
    KEY_ROLES,
    Build,
    Role,
    is_other_build,
    is_packages,
    now,
    paired,
    running_build,
)
from ._typst import TEMPLATES, literal, pdf
from ._ui import ok_user
from ._wording import listed, listed_and, utc_offset

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from ._workspace import Marker

# This takes a participant's place in the names of the report's own totals. No
# participant can have it, because a name has no parentheses.
_OWN = "(report)"
# The keys of pprl destroy's data line that name the workspace it destroyed.
_RECORD = ("project", "bundle_set", "key_fingerprints")
# A year, in seconds. A data line that gives more is damaged.
_LONGEST_RUN = 365 * 24 * 60 * 60


@dataclass
class _Runs:
    """What one participant's receipts, or the coordinator's log, hold.

    ``ran``, ``took`` and ``finished`` are for the last successful run of each command.
    They hold its data line, how many seconds it took, and when it ended, by the clock
    of the participant's computer. A time is None if the data line does not give a
    possible one.

    ``owners`` holds the participant that each data line names. ``records`` holds the
    projects and bundle sets that the data lines of pprl destroy name. ``fingerprints``
    holds the fingerprints of each role's key from any data line, because a command can
    delete a key before pprl destroy.

    ``other_builds`` holds the build of each successful run of another build of pprl.
    Nothing else is read from another build's runs.
    """

    ran: dict[str, dict] = field(default_factory=dict)
    took: dict[str, float | None] = field(default_factory=dict)
    finished: dict[str, datetime | None] = field(default_factory=dict)
    destroyed: datetime | None = None
    owners: set = field(default_factory=set)
    records: dict[str, set] = field(default_factory=dict)
    fingerprints: dict[str, set] = field(default_factory=dict)
    other_builds: list[Build] = field(default_factory=list)


def _moment(value: object) -> datetime | None:
    """Read when a run started, or return None if that is not possible."""
    try:
        moment = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    return _after(moment, 0) if moment and moment.utcoffset() is not None else None


def _after(moment: datetime, seconds: float) -> datetime | None:
    """Return the local time ``seconds`` after ``moment``.

    Return None if this computer cannot show that date.
    """
    try:
        return (moment + timedelta(seconds=seconds)).astimezone()
    except OverflowError, ValueError, OSError:  # Which one depends on the system
        return None


def _duration(value: object) -> float | None:
    """Read how many seconds a run took, or return None if that is not possible."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value if 0 <= value <= _LONGEST_RUN else None  # NaN is neither


def _read_runs(texts: Iterable[str]) -> _Runs:
    """Read what a participant's receipts, or the coordinator's log, hold."""
    runs = _Runs()
    for text in texts:
        for run in logged_runs(text):
            facts = _facts.read(run.lines)
            if facts is None:
                continue
            build = _build_of(facts)
            if is_other_build(build):
                if facts.get("exit_code") == 0:
                    runs.other_builds.append(build)
                continue
            _read_run(runs, facts)
    return runs


def _build_of(facts: dict) -> Build:
    """Return the build that a run's data line ``facts`` names.

    The report shows the packages, so there are none if the line does not give them in
    the form that pprl writes.
    """
    packages = facts.get("packages")
    return Build(
        release=str(facts.get("release")),
        code=str(facts.get("code")),
        packages=packages if is_packages(packages) else {},
    )


def _other_build(owner: str, builds: list[Build]) -> str:
    """Say that other ``builds`` wrote ``owner``'s receipt, and with which packages."""
    compared = [_builds.other_packages(build) for build in builds if build.packages]
    theirs = dict.fromkeys(
        msg.versions({n: v}) for t, _ in compared for n, v in t.items()
    )
    ours = {name: found for _, own in compared for name, found in own.items()}
    if not ours:
        return msg.REPORT_UNUSED["other build"](owner=owner)
    return msg.REPORT_UNUSED["other packages"](
        owner=owner, theirs=listed(theirs), ours=msg.versions(ours)
    )


def _read_run(runs: _Runs, facts: dict) -> None:
    """Add what one run's data line ``facts`` says to ``runs``."""
    runs.owners.add(facts.get("participant"))
    started = _moment(facts.get("started"))
    command = facts.get("command")
    if command == "destroy":
        for key in ("project", "bundle_set"):
            if facts.get(key) is not None:
                runs.records.setdefault(key, set()).add(facts[key])
    keys = facts.get("key_fingerprints")
    for held, code in (keys if isinstance(keys, dict) else {}).items():
        if code is not None:
            runs.fingerprints.setdefault(held, set()).add(code)
    if facts.get("exit_code") != 0 or not command or facts.get("checked"):
        return  # A check of the exports, before the bundle, is not hashing.
    if command == "destroy":
        if started and (runs.destroyed is None or started > runs.destroyed):
            runs.destroyed = started
        return
    runs.ran[command] = facts
    took = _duration(facts.get("seconds"))
    runs.took[command] = took
    runs.finished[command] = (
        None if started is None or took is None else _after(started, took)
    )


@dataclass
class _Received:
    """The participants whose receipts the report uses, and those it does not."""

    used: dict[str, _Runs]
    not_received: list[str]
    unused: list[str]


def _other_keys(runs: _Runs, saved: dict[str, str | None]) -> bool:
    """Tell whether a receipt's keys are not those saved for its participant.

    ``saved`` gives the fingerprint of the key of each role that the participant holds,
    or None if it could not be read. A key of another role is never theirs.
    """
    return any(
        held not in saved or (saved[held] is not None and found != {saved[held]})
        for held, found in runs.fingerprints.items()
    )


def _receipts(
    folder: Path, owners: list[str], saved: _Saved, project: str
) -> _Received:
    """Read the receipts saved in ``folder``, for the participants in ``owners``.

    A bundle set or a key that is not known does not set a receipt aside.
    """
    texts: dict[str, list[str]] = {}
    for path in sorted(folder.iterdir()):
        owner = receipt_owner(path.name)
        if owner is not None and path.is_file():
            texts.setdefault(owner, []).append(read_text(path, errors="replace"))
    used, unused = {}, []
    for owner, received in texts.items():
        runs = _read_runs(received)
        expected = {"project": project, "bundle_set": saved.bundle_set}
        differs = any(
            value is not None and runs.records.get(key, {value}) != {value}
            for key, value in expected.items()
        )
        if runs.other_builds:
            unused.append(_other_build(owner, runs.other_builds))
        elif owner not in owners or runs.owners - {owner} or differs:
            unused.append(msg.REPORT_UNUSED["other project"](owner=owner))
        elif _other_keys(runs, saved.fingerprints.get(owner, {})):
            unused.append(msg.REPORT_UNUSED["other workspace"](owner=owner))
        else:
            used[owner] = runs
    not_received = [owner for owner in owners if owner not in texts]
    return _Received(used, not_received, unused)


def _known(participants: dict[str, _Runs]) -> dict[str, dict]:
    """Merge each participant's data lines into one dict."""
    return {
        owner: {
            key: value for facts in runs.ran.values() for key, value in facts.items()
        }
        for owner, runs in participants.items()
    }


def _filled(counts: dict, known: dict[str, dict], missing: list[str]) -> set:
    """Fill in the counts of the sites in ``missing`` that another participant logged.

    Return the names of the counts filled in.
    """
    via = set()
    for name, other in _facts.equal_counts(known):
        if name[0] in missing and other in counts:
            counts[name] = counts[other]
            via.add(name)
    return via


def _code(text: str) -> str:
    """Write a name from pprl or project.yml as code."""
    return f"code({literal(text)})"


def _number(value: int) -> str:
    return literal(f"{value:,}")


class _Cells:
    """Write each count as a cell. ``via`` names those from another receipt."""

    _counts: dict[tuple, int]
    _via: set[tuple]

    def __init__(self, counts: dict, via: set) -> None:
        self._counts, self._via = counts, via

    def add(self, name: tuple, parts: list[tuple]) -> tuple:
        """Count the sum of ``parts``, if all are known, as ``name``."""
        if all(part in self._counts for part in parts):
            self._counts[name] = sum(self._counts[part] for part in parts)
            if self._via.intersection(parts):
                self._via.add(name)
        return name

    def value(self, name: tuple) -> int | None:
        """Return the count ``name``, or None if it was not received."""
        return self._counts.get(name)

    def count(self, name: tuple) -> str:
        """Write the count ``name``."""
        value = self.value(name)
        if value is None:
            return "missing"
        cell = _number(value)
        return f"via({cell})" if name in self._via else cell

    def _ratio(self, part: tuple, whole: tuple) -> float | None:
        """Return ``part`` as a share of ``whole``, or None if there is none."""
        value, total = self.value(part), self.value(whole)
        return value / total if value is not None and total else None

    def share(self, part: tuple, whole: tuple) -> str:
        """Write ``part`` as a share of ``whole``, or nothing if it has none."""
        ratio = self._ratio(part, whole)
        return '""' if ratio is None else literal(f"{ratio:.1%}")

    def above(self, part: tuple, limit: float, whole: tuple) -> bool:
        """Tell whether ``part`` is above ``limit`` as a share of ``whole``."""
        ratio = self._ratio(part, whole)
        return ratio is not None and ratio > limit


def _table(columns: str, header: list[str], rows: list[list[str]], **extra: str) -> str:
    """Write a Typst table of cells that are already written as Typst code."""
    lines = ["#table(", f"  columns: {columns},"]
    lines += [f"  {key}: {value}," for key, value in extra.items()]
    lines.append(f"  table.header({', '.join(header)}),")
    lines += ["  " + ", ".join(row) + "," for row in rows]
    lines.append(")")
    return "\n".join(lines)


def _heading(name: str) -> str:
    """Write the heading ``name`` of a table's column."""
    return f"[{msg.REPORT_HEADINGS[name]}]"


def _headings(*names: str) -> list[str]:
    """Write the headings ``names`` of a table's columns."""
    return [_heading(name) for name in names]


def _fine(body: str) -> str:
    return f"#fine[{body}]"


def _text(text: str) -> str:
    """Write text for markup, as a Typst string placed in it."""
    return f"#{literal(text)}"


@dataclass
class _Data:
    """What the report is made from.

    ``known`` holds each participant's data lines, merged into one dict. ``coordinator``
    is what the coordinator's log holds.
    """

    project: dict
    people: list[Person]
    known: dict[str, dict]
    received: _Received
    coordinator: _Runs

    @property
    def sites(self) -> list[str]:
        """List the sites, in the order of project.yml."""
        return sites_of(self.people)

    @property
    def merging(self) -> bool:
        """Tell whether the project merges the sites' tables."""
        return self.project["output"] == MERGED_DATASET

    def holder(self, role: str) -> str:
        """Name the participant who holds ``role``, which is not a site's."""
        [found] = [p.owner for p in self.people if role in p.roles]
        return found

    def of(self, role: str) -> dict:
        """Return the data lines of the participant who holds ``role``, merged."""
        return self.known.get(self.holder(role), {})

    def label(self, owner: str) -> str:
        """Label the participant ``owner``, as the diagram labels their lane."""
        [person] = [p for p in self.people if p.owner == owner]
        return lane_label(person.held, person.site)

    def others(self) -> list[str]:
        """Name every participant but the coordinator, in the order of the guides."""
        return [p.owner for p in invited(self.people)]

    def ran_by(self) -> dict[str, _Runs]:
        """Return each participant's runs that are known, the coordinator's first."""
        return {self.holder(Role.COORDINATOR): self.coordinator, **self.received.used}


def _kept(data: _Data, cells: _Cells) -> str:
    tables = list(data.project.get("tables") or {})
    rules = {t: (data.project["tables"][t] or {}).get("keep") or [] for t in tables}
    most = max((len(r) for r in rules.values()), default=0)
    header = _headings("table", "site", "rows_read", "kept")
    header += [
        f"[{msg.REPORT_LEFT_OUT(n=n + 1) if n else msg.REPORT_LEFT_OUT_FIRST}]"
        for n in range(most)
    ]
    rows = []
    for table in tables:
        for i, site in enumerate(data.sites):
            name = (site, "select", table)
            row = [literal(table) if i == 0 else "[]", literal(site)]
            row += [cells.count((*name, "rows")), cells.count((*name, "kept"))]
            row += [
                cells.count((*name, "left_out", n)) if n < len(rules[table]) else "[]"
                for n in range(most)
            ]
            rows.append(row)
    described = [
        msg.REPORT_RULE(
            table=_text(table),
            n=n,
            rule=rendered(rule, _markup_code, ", ".join),
        )
        for table in tables
        for n, rule in enumerate(rules[table], 1)
    ]
    parts = [
        msg.REPORT_NOTES["kept"],
        _table(
            f"(auto, auto, {', '.join(['1fr'] * (2 + most))})",
            header,
            rows,
            align="(x, _) => if x <= 1 { left } else { right }",
        ),
    ]
    if described:
        parts.append(_fine(msg.REPORT_RULES(rules="; ".join(described))))
    parts.append(
        _table(
            "(auto, 1fr)",
            _headings("site", "cohort"),
            [[literal(s), cells.count((s, "cohort"))] for s in data.sites],
        )
    )
    return "\n\n".join(parts)


def _markup_code(text: object) -> str:
    """Write a column, table or value for markup, as code."""
    return f"#{_code(str(text))}"


def _patients(data: _Data, cells: _Cells) -> str:
    reasons = msg.REPORT_NOT_HASHED
    rows = []
    for site in data.sites:
        names = [(site, "not_hashed", reason) for reason in reasons]
        not_hashed = cells.add((_OWN, "not_hashed", site), names)
        rows.append(
            [
                literal(site),
                cells.count((site, "cohort")),
                cells.count((site, "kept")),
                cells.count(not_hashed),
                cells.share(not_hashed, (site, "cohort")),
                *(cells.count(name) for name in names),
            ]
        )
    header = _headings("site", "patients", "to_hash", "not_hashed", "share")
    return _table(
        "(auto, 1fr, 1fr, 1fr, auto, 1fr, 1fr, 1fr)",
        [*header, *(f"[{reason}]" for reason in reasons.values())],
        rows,
    )


def _records(data: _Data, cells: _Cells) -> tuple:
    """Add up the records that every site hashed."""
    return cells.add((_OWN, "records"), [(s, "records") for s in data.sites])


def _hash(data: _Data, cells: _Cells) -> str:
    rows = [[literal(s), cells.count((s, "records"))] for s in data.sites]
    rows.append(
        [
            literal(msg.REPORT_TOTAL),
            cells.count(_records(data, cells)),
        ]
    )
    return _table("(auto, 1fr)", _headings("site", "records"), rows)


def _same_secret(pair: _facts.SitePair) -> str:
    if pair["bit_correlation"] is None:
        return literal(msg.REPORT_SECRET["unchecked"])
    if _encoding.same_secret(pair["bit_correlation"]):
        return literal(msg.REPORT_SECRET["same"])
    return f"flag({literal(msg.REPORT_SECRET['other'])})"


def _flagged(cell: str, *, outside: bool) -> str:
    return f"flag({cell})" if outside else cell


def _link(data: _Data, cells: _Cells) -> str:
    linkage: _facts.Linkage | None = data.of(Role.LINK).get("linkage")
    if linkage is None:
        return _not_received(data, Role.LINK)
    summary = (data.holder(Role.LINK), "linkage")
    rows = []
    for n, pair in enumerate(linkage["pairs"]):
        name = (*summary, "pairs", n)
        sites = pair["sites"]
        smaller = min(sites, key=lambda s: pair["records"][s])
        linked = (*name, "linked")
        records = (*name, "records", smaller)
        share = cells.share(linked, records)
        most = cells.above(linked, _quality.MOST_LINKED, records) or bool(
            cells.value(linked) == 0 and cells.value(records)
        )
        weak, pairs = (*name, "weak"), (*name, "linked_pairs")
        mostly_weak = cells.above(weak, _quality.MOSTLY_WEAK, pairs)
        false = (*name, "false", "estimate")
        if pair["false"]["estimate"] is None:
            false_cell = f"flag({literal(msg.REPORT_MOSTLY_FALSE_PAIRS)})"
        else:
            false_cell = _flagged(
                cells.count(false),
                outside=cells.above(false, _quality.MANY_FALSE, pairs),
            )
        rows.append(
            [
                literal(", ".join(sites)),
                _flagged(cells.count(linked), outside=most),
                _flagged(share, outside=most),
                _flagged(cells.count(weak), outside=mostly_weak),
                _flagged(cells.share(weak, pairs), outside=mostly_weak),
                cells.count(
                    cells.add(
                        (_OWN, "near", n),
                        [(*name, "near", site, "estimate") for site in sites],
                    )
                ),
                false_cell,
                _same_secret(pair),
            ]
        )
    threshold = float(linkage["threshold"])
    low, high = (float(edge) for edge in linkage["review_band"])
    parts = [
        msg.REPORT_LINKED(threshold=threshold),
        _table(
            "(auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, auto)",
            _headings(
                "sites",
                "linked",
                "smaller_share",
                "weak",
                "share",
                "near",
                "false",
                "same_secret",
            ),
            rows,
        ),
        _fine(
            msg.REPORT_LINK_LIMITS(
                most=_quality.MOST_LINKED,
                threshold=threshold,
                low=low,
                high=high,
                weak=_quality.MOSTLY_WEAK,
                false=_quality.MANY_FALSE,
                same=_encoding.SAME_SECRET,
            )
        ),
    ]
    by_sites = list(linkage["groups_by_sites"])
    groups = [(*summary, "groups_by_sites", k) for k in by_sites]
    found = cells.add((_OWN, "found"), groups)
    rows = [
        [
            literal(msg.REPORT_AT_SITES(count=int(k))),
            cells.count(group),
            cells.share(group, found),
        ]
        for k, group in paired(by_sites, groups)
    ]
    rows.append([literal(msg.REPORT_TOTAL), cells.count(found), "[]"])
    parts.append(
        _table("(auto, 1fr, 1fr)", _headings("found_at", "patients", "share"), rows)
    )
    rare = (*summary, "rare_combinations")
    parts.append(
        _fine(
            msg.REPORT_RARE_COMBINATIONS(
                limit=_quality.SMALL,
                combinations=f"#{cells.count((*rare, 'combinations'))}",
                groups=f"#{cells.count((*rare, 'groups'))}",
            )
        )
    )
    parts.append(
        "#block(breakable: false)[\n"
        f"*{msg.REPORT_BEST_SCORES}* "
        f"{msg.REPORT_BEST_SCORES_NOTE(threshold=threshold, low=low, high=high)}\n\n"
        f"#histogram({literal(histogram_svg(linkage))})\n]"
    )
    return "\n\n".join(parts)


def _pack(data: _Data, cells: _Cells) -> str:
    tables = list(data.project.get("tables") or {})
    rows = []
    for table in tables:
        for i, site in enumerate(data.sites):
            name = (site, "packed", table)
            rows.append(
                [
                    literal(table) if i == 0 else "[]",
                    literal(site),
                    cells.count((*name, "with_rows")),
                    cells.count((*name, "without_rows")),
                ]
            )
    return "\n\n".join(
        [
            msg.REPORT_NOTES["pack"],
            _table(
                "(auto, auto, 1fr, 1fr)",
                _headings("table", "site", "with_rows", "without_rows"),
                rows,
                align="(x, _) => if x <= 1 { left } else { right }",
            ),
        ]
    )


def _decided(decided: list) -> str:
    """Write what decided a column's conflicts."""
    return ", ".join(
        f"{strategy}: {column}" if column else str(strategy)
        for strategy, column, _ in decided
    )


def _merge(data: _Data, cells: _Cells) -> str:
    merged = data.of(Role.MERGE).get("merge")
    if merged is None:
        return _not_received(data, Role.MERGE)
    rows, conflicts = [], []
    for table, parts in merged.items():
        for n, part in enumerate(parts):
            name = (data.holder(Role.MERGE), "merge", table, n)
            partition = part["partition"]
            rows.append(
                [
                    literal(table) if n == 0 else "[]",
                    literal(msg.REPORT_WHOLE_TABLE if partition is None else partition),
                    *(cells.count((*name, "rows_by_site", s)) for s in data.sites),
                    cells.count((*name, "rows_out")),
                    cells.count((*name, "people")),
                ]
            )
            for column, counted in part["columns"].items():
                if counted["conflicts"]:
                    conflicts.append(
                        [
                            literal(table),
                            literal(
                                msg.REPORT_WHOLE_TABLE
                                if partition is None
                                else partition
                            ),
                            _code(column),
                            cells.count((*name, "columns", column, "conflicts")),
                            _code(_decided(counted["decided"]))
                            if counted["decided"]
                            else "[]",
                        ]
                    )
    found = [
        _table(
            f"(auto, auto, {', '.join(['1fr'] * (len(data.sites) + 2))})",
            [
                *_headings("table", "part"),
                *(f"[{msg.REPORT_ROWS_OF_SITE(site=_text(s))}]" for s in data.sites),
                *_headings("rows_merged", "patients"),
            ],
            rows,
            align="(x, _) => if x <= 1 { left } else { right }",
        )
    ]
    if conflicts:
        found.append(
            _table(
                "(auto, auto, auto, 1fr, auto)",
                _headings("table", "part", "column", "differed", "decided"),
                conflicts,
                align="(x, _) => if x == 3 { right } else { left }",
            )
        )
    else:
        found.append(msg.REPORT_NOTES["no_conflicts"])
    return "\n\n".join(found)


def _merged(data: _Data, cells: _Cells) -> str:
    merge = data.of(Role.MERGE)
    parts = []
    if "people_by_sites" in merge:
        holder = data.holder(Role.MERGE)
        names = [(holder, "people_by_sites", k) for k in merge["people_by_sites"]]
        people = cells.add((_OWN, "people"), names)
        rows = [
            [
                literal(msg.REPORT_AT_SITES(count=int(name[-1]))),
                cells.count(name),
                cells.share(name, people),
            ]
            for name in names
        ]
        rows.append([literal(msg.REPORT_TOTAL), cells.count(people), "[]"])
        parts.append(
            _table(
                "(auto, 1fr, 1fr)", _headings("rows_from", "patients", "share"), rows
            )
        )
        parts.append(_fine(msg.REPORT_NOTES["merged"]))
    else:
        parts.append(_not_received(data, Role.MERGE))
    tables = data.of(Role.RECIPIENT).get("tables")
    if tables is None:
        parts.append(_not_received(data, Role.RECIPIENT))
    else:
        parts.append(
            _table(
                "(auto, 1fr)",
                _headings("table", "rows_unpacked"),
                [
                    [
                        literal(t),
                        cells.count((data.holder(Role.RECIPIENT), "tables", t)),
                    ]
                    for t in tables
                ],
            )
        )
    return "\n\n".join(parts)


def _not_received(data: _Data, role: str) -> str:
    """Say that the receipt of the participant who holds ``role`` was not received."""
    owner = _text(data.label(data.holder(role)))
    return f"#missing: {msg.REPORT_NO_RECEIPT(owner=owner)}"


def _took(seconds: float | None) -> str:
    """Write how long a run took, if known."""
    if seconds is None:
        return ""
    whole = round(seconds)
    if whole < 60:  # noqa: PLR2004 (a minute)
        return msg.REPORT_SECONDS(seconds=whole)
    return msg.REPORT_MINUTES(minutes=whole // 60, seconds=whole % 60)


def _at(moment: datetime | None) -> str:
    """Write ``moment`` in the coordinator's computer's local time, if known."""
    return moment.astimezone().strftime("%Y-%m-%d %H:%M") if moment else ""


def _zone(data: _Data, generated: datetime) -> str:
    """List the offsets from UTC of the timeline's times, in local time.

    If daylight saving time starts or ends during the project, there are two. If the
    timeline has no times, use ``generated``.
    """
    participants = list(data.ran_by().values())
    moments = [m for runs in participants for m in runs.finished.values() if m]
    moments += [runs.destroyed for runs in participants if runs.destroyed]
    local = [m.astimezone() for m in moments] or [generated]
    return listed_and(sorted({utc_offset(m) for m in local}))


def _timeline(data: _Data) -> str:
    participants = data.ran_by()
    coordinator = [data.holder(Role.COORDINATOR)]
    sites = [p.owner for p in data.people if p.site]
    steps = [
        ("invite", coordinator),
        ("bundles", coordinator),
        ("hash", sites),
        ("link", [data.holder(Role.LINK)]),
    ]
    if data.merging:
        steps += [
            ("pack", sites),
            ("merge", [data.holder(Role.MERGE)]),
            ("unpack", [data.holder(Role.RECIPIENT)]),
        ]
    rows = []
    for command, owners in steps:
        for i, owner in enumerate(owners):
            runs = participants.get(owner)
            label = msg.REPORT_TIMES[command] if i == 0 else ""
            if runs is None:
                finished, took = "missing", "missing"
            else:
                finished = literal(_at(runs.finished.get(command)))
                took = literal(_took(runs.took.get(command)))
            rows.append([literal(label), literal(data.label(owner)), finished, took])
    for i, owner in enumerate(data.others()):
        runs = participants.get(owner)
        rows.append(
            [
                literal(msg.REPORT_TIMES["destroy"] if i == 0 else ""),
                literal(data.label(owner)),
                "missing" if runs is None else literal(_at(runs.destroyed)),
                "[]",
            ]
        )
    return _table(
        "(auto, auto, auto, 1fr)",
        _headings("step", "participant", "finished", "took"),
        rows,
        align="(x, _) => if x == 3 { right } else { left }",
    )


# Each section that holds counts, with the command that counts them, and how to write
# it. A linkage report project has only those of LINKAGE_SECTIONS.
_SECTIONS = {
    "kept": ("pprl hash", _kept),
    "patients": ("pprl hash", _patients),
    "hash": ("pprl hash", _hash),
    "link": ("pprl link", _link),
    "pack": ("pprl pack", _pack),
    "merge": ("pprl merge", _merge),
    "merged": ("pprl unpack", _merged),
}
LINKAGE_SECTIONS = ("patients", "hash", "link")


def _counted(name: str) -> str:
    """Write what the overview's row ``name`` counts."""
    return f"[{msg.REPORT_OVERVIEW[name]}]"


def _overview(data: _Data, cells: _Cells) -> str:
    linkage: _facts.Linkage | None = data.of(Role.LINK).get("linkage")
    groups = [
        (data.holder(Role.LINK), "linkage", "groups_by_sites", k)
        for k in (linkage["groups_by_sites"] if linkage else ())
    ]
    several = [name for name in groups if int(name[-1]) > 1]
    rows = [
        [
            _counted("records"),
            cells.count(_records(data, cells)),
        ],
        [
            _counted("not_hashed"),
            cells.count(
                cells.add(
                    (_OWN, "not_hashed"),
                    [
                        (s, "not_hashed", reason)
                        for s in data.sites
                        for reason in msg.REPORT_NOT_HASHED
                    ],
                )
            ),
        ],
        [
            _counted("found"),
            cells.count(cells.add((_OWN, "found"), groups)) if groups else "missing",
        ],
        [
            _counted("several"),
            cells.count(cells.add((_OWN, "several"), several)) if groups else "missing",
        ],
    ]
    if data.merging:
        rows += _merged_overview(data, cells)
    return _table("(auto, 1fr)", [_heading("overview"), "[]"], rows)


def _merged_overview(data: _Data, cells: _Cells) -> list[list[str]]:
    """Write the overview's rows on the merged dataset."""
    merge = data.of(Role.MERGE)
    people = [
        (data.holder(Role.MERGE), "people_by_sites", k)
        for k in merge.get("people_by_sites", {})
    ]
    tables = data.of(Role.RECIPIENT).get("tables") or merge.get("merge")
    return [
        [
            _counted("people"),
            cells.count(cells.add((_OWN, "people"), people)) if people else "missing",
        ],
        [
            _counted("tables"),
            _number(len(tables)) if tables is not None else "missing",
        ],
    ]


def _write_sections(data: _Data, cells: _Cells) -> dict[str, str]:
    """Write the overview and the project's other sections, without headings."""
    written = {"overview": _overview(data, cells)}
    for key, (_command, section) in _SECTIONS.items():
        if data.merging or key in LINKAGE_SECTIONS:
            written[key] = section(data, cells)
    return written


def _headed(sections: dict[str, str]) -> str:
    """Join the ``sections`` that follow the overview, each under its heading."""
    return "\n\n".join(
        f"== {msg.REPORT_SECTIONS[key]} #pprl-step[{command}]\n\n{sections[key]}"
        for key, (command, _section) in _SECTIONS.items()
        if key in sections
    )


def _summary(data: _Data) -> dict[str, str]:
    """Write the values of the block that opens the report."""
    received = data.received
    used = [data.holder(Role.COORDINATOR)]
    used += [owner for owner in data.others() if owner in received.used]
    missing = [data.label(owner) for owner in received.not_received]
    unused = literal("; ".join(received.unused))
    return {
        "sites": literal(", ".join(data.sites)),
        "used": literal(", ".join(data.label(owner) for owner in used)),
        "not_received": f"flag({literal(', '.join(missing))})"
        if received.not_received
        else literal(msg.REPORT_NONE),
        "unused": f"[{msg.REPORT_NOT_USED}], flag({unused}),"
        if received.unused
        else "",
    }


@dataclass
class _Saved:
    """What the coordinator's workspace tells of the project's workspaces.

    ``bundle_set`` is from the coordinator's last successful ``pprl bundles``, or None
    if the log does not give it. ``fingerprints`` gives the fingerprint of each key, by
    participant and then by role, or None for a key that could not be read.
    """

    bundle_set: str | None
    fingerprints: dict[str, dict[str, str | None]]


def _saved_keys(folder: Path, people: Iterable[Person], coordinator: _Runs) -> _Saved:
    """Read what ``folder``, the coordinator's workspace, tells of ``people``."""
    from ._locking import fingerprint, role_key  # noqa: PLC0415 (loads cryptography)

    fingerprints: dict[str, dict[str, str | None]] = {}
    for person in people:
        roles = [str(role) for role in person.held if role in KEY_ROLES]
        found = fingerprints[person.owner] = dict.fromkeys(roles)
        try:
            saved = read(folder / FILES["public_key"].named(person.owner), "public_key")
        except OSError, PprlFileError:
            continue
        for role in roles:
            with contextlib.suppress(PprlFileError):
                found[role] = fingerprint(role_key(saved, role))
    bundle_set = coordinator.ran.get("bundles", {}).get("bundle_set")
    return _Saved(bundle_set if isinstance(bundle_set, str) else None, fingerprints)


def build(
    folder: Path,
    marker: Marker,
    project: dict,
    *,
    generated: datetime,
) -> str:
    """Write the final report as a complete Typst document.

    ``folder`` is the coordinator's workspace. ``generated`` is in local time.
    """
    people = read_people(project)
    coordinator = _read_runs(
        [read_text(path, errors="replace")]
        if (path := folder / marker.log_name).is_file()
        else []
    )
    others = invited(people)
    saved = _saved_keys(folder, others, coordinator)
    received = _receipts(folder, [p.owner for p in others], saved, marker.project)
    runs = {marker.name: coordinator, **received.used}
    data = _Data(project, people, _known(runs), received, coordinator)

    counts = _facts.counts(data.known)
    via = _filled(counts, data.known, received.not_received)
    sections = _write_sections(data, _Cells(counts, via))
    running = running_build()
    values = {
        "title": literal(msg.REPORT_TITLE(project=project["name"])),
        "generated": literal(generated.strftime("%Y-%m-%d %H:%M")),
        "release": literal(running.release),
        "code": literal(running.short_code),
        "via_used": "true" if via else "false",
        **_summary(data),
        "timeline": _timeline(data),
        "zone": literal(_zone(data, generated)),
        "overview": sections["overview"],
        "sections": _headed(sections),
    }
    return Template(read_text(TEMPLATES / "report.typ")).substitute(values)


def write_report(marker: Marker, folder: Path) -> int:
    """Run ``pprl report``: write the final report, and return the exit code.

    project.yml must not have changed since pprl invite.
    """
    project = fixed_project(marker)
    if isinstance(project, int):
        return project
    ctx = ValidationContext()
    if (folder / REPORT).exists():
        ctx.fail(Label.OUTPUT_FILE, msg.REPORT_EXISTS(name=REPORT))
    if ctx.conclude():
        return 1

    add_work(1)
    generated = now()
    source = build(folder, marker, project, generated=generated)
    with for_writing(folder / REPORT, binary=True) as handle:
        handle.write(pdf(source, generated))
    advance()
    finish_progress()
    ok_user(msg.WROTE_REPORT(name=display_name(folder / REPORT)))
    return 0
