"""The data line that ends each run's record in the log.

Each run's record in the log ends with one [INFO] line of data: a JSON
object on a single line, after "facts: ". It holds whose workspace ran which command,
with which release, when it started, how long it took, how it ended, and
the counts the command knows. pprl destroy ends its record in the receipt
with one too, which also names the workspace it destroyed. A report reads
only these lines, never the prose of the other lines, whose wording may
change.

    [INFO] facts: {"participant": "site_a", "command": "hash", "release": ...}

Every key the line can hold is defined once, in ``DEFINED``, and what it holds
of a linkage in ``Linkage``. The counts that
two participants both log are paired once, in ``equal_counts``, for the report
to use one when the other was not received. The line holds no identifier, no
hash, and no text the user supplied. Names in it come from pprl or the bundle:
participants, roles, sites, tables, columns, partitions, rules' positions, and
merge's strategies.

A reader checks ``release`` and ``code`` first, and treats a line from another
build as one it cannot read, as every command does with a file.
"""

import json
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from . import _messages as msg

if TYPE_CHECKING:
    from collections.abc import Iterable

# The start of the data line, after its [INFO] tag.
LEAD = msg.INFO_FACTS.text[: msg.INFO_FACTS.text.index("{")]

# Every key of the data line, with what it holds. Counts are numbers of rows
# unless their definition says otherwise.
DEFINED = {
    # Every run
    "participant": (
        "the participant whose workspace ran the command, by the name of their "
        "files: their site, or else one of their roles"
    ),
    "command": "the command that ran, or null if it was not one of pprl's",
    "release": "the release of pprl that ran",
    "started": "when the run started, in ISO 8601, with its offset from UTC",
    "install": (
        "how pprl was installed (see _system.install_method), or null if it is unknown"
    ),
    "code": (
        "the SHA-256 of pprl's own files as installed, the same for the same "
        "code however it was installed (see _shipped.code_fingerprint), or null"
    ),
    "packages": (
        "the version of each package that affects what pprl computes, null "
        "for one not installed, or null if they are unknown"
    ),
    "exit_code": "the run's exit code: 0 for success",
    "seconds": "the seconds the whole run took",
    "peak_memory": "the most memory the run used at one time, in bytes, or null",
    "steps": "the seconds each step of the progress bar took, by its words",
    # pprl invite
    "accepted": (
        "the combinations whose risk the coordinator accepted at a prompt, each "
        "as the roles it combines"
    ),
    # pprl hash
    "select": (
        "for each table: its rows in the export (rows), the rows kept (kept), "
        "and the rows each keep rule left out, by the rule's position (left_out)"
    ),
    "cohort": (
        "the study's patients: those in the kept rows of the tables, or in a "
        "project with no tables, everyone in the patient file"
    ),
    "not_selected": "the rows of the patient file whose id is in no kept row",
    "kept": "the patients of the kept rows to hash, each given a study_id",
    "not_hashed": (
        "the other patients of the kept rows, each under one reason: no row in the "
        "patient file (no_row), no identifying value (no_identifiers), or no "
        "value in a field that the project requires (missing_required)"
    ),
    "records": "the records hashed",
    "checked": (
        "true if the run only checked the exports, before the bundle arrived, "
        "and hashed nothing"
    ),
    # pprl link
    "linkage": "the linkage summary's figures, without its wording (see Linkage)",
    # pprl pack
    "packed": (
        "for each table, the site's patients with rows (with_rows) and with "
        "none (without_rows); together they are the patients of the kept rows, "
        "whether hashed or not"
    ),
    # pprl merge
    "merge": (
        "for each table, each partition (null for the whole table): its rows "
        "from the sites (rows_in), each site's rows (rows_by_site), its "
        "merged rows (rows_out), the people with rows (people), each site's "
        "people with rows (people_by_site), the people with rows from two "
        "or more sites (several_sites), and for each "
        "column, the merged rows whose sites differed (conflicts), the sites' "
        "values not kept (changed), the merged rows with no value (empty), "
        "the merged rows from two or more sites with no value in a column "
        "with prefer, whose row its other criteria chose (no_lead), "
        "and what decided the conflicts (decided: each strategy, the column "
        "it ranks by or null, and its count; the strategy 'sites' is the "
        "order of the sites)"
    ),
    "people_by_sites": (
        "the people in the merged dataset with rows from each number of "
        "sites, in any table; a patient that link found at several sites "
        "counts at fewer if a site has no rows for them"
    ),
    # pprl unpack
    "tables": "the rows of each table that pprl unpack wrote",
    # pprl destroy, whose record is in the receipt, never in a log
    "project": "the project of the workspace destroyed, or null if unknown",
    "bundle_set": (
        "pprl bundles: the bundle set it wrote; pprl destroy: the bundle set "
        "of the workspace's bundle, or null for a workspace with no bundle, or "
        "if unknown"
    ),
    "key_fingerprints": (
        "pprl link: the SHA-256 of the link agent's public key, if it deleted "
        "the private key; pprl destroy: the SHA-256 of each role's public key, "
        "by role, null for a role whose key is unknown or was deleted earlier; "
        "empty for a workspace with no key, or null if its roles are unknown"
    ),
}


class NearMisses(TypedDict):
    """The near misses among one site's records, at the other site of a pair.

    They are records not linked to the other site, whose best score there is
    in the part of the review band below the threshold.
    """

    sample: int  # the site's records sampled
    in_sample: int  # the near misses among them
    estimate: int  # the near misses among all of the site's records


class FalsePairs(TypedDict):
    """A rough estimate of a pair of sites' false pairs, with its 95% range.

    A value is None if no number of false pairs can explain the records with
    several candidates.
    """

    estimate: int | None
    low: int | None
    high: int | None


class SitePair(TypedDict):
    """What link found between two sites. Each dict is keyed by site."""

    sites: list[str]  # the two sites, in the project's order
    linked: int  # groups with records at both sites
    linked_pairs: int  # candidate pairs whose records are in one group
    weak: int  # linked pairs that score in the band, above the threshold
    bit_correlation: float | None  # the same-secret check, or None if not checked
    records: dict[str, int]  # every record hashed
    candidates: dict[str, int]  # records with a candidate at the other site
    ambiguous: dict[str, int]  # records with two or more
    near: dict[str, NearMisses]
    false: FalsePairs


class RareCombinations(TypedDict):
    """The combinations of sites that few linked groups have records at."""

    combinations: int
    groups: int  # the groups at them, together


class Linkage(TypedDict):
    """The linkage summary's figures: all that the data line holds of a linkage.

    They are counts, estimates and scores, never a record.
    """

    threshold: float
    review_band: list[float]  # the band's lowest and highest score
    pairs: list[SitePair]
    rare_combinations: RareCombinations
    # The patients at each number of sites, from 1 to every site, keyed by
    # that number as text. Each group is one patient, and so is each record in
    # no group.
    groups_by_sites: dict[str, int]
    # How many sampled records' best scores fall in each bin, from 0 to 1, for
    # all sites together
    best: list[int]


class FactsError(KeyError):
    """Raised when a command records a key that DEFINED leaves out."""


def check(key: str) -> None:
    """Refuse a key that is not defined (see DEFINED)."""
    if key not in DEFINED:
        raise FactsError(key)


def _plain(value: object) -> object:
    """Turn a value json cannot write, such as a numpy number, into a plain one."""
    if hasattr(value, "tolist"):  # numpy's numbers and arrays
        return value.tolist()  # ty: ignore[call-non-callable]
    if isinstance(value, set | frozenset):
        return sorted(value)
    raise TypeError(type(value).__name__)


def _finite(value: object) -> object:
    """Replace each NaN or infinity in ``value`` with None, which JSON allows."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value


def line(facts: dict) -> str:
    """Write the data line for ``facts``, after its lead but without its tag.

    Text that is not ASCII is written as it is, so that text marked as
    supplied is still withheld.
    """
    for key in facts:
        check(key)
    data = json.loads(json.dumps(facts, default=_plain))
    return msg.INFO_FACTS(
        data=json.dumps(_finite(data), ensure_ascii=False, allow_nan=False)
    )


def read(lines: Iterable[str]) -> dict | None:
    """Read the data line among a run's logged ``lines`` (see _log.logged_runs).

    Return None if the run has no data line, or if it is not a JSON object.
    The dict may be from another build.
    """
    lead = f"{msg.INFO_TAG} {LEAD}"
    found = None
    for logged in lines:
        if logged.startswith(lead):
            try:
                found = json.loads(logged[len(lead) :])
            except ValueError:
                found = None
    return found if isinstance(found, dict) else None


# The keys whose numbers are counts. Every whole number under them is one.
COUNTED = (
    "select",
    "cohort",
    "not_selected",
    "kept",
    "not_hashed",
    "records",
    "linkage",
    "packed",
    "merge",
    "people_by_sites",
    "tables",
)


def counts(facts: Mapping[str, Mapping]) -> dict[tuple, int]:
    """Name each count in every participant's data lines.

    ``facts`` holds each participant's data lines, merged into one dict. A
    count's name is the participant, the key, and the path to it under the
    key: a dict's key, or a list's position.

    >>> counts({"site_a": {"records": 412, "seconds": 3.1}})
    {('site_a', 'records'): 412}
    """
    found = {}
    for participant, known in facts.items():
        for key in COUNTED:
            if key in known:
                _walk((participant, key), known[key], found)
    return found


def _walk(name: tuple, value: object, found: dict[tuple, int]) -> None:
    """Add each whole number in ``value`` to ``found``, named by its path."""
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        found[name] = value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _walk((*name, key), item, found)
    elif isinstance(value, list):
        for position, item in enumerate(value):
            _walk((*name, position), item, found)


def equal_counts(facts: Mapping[str, Mapping]) -> list[tuple[tuple, tuple]]:
    """Pair each count of a site's that another participant also logged with it.

    The counts are named as ``counts`` names them, the site's first. A site
    whose data lines are missing from ``facts`` has its pairs too.
    """
    found = []
    for participant, known in facts.items():
        linkage: Linkage | None = known.get("linkage")
        for n, pair in enumerate(linkage["pairs"] if linkage else ()):
            found += [
                (
                    (site, "records"),
                    (participant, "linkage", "pairs", n, "records", site),
                )
                for site in pair["sites"]
            ]
        for table, parts in known.get("merge", {}).items():
            found += [
                (
                    (site, "packed", table, "with_rows"),
                    (participant, "merge", table, n, "people_by_site", site),
                )
                for n, part in enumerate(parts)
                # A table merged whole has the people that pack gave rows.
                if part["partition"] is None
                for site in part["people_by_site"]
            ]
    return found
