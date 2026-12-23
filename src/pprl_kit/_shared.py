"""Define the constants and small checks that every part of pprl shares.

This module holds:

- the roles
- the members and columns of each kind of file
- the config keys that only pprl may set
- the build that is running and the current time
- what counts as a number, as text or as a column's name in a config
- the base class for errors whose text is a message for the user
- a helper that tells whether an error is a full drive

This module imports nothing from pprl but _shipped, which imports nothing
from pprl, so any module can use it.
"""

import errno
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, overload

from ._shipped import code_fingerprint

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import TypeGuard


class Role(StrEnum):
    """The roles that work in a workspace.

    Sites contribute data. Only a site's workspace names its site. The
    coordinator writes the bundles, and may also be one site's participant,
    in the same workspace. The link agent links the sites' hashes, and the
    merge agent merges their tables. Each is kept apart from the sites for
    security, and never has the secret. The recipient unpacks the merged
    dataset and hosts it.
    """

    COORDINATOR = "coordinator"
    SITE = "site"
    LINK = "link"
    MERGE = "merge"
    RECIPIENT = "recipient"


# The keys of each field in a site's invitation, which only checks the
# exports. A bundle's fields also give each field's share.
CHECKED_FIELD_KEYS = ("type", "required_for_hashing")

# The settings that each role's bundle holds, beyond those every bundle holds.
ROLE_KEYS = {
    Role.SITE: (
        "site",
        "patient_id",
        "fields",
        "hashing",
        "tables",
    ),
    Role.LINK: ("sites", "linkage"),
    Role.MERGE: ("patient_id", "sites", "tables"),
    Role.RECIPIENT: ("tables",),
}

# The agents, who link and merge the sites' data.
AGENTS = (Role.LINK, Role.MERGE)
# The roles whose ``pprl init`` makes a key pair: every role but the
# coordinator, whose private key only signs.
KEY_ROLES = (Role.SITE, *AGENTS, Role.RECIPIENT)
# The role whose key pair also holds a signing key.
SIGNING_ROLE = Role.MERGE


class Member(StrEnum):
    """The fixed member names used in each kind of pprl file.

    In a prepared file, a tables file or a merged dataset file, every other
    member is a table. The names of the fixed members of those files contain a
    space, so they can never clash with a table's name.
    """

    # The only member of an invitation, and a member of an opened bundle:
    # the project's name, the role and its settings.
    SETTINGS = "settings"
    # The only member of a key file or a bundle, and the member of an opened
    # bundle that holds the keys its role needs.
    KEY = "key"
    # The member of a locked file that holds its seal, and any signature.
    SEAL = "sealed key"
    # The members of a prepared file, which pprl hash writes for pprl pack:
    # each hashed patient's site id with their study_id, and each other
    # patient of the study, by site id, with a random group id.
    STUDY_IDS = "study ids"
    NOT_HASHED = "not hashed"
    # The hashes in a hash file.
    HASHES = "hashes"
    # A site's linkage file's rows: each of its study_ids, with its group id.
    LINKAGE = "linkage"


# The id that pprl hash gives each patient in place of the site's own id. It
# is a random shuffle of 1 to N, used only for the study. The project names
# the site's id column (`patient_id`), and that column never leaves the site.
STUDY_ID = "study_id"
# The columns that identify a record to hash. The site comes from the
# workspace's bundle, never from a file.
RECORD_COLUMNS = (STUDY_ID,)
# The columns of a hash file, written by pprl hash: each record's study_id and
# its hash. The file's header says which site the hashes belong to.
HASH_COLUMNS = (STUDY_ID, "hash")
# The random id that pprl link gives each group of linked records, and each
# record that links to no other.
GROUP_ID = "group_id"
# The columns of a site's linkage file, written by pprl link. The file's
# header says which site it is for.
LINKAGE_COLUMNS = (STUDY_ID, GROUP_ID)
# The column that pprl pack puts in place of a site's id in each table: the
# person key it makes from the row's group id (see _locking.person_key).
PERSON_KEY = "person_key"
# Columns that pprl adds to a table's rows while it works, and never writes to
# a file it sends: each row's number in the site's export, the site it came
# from, and the person it belongs to.
ROW_COLUMN = "__row__"
SITE_COLUMN = "__site__"
GROUP_COLUMN = "__group_id__"
WORKING_COLUMNS = frozenset({ROW_COLUMN, SITE_COLUMN, GROUP_COLUMN})
# The names of the columns that pprl writes to its own files. With every name
# that starts and ends with two underscores, as WORKING_COLUMNS do, they are
# pprl's own, and no column of a project may have one (see is_own_column), so
# that pprl can add a column without clashing with a project's.
OWN_COLUMNS = frozenset({*HASH_COLUMNS, *LINKAGE_COLUMNS, "site", PERSON_KEY})
# The character that joins the parts of a compound key, such as a record's
# site and study_id. It is ASCII's unit separator, which never appears in a
# name, id or seed.
SEPARATOR = "\x1f"

# The workspace folder for files the role sends to another role, with one
# folder inside for each role it sends to. Nothing else goes there; every
# other file stays in the workspace folder itself.
OUTBOX = "outbox"


def outbox(role: str, name: str = "") -> str:
    """Return the workspace path where a file to be sent to ``role`` is written.

    The role is the coordinator, the link agent, the merge agent, the
    recipient or a site. Without ``name``, return the role's folder.

    >>> outbox("merge", "site_a.tables.pprl"), outbox("site_a")
    ('outbox/merge/site_a.tables.pprl', 'outbox/site_a')
    """
    return "/".join(filter(None, (OUTBOX, role, name)))


# The project's settings, which the coordinator writes in its workspace.
PROJECT_FILE = "project.yml"


# Config keys that only pprl itself may set. A config's keys are passed to a
# command function as arguments, so a user must not be able to set these.
RESERVED_KEYS = frozenset({"data_folder", "output_folder"})

# The name pprl is published under, on PyPI and in its wheels. The command,
# the Python package and pprl's own files are all called pprl, but an
# unrelated project holds that name on PyPI. A release is always named with
# it, as in "pprl-kit 4.0.0", since that is what a user installs.
DISTRIBUTION = "pprl-kit"
# The Python package that holds pprl's code: the folder its files are in,
# wherever it is installed. It is named for the distribution, so that it can
# never share a folder with the unrelated pprl on PyPI.
PACKAGE = "pprl_kit"


def _installed_release() -> str:
    """Return the release that pprl's installed metadata names, or "" if none.

    pprl refuses to run before any command if the metadata is missing, or
    belongs to code other than the running code.
    """
    try:
        return version(DISTRIBUTION)
    except PackageNotFoundError:
        return ""


# The release of pprl that is running. Every workspace, bundle and file
# records the release that made it.
RELEASE = _installed_release()


# The packages whose versions affect what pprl computes or how it reads files.
PACKAGES = ("anyascii", "bitarray", "numpy", "pandas", "PyYAML")
# The most packages that is_packages allows, far more than pprl records.
_MOST_PACKAGES = 32
# A package's name, or its version.
_PACKAGE_TEXT = re.compile(r"[0-9A-Za-z._+!-]{1,64}")


def packages() -> dict[str, str | None]:
    """Return the version of each package in PACKAGES, or None if not installed.

    >>> sorted(packages()) == sorted(PACKAGES)
    True
    """
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def is_packages(value: object) -> TypeGuard[dict[str, str | None]]:
    r"""Tell whether ``value`` has the form of what ``packages`` returns.

    A pprl file or a receipt from someone else records one, which messages
    and the report show, so each name and version is short and plain. The
    packages may be others than PACKAGES, since another build may record
    others.

    >>> is_packages({"numpy": "2.5.4", "other": None})
    True
    >>> [is_packages(v) for v in (None, {}, {"numpy": 2}, {"numpy": "\x1b[2J"})]
    [False, False, False, False]
    """
    return (
        isinstance(value, dict)
        and 0 < len(value) <= _MOST_PACKAGES
        and all(_is_package_text(name) for name in value)
        and all(found is None or _is_package_text(found) for found in value.values())
    )


def _is_package_text(value: object) -> bool:
    """Tell whether ``value`` could be a package's name or version."""
    return isinstance(value, str) and _PACKAGE_TEXT.fullmatch(value) is not None


@dataclass(frozen=True)
class Build:
    """A build of pprl: its release, its code's fingerprint and its packages.

    Two builds of the same release differ if their code does (see
    _shipped.code_fingerprint), as when one was installed from a changed
    checkout. They also differ if the versions of their packages do (see
    ``packages``), as when one was upgraded after pprl was installed.
    """

    release: str
    code: str
    packages: dict[str, str | None] = field(hash=False)

    @property
    def short_code(self) -> str:
        """Return the start of the code's fingerprint, enough to tell builds apart."""
        return self.code[:12]


@cache
def running_build() -> Build:
    """Return the build of pprl that is running.

    Its code is fingerprinted, and its packages are looked up, the first time
    it is asked for, and only then.
    """
    return Build(release=RELEASE, code=code_fingerprint(), packages=packages())


def is_other_build(build: Build) -> bool:
    """Tell whether ``build`` differs from the running build.

    ``build`` is the build that made a workspace, bundle or file. It differs
    if its release, its code or the version of any of its packages does.

    >>> from dataclasses import replace
    >>> is_other_build(running_build())
    False
    >>> is_other_build(replace(running_build(), release="0.0.1"))
    True
    >>> is_other_build(replace(running_build(), code="0" * 64))
    True
    >>> is_other_build(replace(running_build(), packages={"numpy": "0.0.1"}))
    True
    """
    return build != running_build()


def now() -> datetime:
    """Return the current time, with the computer's offset from UTC."""
    return datetime.now().astimezone()


def is_number(value: object) -> TypeGuard[float]:
    """Tell whether a config value is a number that can be computed with.

    YAML's true, false, .nan and .inf are not, nor is a number too large for
    a float.

    >>> [is_number(v) for v in (1, 0.5, True, "1")]
    [True, True, False, False]
    >>> [is_number(v) for v in (float("nan"), float("inf"), 10**400)]
    [False, False, False]
    """
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(value) <= sys.float_info.max
    )


def is_whole_number(value: object) -> TypeGuard[int]:
    """Tell whether a config value is a whole number. YAML's true and false are not.

    >>> [is_whole_number(v) for v in (1, 0.5, True)]
    [True, False, False]
    """
    return isinstance(value, int) and not isinstance(value, bool)


def is_text(value: object) -> TypeGuard[str]:
    """Tell whether a value is a string that is not empty or only whitespace.

    >>> [is_text(v) for v in ("a", "", "  ", 1, None)]
    [True, False, False, False, False]
    """
    return isinstance(value, str) and bool(value.strip())


# The characters that change how the text after them is shown, though they
# are not control characters: those that set the direction of text, and the
# line and paragraph separators, which end a line as a newline does.
_LAYOUT_CHARACTERS = frozenset(
    "\u061c\u200e\u200f\u2028\u2029"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
)
# Those characters, with every control character: Unicode's category Cc is
# U+0000 to U+001F and U+007F to U+009F.
_UNSHOWN = re.compile(f"[\x00-\x1f\x7f-\x9f{''.join(sorted(_LAYOUT_CHARACTERS))}]")


def control_character(value: str) -> str | None:
    r"""Return the first character of ``value`` that is not shown as it is.

    That is a control character, such as an escape or a newline, which a
    terminal may act on, or a character that changes the direction of text
    or ends a line (see _LAYOUT_CHARACTERS). Return None if there is none.
    Letters from any script are shown as they are.

    >>> [control_character(v) for v in ("Zoë Example", "a\x1b[2J", "a\u202eb")]
    [None, '\x1b', '\u202e']
    """
    found = _UNSHOWN.search(value)
    return found.group() if found else None


# The most characters in a column's name. PostgreSQL allows 63 and MySQL 64,
# and a guide shows a name this long in full, beside what the column holds.
LONGEST_COLUMN = 64


def is_column_name(value: object) -> TypeGuard[str]:
    r"""Tell whether a config value can name a column of a site's files.

    It is text of at most LONGEST_COLUMN characters, with no spaces around
    it and no control characters (see control_character), so that it can
    match a header and a guide can show it.

    >>> [is_column_name(v) for v in ("person_id", "first name", "Prénom")]
    [True, True, True]
    >>> [is_column_name(v) for v in ("", " name", "a\nb", "a\u202eb", "x" * 65, 2024)]
    [False, False, False, False, False, False]
    """
    return (
        isinstance(value, str)
        and 0 < len(value) <= LONGEST_COLUMN
        and value == value.strip()
        and control_character(value) is None
    )


def is_own_column(name: str) -> bool:
    """Tell whether ``name`` is one that pprl keeps for a column of its own.

    These are OWN_COLUMNS, and every name that starts and ends with ``__``.

    >>> [is_own_column(n) for n in ("study_id", "person_key", "__row__", "__x__")]
    [True, True, True, True]
    >>> [is_own_column(n) for n in ("person_id", "Site", "_x_", "__x", "x__")]
    [False, False, False, False, False]
    """
    return name in OWN_COLUMNS or (name.startswith("__") and name.endswith("__"))


def present[T](value: T | None) -> T:
    """Return ``value``, which a command's checks have passed.

    A command calls this, after its checks, for a value that is None only
    if a check failed and stopped the command. Raise AssertionError if it is
    None, since then pprl itself is at fault. The error carries no data.

    >>> present("site_a")
    'site_a'
    """
    if value is None:
        raise AssertionError
    return value


@overload
def paired[A, B](a: Iterable[A], b: Iterable[B], /) -> Iterator[tuple[A, B]]: ...
@overload
def paired[A, B, C](
    a: Iterable[A], b: Iterable[B], c: Iterable[C], /
) -> Iterator[tuple[A, B, C]]: ...
@overload
def paired(*iterables: Iterable[object]) -> Iterator[tuple[object, ...]]: ...
def paired(*iterables: Iterable[object]) -> Iterator[tuple[object, ...]]:
    """Pair the items of ``iterables`` in order, as zip does.

    Every iterable must have the same number of items: pprl pairs only
    lists made to match. Raise ValueError if one runs out before another,
    since then pprl itself is at fault.

    >>> list(paired("ab", [1, 2]))
    [('a', 1), ('b', 2)]
    >>> list(paired("ab", [1]))
    Traceback (most recent call last):
    ValueError: zip() argument 2 is shorter than argument 1
    """
    return zip(*iterables, strict=True)


def repeated(values: Iterable) -> list:
    """List the values that appear more than once, sorted.

    >>> repeated(["b", "a", "b", "c", "a", "b"])
    ['a', 'b']
    """
    return sorted(value for value, count in Counter(values).items() if count > 1)


class UserFacingError(Exception):
    """Base class for errors whose str() is the message to show the user.

    The text is either a message from the message catalog, or the plain
    phrase that a message takes.
    """


def is_disk_full(error: OSError) -> bool:
    """Tell whether an OSError means the drive is full or a quota is used up."""
    full = (errno.ENOSPC, getattr(errno, "EDQUOT", None))
    return error.errno in full or getattr(error, "winerror", None) in (39, 112)


def owner_name(role: str, site: str | None = None) -> str:
    """Name a workspace's owner, for file names: the site, or else the role.

    >>> owner_name("site", "site_a"), owner_name("link")
    ('site_a', 'link')
    """
    return site if role == Role.SITE and site else str(role)


# The order in which a participant's own files take the name of one of their
# roles: the first of these that they hold.
NAMING_ORDER = (Role.SITE, Role.MERGE, Role.LINK, Role.RECIPIENT, Role.COORDINATOR)


def ordered_roles(roles: Iterable[str]) -> tuple[Role, ...]:
    """Return ``roles`` once each, in Role's order.

    >>> [str(role) for role in ordered_roles(["recipient", "merge", "merge"])]
    ['merge', 'recipient']
    """
    named = set(roles)
    return tuple(role for role in Role if role in named)


def naming_role(roles: Iterable[str]) -> Role:
    """Return the role whose name a participant's own files take.

    This is the first role in NAMING_ORDER of the participant's ``roles``.

    >>> str(naming_role(["coordinator", "site"])), str(naming_role(["recipient"]))
    ('site', 'recipient')
    """
    held = set(roles)
    return next(role for role in NAMING_ORDER if role in held)


def participant_name(roles: Iterable[str], site: str | None = None) -> str:
    """Name a participant who holds ``roles``, for their files.

    The name is their site's, or else that of their naming role (see
    ``naming_role``).

    >>> participant_name(["coordinator", "site"], "site_a")
    'site_a'
    >>> participant_name(["link", "merge"]), participant_name(["recipient"])
    ('merge', 'recipient')
    """
    return owner_name(naming_role(roles), site)


def guide_name(owner: str) -> str:
    """Return the file name of a participant's guide, from the name of their files.

    >>> guide_name("site_a"), guide_name("merge")
    ('site_a.guide.pdf', 'merge.guide.pdf')
    """
    return f"{owner}.guide.pdf"


def log_name(role: str, site: str | None = None) -> str:
    """Return the name of a workspace's log, such as site_a.log or link.log."""
    return f"{owner_name(role, site)}.log"
