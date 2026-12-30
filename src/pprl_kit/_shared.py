"""Define the constants and small checks that every part of pprl shares.

This module imports little from pprl, so almost any module can use it.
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
from ._wording import control_character

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import TypeGuard


class Role(StrEnum):
    """The roles that work in a workspace.

    The agents never have the project's secret. For security, they are kept apart
    from the sites. The coordinator may also be one site's participant.
    """

    COORDINATOR = "coordinator"
    SITE = "site"
    LINK = "link"
    MERGE = "merge"
    RECIPIENT = "recipient"


# The settings of each field in a site's invitation. A bundle also gives each
# field's share.
CHECKED_FIELD_KEYS = ("type", "required_for_hashing")

AGENTS = (Role.LINK, Role.MERGE)
# The roles that get a key pair. The coordinator's private key only signs.
KEY_ROLES = (Role.SITE, *AGENTS, Role.RECIPIENT)
# The role that also gets a signing key.
SIGNING_ROLE = Role.MERGE


class Member(StrEnum):
    """The fixed member names used in each kind of pprl file.

    A file that holds tables has one member for each table. The names of its fixed
    members contain a space, so that they cannot be the same as a table's name.
    """

    # In an invitation or an opened bundle: the role and its settings.
    SETTINGS = "settings"
    # In a key file, a bundle or an opened bundle: the keys.
    KEY = "key"
    # In a locked file: its seal, and any signature.
    SEAL = "sealed key"
    # In a prepared file: the site id and study_id of each hashed patient, and the
    # site id and a random group id of every other patient in the study.
    STUDY_IDS = "study ids"
    NOT_HASHED = "not hashed"
    # In a hash file.
    HASHES = "hashes"
    # In a linkage file: each study_id of the site, with its group id.
    LINKAGE = "linkage"


# The id that pprl hash gives each patient in place of the site's own id, which
# never leaves the site. The study_ids are 1 to N, in random order.
STUDY_ID = "study_id"
# The columns that identify a record to hash.
RECORD_COLUMNS = (STUDY_ID,)
# The columns of a hash file. Its header names the site.
HASH_COLUMNS = (STUDY_ID, "hash")
# The random id that pprl link gives each group of linked records, and each record
# that links to no other.
GROUP_ID = "group_id"
# The columns of a linkage file. Its header names the site.
LINKAGE_COLUMNS = (STUDY_ID, GROUP_ID)
# The column that pprl pack puts in place of the site's id in each table. It makes
# a person key from the row's group id.
PERSON_KEY = "person_key"
# The columns that pprl adds to a table's rows while it works: the row's number in
# the site's export, its site, and its person. No file to send has them.
ROW_COLUMN = "__row__"
SITE_COLUMN = "__site__"
GROUP_COLUMN = "__group_id__"
WORKING_COLUMNS = frozenset({ROW_COLUMN, SITE_COLUMN, GROUP_COLUMN})
# The columns that pprl writes to its own files. No column of a project can have one
# of these names.
OWN_COLUMNS = frozenset({*HASH_COLUMNS, *LINKAGE_COLUMNS, "site", PERSON_KEY})
# Joins the parts of a compound key. This is ASCII's unit separator, which never
# appears in a name, id or seed.
SEPARATOR = "\x1f"

# The folder for the files to send, with one folder inside for each receiver.
# Nothing else goes there.
OUTBOX = "outbox"


def outbox(role: str, name: str = "") -> str:
    """Return the path of a file to send to ``role``, or of the folder for them.

    ``role`` is a role other than the site's, or the name of a site.

    >>> outbox("merge", "site_a.tables.pprl"), outbox("site_a")
    ('outbox/merge/site_a.tables.pprl', 'outbox/site_a')
    """
    return "/".join(filter(None, (OUTBOX, role, name)))


PROJECT_FILE = "project.yml"

# The name that users install, because an unrelated project holds the name pprl on
# PyPI.
DISTRIBUTION = "pprl-kit"
# The folder that holds pprl's code. Its name keeps it apart from the unrelated
# pprl, if both are installed.
PACKAGE = "pprl_kit"


def _installed_release() -> str:
    """Return the release in pprl's installed metadata, or "" if there is none.

    Without metadata, pprl refuses to run any command.
    """
    try:
        return version(DISTRIBUTION)
    except PackageNotFoundError:
        return ""


RELEASE = _installed_release()


# The packages whose versions affect what pprl computes or how it reads files.
PACKAGES = ("anyascii", "bitarray", "numpy", "pandas", "PyYAML")
# Far more packages than pprl records.
_MOST_PACKAGES = 32
# A package's name, or its version.
_PACKAGE_TEXT = re.compile(r"[0-9A-Za-z._+!-]{1,64}")


def packages() -> dict[str, str | None]:
    """Return the version of each package in PACKAGES, or None if it is not installed.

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

    The value can come from someone else's file, and messages show it. So each name
    and version must be short and plain. Another build may record packages that are
    not in PACKAGES.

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

    Two builds of one release can differ. For example, one was installed from a
    changed checkout, or a package was upgraded later.
    """

    release: str
    code: str
    packages: dict[str, str | None] = field(hash=False)

    @property
    def short_code(self) -> str:
        """Return the start of the fingerprint, which is enough to compare builds."""
        return self.code[:12]


@cache
def running_build() -> Build:
    """Return the build of pprl that is running."""
    return Build(release=RELEASE, code=code_fingerprint(), packages=packages())


def is_other_build(build: Build) -> bool:
    """Tell whether ``build`` differs from the running build.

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
    """Tell whether a config value is a number that pprl can calculate with.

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
    """Tell whether a config value is a whole number.

    >>> [is_whole_number(v) for v in (1, 0.5, True)]
    [True, False, False]
    """
    return isinstance(value, int) and not isinstance(value, bool)


def is_text(value: object) -> TypeGuard[str]:
    """Tell whether a value is text that is more than whitespace.

    >>> [is_text(v) for v in ("a", "", "  ", 1, None)]
    [True, False, False, False, False]
    """
    return isinstance(value, str) and bool(value.strip())


# Databases have similar limits: 63 in PostgreSQL and 64 in MySQL. A guide can show
# a name of this length in full.
LONGEST_COLUMN = 64


def is_column_name(value: object) -> TypeGuard[str]:
    r"""Tell whether a config value can name a column of a site's files.

    The name must be able to match a header, and a guide must be able to show it.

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
    """Tell whether ``name`` is one that pprl keeps for its own columns.

    pprl keeps every name that starts and ends with ``__``, so that it can add a
    working column that no project has.

    >>> [is_own_column(n) for n in ("study_id", "person_key", "__row__", "__x__")]
    [True, True, True, True]
    >>> [is_own_column(n) for n in ("person_id", "Site", "_x_", "__x", "x__")]
    [False, False, False, False, False]
    """
    return name in OWN_COLUMNS or (name.startswith("__") and name.endswith("__"))


def present[T](value: T | None) -> T:
    """Return ``value``, which a command's checks have passed.

    The value is None only if a check failed, and then the command has stopped. So
    None here is an error in pprl. Raise AssertionError, with no data in it.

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
    """Pair the items of ``iterables``, which must have the same number of items.

    A different number is an error in pprl. Raise ValueError.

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
    """Base class for errors whose str() is text to show the user.

    The text is a message from the message catalog, or a phrase for a message.
    """


def is_disk_full(error: OSError) -> bool:
    """Tell whether ``error`` means that the drive is full or a quota is used up."""
    full = (errno.ENOSPC, getattr(errno, "EDQUOT", None))
    return error.errno in full or getattr(error, "winerror", None) in (39, 112)


def owner_name(role: str, site: str | None = None) -> str:
    """Return the name that the files of ``role`` start with.

    >>> owner_name("site", "site_a"), owner_name("link")
    ('site_a', 'link')
    """
    return site if role == Role.SITE and site else str(role)


# A participant's own files take the name of the first of these roles that they hold.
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

    >>> str(naming_role(["coordinator", "site"])), str(naming_role(["recipient"]))
    ('site', 'recipient')
    """
    held = set(roles)
    return next(role for role in NAMING_ORDER if role in held)


def participant_name(roles: Iterable[str], site: str | None = None) -> str:
    """Return the name that a participant's own files start with.

    >>> participant_name(["coordinator", "site"], "site_a")
    'site_a'
    >>> participant_name(["link", "merge"]), participant_name(["recipient"])
    ('merge', 'recipient')
    """
    return owner_name(naming_role(roles), site)


def guide_name(owner: str) -> str:
    """Return the file name of the guide for ``owner``, a participant's name.

    >>> guide_name("site_a"), guide_name("merge")
    ('site_a.guide.pdf', 'merge.guide.pdf')
    """
    return f"{owner}.guide.pdf"
