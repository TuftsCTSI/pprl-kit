"""Read and write invitations and bundles, which the coordinator sends.

Each participant gets an invitation first, and makes a workspace and keys from
it. They send their public keys back, and then get a bundle.

An invitation says whose it is, and holds the coordinator's public signing
key, which checks the bundle later. A site's invitation also holds the
settings that check the site's exports. It holds no share and no hashing
setting, so it says nothing about how the site hashes.

A bundle has a part for each role of its participant. Each part holds only the
settings and the keys that its role needs. It is locked to the role's public
key. The coordinator signs the bundle as a whole, so nobody else can make a
bundle, or add or drop a part.

On disk, a bundle has one member, ``key``, with the locked parts and the
signature. An opened part has two members, ``settings`` and ``key``.
"""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _builds, _locking, _pprl_file
from . import _messages as msg
from ._io import display_name
from ._process import MERGED_DATASET, OUTPUTS
from ._shared import (
    CHECKED_FIELD_KEYS,
    Member,
    Role,
    UserFacingError,
    is_text,
    ordered_roles,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from ._pprl_file import PprlFile

# The settings in each role's part of a bundle, except those in every part.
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
# The settings in a site's bundle that control hashing. No log may hold them.
HASHING_KEYS = ("fields", "hashing")
# The settings in a site's invitation, which check its exports.
CHECK_KEYS = ("patient_id", "fields", "tables")
# The settings that a linkage report project does not have.
_MERGE_ONLY = ("tables",)


class BundleError(UserFacingError):
    """Raised for a bundle or invitation that pprl cannot use."""


def bundle_name(name: str) -> str:
    """Return the file name of the bundle of the participant called ``name``.

    >>> bundle_name("site_a"), bundle_name("link")
    ('site_a.bundle.pprl', 'link.bundle.pprl')
    """
    return _pprl_file.file_name("bundle", name)


def invitation_name(name: str) -> str:
    """Return the file name of the invitation of the participant called ``name``.

    >>> invitation_name("site_a"), invitation_name("merge")
    ('site_a.invitation.pprl', 'merge.invitation.pprl')
    """
    return _pprl_file.file_name("invitation", name)


def is_bundle_name(name: str) -> bool:
    """Tell whether ``name`` is the name of a bundle for some site or agent.

    >>> [is_bundle_name(n) for n in ("site_b.bundle.pprl", "site_b.hashes.pprl")]
    [True, False]
    """
    owner, _dot, rest = name.partition(".")
    return bool(owner) and rest == _pprl_file.file_name("bundle")


# The settings in each part on disk. The header gives the site's name.
_STORED = {
    role: tuple(key for key in keys if key != "site")
    for role, keys in ROLE_KEYS.items()
}
# The keys in each role's part, in a merged dataset project. The link agent's
# part is not here, because it holds a key for each site.
KEY_MEMBERS = {
    Role.SITE: ("secret", Role.LINK, Role.MERGE),
    Role.MERGE: ("public",),
    Role.RECIPIENT: ("signing",),
}


def stored_keys(role: str, output: str) -> tuple[str, ...]:
    """Return the settings in ``role``'s part on disk, in a project with ``output``.

    >>> stored_keys("site", "linkage_report")
    ('patient_id', 'fields', 'hashing')
    """
    stored = _STORED[Role(role)]
    if output == MERGED_DATASET:
        return stored
    return tuple(key for key in stored if key not in _MERGE_ONLY)


def check_keys(output: str) -> tuple[str, ...]:
    """Return the settings in a site's invitation, in a project with ``output``.

    >>> check_keys("linkage_report")
    ('patient_id', 'fields')
    """
    if output == MERGED_DATASET:
        return CHECK_KEYS
    return tuple(key for key in CHECK_KEYS if key not in _MERGE_ONLY)


def key_members(role: str, output: str, sites: Iterable[str]) -> set[str]:
    """Return the names of the keys in ``role``'s part of a bundle.

    In a linkage report project, nothing is locked for the merge agent or for a
    site.

    >>> sorted(key_members("site", "linkage_report", ["site_a"]))
    ['link', 'secret']
    """
    if output != MERGED_DATASET:
        return {"secret", str(Role.LINK)} if role == Role.SITE else set()
    if role == Role.LINK:
        return set(map(str, sites))
    return set(map(str, KEY_MEMBERS[Role(role)]))


# What the ``key`` member of a bundle holds on disk.
_SEAL_MEMBERS = {"locked", "signature"}


def write_invitation(path: Path, contents: dict) -> None:
    """Write an invitation to ``path``.

    ``contents`` has the form that ``read_invitation`` returns. If it gives the
    fields' shares, leave them out.
    """
    checks = {}
    output = contents["project"]["output"]
    if Role.SITE in contents["roles"]:
        checks = {key: contents[key] for key in check_keys(output)}
        checks["fields"] = {
            name: {key: field[key] for key in CHECKED_FIELD_KEYS}
            for name, field in checks["fields"].items()
        }
    _pprl_file.write(
        path,
        "invitation",
        {
            Member.SETTINGS: {
                "name": contents["project"]["name"],
                "output": output,
                "roles": [str(role) for role in ordered_roles(contents["roles"])],
                "signing": contents["signing"],
                **checks,
            }
        },
        provenance={
            "project": contents["project"]["id"],
            "bundle_set": None,
            "site": contents.get("site"),
        },
    )


# The space, in bytes, for everything in a bundle except its settings. The link
# agent's keys take the most, about 5 KB for each site.
_ROOM_FOR_KEYS = 512 << 10


def _settings(contents: dict) -> dict:
    """Return the ``settings`` member of a part, from its ``contents``."""
    role, output = contents["role"], contents["project"]["output"]
    return {
        "name": contents["project"]["name"],
        "output": output,
        "role": str(role),
        **{name: contents[name] for name in stored_keys(role, output)},
    }


def settings_size(contents: dict) -> int:
    """Return how many bytes the settings of one part take in a bundle.

    A locked part is written in hexadecimal, which doubles its size.
    """
    return 2 * len(json.dumps(_settings(contents)).encode("utf-8"))


def fits(size: int) -> bool:
    """Tell whether a bundle can hold settings of ``size`` bytes in all.

    >>> room = _pprl_file.MAX_JSON - _ROOM_FOR_KEYS
    >>> fits(room), fits(room + 1)
    (True, False)
    """
    return size + _ROOM_FOR_KEYS <= _pprl_file.MAX_JSON


@dataclass(frozen=True)
class Part:
    """One role's part of a bundle, to write.

    ``contents`` has the form that ``read`` returns. ``key`` holds the keys that
    the role needs. The part is locked to the public key in ``owner_key``.
    """

    contents: dict
    key: dict
    owner_key: PprlFile


def write(
    path: Path,
    parts: Iterable[Part],
    *,
    signing_file: PprlFile,
    inputs: Iterable[PprlFile] = (),
) -> None:
    """Write a bundle with ``parts`` to ``path``, signed with ``signing_file``.

    Each part is for a different role, in the same project and bundle set.
    ``inputs`` are the public key files that the bundle was made from, except
    those that its parts are locked to. Raise PprlFileError if a key cannot be
    used.
    """
    parts = list(parts)
    locked = {}
    sites = {part.contents.get("site") for part in parts} - {None}
    for part in parts:
        role = part.contents["role"]
        members = {Member.SETTINGS: _settings(part.contents), Member.KEY: part.key}
        if not _has_key_member(role, members) or role in locked:
            raise ValueError
        locked[role] = (members, part.owner_key)
    first = parts[0].contents
    provenance = {
        "project": first["project"]["id"],
        "bundle_set": first["bundle_set"],
        "site": next(iter(sites), None),
    }
    keys = {f.header["id"]: f for f in (*(p.owner_key for p in parts), *inputs)}
    _pprl_file.write(
        path,
        "bundle",
        {Member.KEY: _locking.lock_bundle(locked, provenance, signing_file)},
        provenance=provenance,
        inputs=list(keys.values()),
    )


def _role(header: dict, settings: object) -> Role | None:
    """Return the role that a part's ``settings`` are for.

    Return None if the settings are not exactly those of the role's part, or if
    a site's part has no site in the ``header``.
    """
    if not (
        isinstance(settings, dict)
        and settings.get("role") in ROLE_KEYS
        and settings.get("output") in OUTPUTS
    ):
        return None
    role = Role(settings["role"])
    stored = stored_keys(role, settings["output"])
    if (
        set(settings) != {"name", "output", "role", *stored}
        or not is_text(settings["name"])
        or (role == Role.SITE and header["site"] is None)
    ):
        return None
    return role


def _has_key_member(role: Role, members: dict) -> bool:
    """Tell whether an opened part's ``members`` hold the keys that its role needs."""
    key = members.get(Member.KEY)
    if not isinstance(key, dict) or not all(is_text(v) for v in key.values()):
        return False
    settings = members[Member.SETTINGS]
    sites = settings.get("sites", [])
    if not isinstance(sites, list):
        return False
    return set(key) == key_members(role, settings["output"], sites)


def _contents(header: dict, members: dict) -> dict | None:
    """Return the contents of an opened part, or None if it is not valid."""
    settings = members.get(Member.SETTINGS)
    role = _role(header, settings)
    if role is None or not _has_key_member(role, members):
        return None
    if not isinstance(settings, dict):  # Never: _role has checked it.
        raise TypeError
    output = settings["output"]
    return {
        "project": {
            "id": header["project"],
            "name": settings["name"],
            "output": output,
        },
        "bundle_set": header["bundle_set"],
        "release": header["release"],
        "role": role,
        **({"site": header["site"]} if role == Role.SITE else {}),
        **{key: settings[key] for key in stored_keys(role, output)},
    }


_NOT_OF_KIND = {"bundle": "not a bundle", "invitation": "not an invitation"}


def _read_kind(path: Path, kind: str) -> tuple[dict, dict]:
    """Read the pprl file of ``kind`` at ``path``, and return its header and members.

    Any build may have written it. Raise BundleError if it is not a complete
    pprl file of ``kind``, and FileNotFoundError if there is no file.
    """
    reason = msg.BUNDLE_REASONS[_NOT_OF_KIND[kind]]
    try:
        pprl_file = _pprl_file.read(path, check_build=False)
    except FileNotFoundError:
        raise
    except OSError, _pprl_file.PprlFileError:
        raise BundleError(reason()) from None
    if pprl_file.header["kind"] != kind:
        raise BundleError(reason())
    return pprl_file.header, pprl_file.members


def _check_invitation_build(header: dict) -> None:
    """Raise BundleError if another build wrote the invitation with ``header``."""
    problem = _builds.other_build(
        _pprl_file.build_of(header),
        header["install"],
        release=msg.BUNDLE_REASONS["release"],
        same_release=msg.BUNDLE_REASONS["same release"],
    )
    if problem is not None:
        raise BundleError(problem)


def read(path: Path, private_key: PprlFile, role: str) -> dict:
    """Open the bundle at ``path``, and return the contents of its part for ``role``.

    ``private_key`` is the role's private key file. It also keeps the
    coordinator's public signing key, which checks the signature. The contents
    are the project (its id, name and output), the bundle set, the release, the
    role and the role's settings. The keys are left out, and the values of the
    settings are not checked.

    Raise BundleError if the bundle is not valid, and FileNotFoundError if there
    is no file. Raise PprlFileError if another build wrote the bundle, or if
    ``private_key`` does not open it.
    """
    header, members = _read_kind(path, "bundle")
    sealed = members.get(Member.KEY)
    if set(members) != {Member.KEY} or not (
        isinstance(sealed, dict)
        and {"locked"} <= set(sealed) <= _SEAL_MEMBERS
        and isinstance(sealed["locked"], dict)
        and sealed["locked"]
    ):
        raise BundleError(msg.BUNDLE_REASONS["not a bundle"]())
    _pprl_file.verify_build(header, display_name(path))
    if str(role) not in sealed["locked"]:
        raise BundleError(msg.BUNDLE_REASONS["other workspace"]())
    opened = _locking.open_bundle(
        _pprl_file.PprlFile(header, path, members), private_key, role
    )
    contents = _contents(header, opened.members)
    if contents is None or contents["role"] != role:
        raise BundleError(msg.BUNDLE_REASONS["not a bundle"]())
    return contents


def _invited_roles(header: dict, settings: dict) -> tuple[Role, ...] | None:
    """Return the roles that an invitation's ``settings`` are for.

    Return None if the roles are not valid, or are not in order. Also return
    None if there is a site in the ``header`` and no site's role, or the
    reverse.
    """
    roles = settings.get("roles")
    if not (
        isinstance(roles, list)
        and roles
        and all(isinstance(role, str) and role in ROLE_KEYS for role in roles)
        and tuple(roles) == ordered_roles(roles)
    ):
        return None
    if (header["site"] is None) == (Role.SITE in roles):
        return None
    return tuple(Role(role) for role in roles)


def read_invitation(path: Path) -> dict:
    """Read the invitation at ``path``, and return its contents.

    The contents are the project (its id, name and output), the roles, the
    coordinator's public signing key, the site or None, and the settings that
    check a site's exports. The values of those settings are not checked.

    Raise BundleError if the invitation is not valid or another build wrote it,
    and FileNotFoundError if there is no file.
    """
    header, members = _read_kind(path, "invitation")
    settings = members.get(Member.SETTINGS)
    not_one = BundleError(msg.BUNDLE_REASONS["not an invitation"]())
    if not isinstance(settings, dict):
        raise not_one
    roles = _invited_roles(header, settings)
    output = settings.get("output")
    if roles is None or output not in OUTPUTS:
        raise not_one
    checks = check_keys(output) if Role.SITE in roles else ()
    if (
        set(settings) != {"name", "output", "roles", "signing", *checks}
        or not is_text(settings["name"])
        or not _locking.is_signing_key(settings["signing"])
    ):
        raise not_one
    _check_invitation_build(header)
    return {
        "project": {
            "id": header["project"],
            "name": settings["name"],
            "output": output,
        },
        "roles": roles,
        "signing": settings["signing"],
        "site": header["site"],
        **{key: settings[key] for key in checks},
    }
