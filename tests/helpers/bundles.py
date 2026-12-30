"""Write and open a test project's invitations and bundles.

By default, a bundle has the test project, bundle set, settings and keys. Each is locked
to its owner's test key, and signed with the coordinator's.
"""

from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from pprl_kit import _coordinator_files, _locking, _pprl_file
from pprl_kit._pprl_file import PprlFile, file_name
from pprl_kit._shared import DISTRIBUTION, OUTBOX, Member
from pprl_kit._workspace import read as read_workspace
from tests.helpers.keys import (
    SITELESS_ROLES,
    agent_private_key,
    coordinator_key_file,
    link_key,
    merge_key,
    owner_key_files,
    owner_public_key,
    recipient_key,
    recipient_key_pair,
    site_key,
)
from tests.helpers.project import (
    PROJECT_SETTINGS,
    SITES,
    SYNTH_SECRET,
    TEST_PROJECT,
    TEST_SET,
    key_provenance,
    role_settings,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _default_key(role: str, sites: object) -> dict:
    """Return the test ``key`` member of ``role``'s opened bundle.

    If they are given, the link agent's has a key for each of ``sites``.
    """
    if role == "site":
        return site_key()
    if role == "link":
        return link_key(sites if isinstance(sites, list) else SITES)
    if role == "merge":
        return {"public": owner_public_key("recipient")}
    return recipient_key()


def bundle_contents(role: str, site: str | None = None, **settings: object) -> dict:
    """Return the settings of ``role``'s part of a test bundle, before it is locked.

    ``settings`` replace any of the test settings.
    """
    return {
        "project": {
            "id": TEST_PROJECT,
            "name": PROJECT_SETTINGS["name"],
            "output": PROJECT_SETTINGS["output"],
        },
        "bundle_set": TEST_SET,
        "release": version(DISTRIBUTION),
        "role": role,
        **role_settings(role, site),
        **settings,
    }


def write_combined_bundle(folder: Path, keys: dict[str, dict]) -> Path:
    """Write the bundle of a workspace that has several roles, and return its path.

    ``keys`` has each role's ``key`` member. Each part is locked to the role's key in
    the workspace's own public key file.
    """
    marker = read_workspace(folder)
    assert marker.bundle_name is not None  # No coordinator holds other roles.
    public = _pprl_file.read(
        Path(folder) / OUTBOX / "coordinator" / file_name("public_key", marker.name)
    )
    path = Path(folder) / marker.bundle_name
    _coordinator_files.write(
        path,
        [
            _coordinator_files.Part(
                bundle_contents(role), key, _locking.role_key(public, role)
            )
            for role, key in keys.items()
        ],
        signing_file=coordinator_key_file(),
    )
    return path


def invited_folder(folder: Path, roles: Sequence[str], name: str) -> Path:
    """Make the folder ``folder``, with an invitation for one person with ``roles``.

    ``name`` is the name in the invitation's file name. Return the folder.
    """
    folder.mkdir(parents=True)
    _coordinator_files.write_invitation(
        folder / _coordinator_files.invitation_name(name),
        {
            "project": {
                "id": TEST_PROJECT,
                "name": PROJECT_SETTINGS["name"],
                "output": PROJECT_SETTINGS["output"],
            },
            "roles": list(roles),
            "signing": _locking.public_signing_key(coordinator_key_file()),
        },
    )
    return folder


def write_bundle_file(
    path: Path,
    role: str,
    key: dict | None = None,
    *,
    site: str | None = None,
    owner_key: PprlFile | None = None,
    **settings: object,
) -> dict:
    """Write ``role``'s bundle at ``path``, and return its contents.

    ``settings``, ``key`` and ``owner_key``, the public key file to lock it to, replace
    the test ones.
    """
    contents = bundle_contents(role, site, **settings)
    owner = site or role
    if owner_key is None:
        owner_key = owner_key_files(owner)[1]
    key = _default_key(role, contents.get("sites")) if key is None else key
    _coordinator_files.write(
        Path(path),
        [_coordinator_files.Part(contents, key, owner_key)],
        signing_file=coordinator_key_file(),
    )
    return contents


def write_bundle(
    folder: Path,
    key: dict | None = None,
    secret: str = SYNTH_SECRET,
    /,
    **settings: object,
) -> dict:
    """Write the bundle for the workspace ``folder``, and return its contents.

    It replaces any bundle already there, and is locked to the workspace's own public
    key. ``settings`` and ``key`` replace the test ones. For a site, ``secret`` replaces
    the test secret. For a merge agent, the recipient's key pair is made in the folder's
    keys/ folder.
    """
    marker = read_workspace(folder)
    folder = Path(folder)
    assert marker.bundle_name is not None  # Every role here has a bundle.
    path = folder / marker.bundle_name
    [role] = marker.roles  # A test bundle is for one role.
    if key is None and role == "site":
        key = site_key(secret)
    elif key is None and role == "merge":
        key = merge_key(recipient_key_pair(folder / "keys"))
    public = folder / OUTBOX / "coordinator" / file_name("public_key", marker.name)
    path.unlink(missing_ok=True)
    return write_bundle_file(
        path,
        role,
        key,
        site=marker.site,
        owner_key=_locking.role_key(_pprl_file.read(public), role),
        **settings,
    )


def write_link_keys(folder: Path, sites: Sequence[str] = SITES) -> None:
    """Write the link agent's private key and bundle in ``folder``, if it has none."""
    private_key = Path(folder) / file_name("private_key", "link")
    if not private_key.exists():
        _pprl_file.write(
            private_key,
            "private_key",
            agent_private_key("link").members,
            provenance=key_provenance(),
        )
    bundle = Path(folder) / _coordinator_files.bundle_name("link")
    if not bundle.exists():
        write_bundle_file(bundle, "link", sites=list(sites))


def owner_role(owner: str) -> str:
    """Return the role of ``owner``, which is a site or a role."""
    return owner if owner in SITELESS_ROLES else "site"


def open_test_bundle(path: Path, owner: str) -> PprlFile:
    """Open ``owner``'s part of the bundle at ``path``, with its members as locked."""
    return _locking.open_bundle(
        _pprl_file.read(path), owner_key_files(owner)[0], owner_role(owner)
    )


def read_test_bundle(path: Path, owner: str) -> dict:
    """Read the contents of ``owner``'s bundle at ``path``, as a command does."""
    return _coordinator_files.read(
        Path(path), owner_key_files(owner)[0], owner_role(owner)
    )


def recipient_bundle(signing: str | None = None) -> PprlFile:
    """Return the recipient's opened bundle, which is not written to disk.

    ``signing`` replaces the merge agent's public signing key, in hexadecimal.
    """
    return PprlFile(
        {},
        Path(_coordinator_files.bundle_name("recipient")),
        {Member.KEY: recipient_key(signing)},
    )
