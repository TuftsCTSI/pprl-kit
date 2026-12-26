"""Write and open a test project's invitations and bundles."""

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

    It holds what _coordinator_files.key_members says.

    The link agent's holds a key for each of ``sites``, and the merge agent's
    the test recipient's public key.
    """
    if role == "site":
        return site_key()
    if role == "link":
        return link_key(sites if isinstance(sites, list) else SITES)
    if role == "merge":
        return {"public": owner_public_key("recipient")}
    return recipient_key()


def bundle_contents(role: str, site: str | None = None, **settings: object) -> dict:
    """Return the opened settings of ``role``'s part of a test bundle.

    They are the role's test settings, for ``site`` if a site's, with
    ``settings`` replacing any of them, in the test project and bundle set
    unless ``settings`` give another.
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
    """Write the bundle of the combined workspace ``folder``, as pprl bundles would.

    It has a part for each role in ``keys``, holding the role's test
    settings and its ``key`` member from ``keys``, locked to the role's key
    in the workspace's public key file. It is signed with the coordinator's
    test key. Return its path.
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
    """Put in the new folder ``folder`` an invitation for one person with ``roles``.

    It is as pprl invite writes it, named ``name``, for the test project.
    Return the folder.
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
    """Write ``role``'s bundle at ``path``, as pprl bundles would.

    The bundle holds the role's test settings, for ``site`` if a site's,
    with ``settings`` replacing any of them, and ``key`` as its ``key``
    member: by default, the role's test keys (see _default_key). It is
    signed with the coordinator's test key (see coordinator_key_file), and
    locked to the public key file ``owner_key``, by default the owner's test
    key (see owner_key_files). It belongs to the test project and
    bundle set, unless ``settings`` give another. Return its contents.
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
    """Write the bundle for the workspace ``folder``, as pprl bundles would.

    The bundle holds the role's test settings, with ``settings`` replacing
    any of them, in place of any bundle already there, locked to the
    workspace's public key in its outbox. Its ``key`` member is ``key``, or
    else what pprl bundles gives the role: for a site, ``secret`` with the
    test agents' keys; for the link agent, the test sites' public keys; for
    the merge agent, the public key of a recipient's key pair made in the
    folder's keys/ folder; for the recipient, the test merge agent's public
    signing key. Return its contents.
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
    """Write what link opens in ``folder``, unless it is there already.

    This is the link agent's test private key, and its bundle for ``sites``.
    """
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
    """Return the role of ``owner``, a site or a role, in a test: a site's is "site"."""
    return owner if owner in SITELESS_ROLES else "site"


def open_test_bundle(path: Path, owner: str) -> PprlFile:
    """Open ``owner``'s part of the bundle at ``path`` with the owner's test key.

    Return it with its members as they were locked (see _locking.open_bundle).
    """
    return _locking.open_bundle(
        _pprl_file.read(path), owner_key_files(owner)[0], owner_role(owner)
    )


def read_test_bundle(path: Path, owner: str) -> dict:
    """Read ``owner``'s bundle at ``path``, opened with the owner's test private key.

    Return its contents, as _coordinator_files.read gives them.
    """
    return _coordinator_files.read(
        Path(path), owner_key_files(owner)[0], owner_role(owner)
    )


def recipient_bundle(signing: str | None = None) -> PprlFile:
    """Return the recipient's opened bundle of a test, though unwritten.

    Its ``key`` member holds the public signing key ``signing``, in
    hexadecimal: by default the test merge agent's (see merge_signing_key).
    """
    return PprlFile(
        {},
        Path(_coordinator_files.bundle_name("recipient")),
        {Member.KEY: recipient_key(signing)},
    )
