"""Make each role's test keys, and the files that hold them.

Every test owner, a site or a role, has one key pair, always the same. Test bundles and
files are locked to these keys, so a test workspace opens what a test locks to it. The
coordinator and the merge agent also each have one signing key. Keys are in hexadecimal.
"""

import hashlib
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from pprl_kit import _locking, _pprl_file
from pprl_kit._pprl_file import PprlFile, file_name
from pprl_kit._shared import OUTBOX, Member
from pprl_kit._workspace import read as read_workspace
from tests.helpers.project import SITES, SYNTH_SECRET, key_provenance

if TYPE_CHECKING:
    from collections.abc import Sequence


# Each agent's private key: an ML-KEM-768 seed of 64 bytes, and then an X25519 private
# key of 32.
_AGENT_PRIVATE = {"link": bytes([1]) * 96, "merge": bytes([2]) * 96}

# The roles whose key pairs belong to no site.
SITELESS_ROLES = ("link", "merge", "recipient")

_MERGE_SIGNING = bytes([3]) * 32
_COORDINATOR_SIGNING = bytes([4]) * 32


def public_key_of(private: bytes) -> str:
    """Return the public key of ``private``, with its parts in X-Wing's order."""
    mlkem = MLKEM768PrivateKey.from_seed_bytes(private[:64]).public_key()
    x25519 = X25519PrivateKey.from_private_bytes(private[64:]).public_key()
    raw = mlkem.public_bytes_raw() + x25519.public_bytes(Encoding.Raw, PublicFormat.Raw)
    return raw.hex()


def other_public_key() -> str:
    """Return a new public key, which no test owner has."""
    return public_key_of(os.urandom(96))


def unusable_public_key() -> str:
    """Return a public key that reads as a key, but cannot be locked to.

    Its ML-KEM-768 part is a real key's. Its X25519 part is a point that gives every key
    exchange the same result.
    """
    return other_public_key()[: -2 * 32] + "00" * 32


def agent_keys() -> dict[str, str]:
    """Return the agents' public keys, by role, as a site's bundle holds them."""
    return {role: public_key_of(private) for role, private in _AGENT_PRIVATE.items()}


def merge_signing_key() -> str:
    """Return the merge agent's public signing key."""
    return _public_signing(_MERGE_SIGNING)


def coordinator_signing_key() -> str:
    """Return the coordinator's public signing key."""
    return _public_signing(_COORDINATOR_SIGNING)


def _public_signing(private: bytes) -> str:
    """Return the public half of the signing key ``private``."""
    signing = Ed25519PrivateKey.from_private_bytes(private)
    return signing.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


def coordinator_key_file(signing: bytes = _COORDINATOR_SIGNING) -> PprlFile:
    """Return the coordinator's private key file, which is not written to disk.

    ``signing`` replaces the test signing key.
    """
    header = key_provenance() | {
        "kind": "private_key",
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "pprl:coordinator:private_key")),
        "inputs": [],
    }
    path = Path(file_name("private_key", "coordinator"))
    return PprlFile(header, path, {Member.KEY: {"signing": signing.hex()}})


def _owner_private(owner: str) -> bytes:
    """Return ``owner``'s private key."""
    if owner in _AGENT_PRIVATE:
        return _AGENT_PRIVATE[owner]
    return hashlib.sha256(f"pprl test key {owner}".encode()).digest() * 3


def owner_public_key(owner: str) -> str:
    """Return ``owner``'s public key."""
    return public_key_of(_owner_private(owner))


def owner_key_files(owner: str) -> tuple[PprlFile, PprlFile]:
    """Return ``owner``'s private and public key files, not written to disk."""
    site = None if owner in SITELESS_ROLES else owner
    private = {
        "private": _owner_private(owner).hex(),
        "coordinator": coordinator_signing_key(),
    }
    public = {"public": owner_public_key(owner)}
    if owner == "merge":
        private["signing"] = _MERGE_SIGNING.hex()
        public["signing"] = merge_signing_key()
    files = []
    for kind, member in (("private_key", private), ("public_key", public)):
        header = key_provenance(site) | {
            "kind": kind,
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pprl:{owner}:{kind}")),
            "inputs": [],
        }
        files.append(
            PprlFile(header, Path(file_name(kind, owner)), {Member.KEY: member})
        )
    return files[0], files[1]


def public_key_members(*owners: str) -> dict:
    """Return the members of a public key file that has all the ``owners``' keys."""
    return {
        Member.KEY: {
            ("site" if owner not in SITELESS_ROLES else owner): owner_key_files(owner)[
                1
            ].members[Member.KEY]
            for owner in owners
        }
    }


def write_owner_key_pair(folder: Path, owner: str) -> None:
    """Write ``owner``'s key pair in the workspace ``folder``, where pprl init does."""
    folder = Path(folder)
    site = None if owner in SITELESS_ROLES else owner
    public = folder / OUTBOX / "coordinator" / file_name("public_key", owner)
    public.parent.mkdir(parents=True, exist_ok=True)
    _pprl_file.write(
        folder / file_name("private_key", owner),
        "private_key",
        owner_key_files(owner)[0].members,
        provenance=key_provenance(site),
    )
    _pprl_file.write(
        public, "public_key", public_key_members(owner), provenance=key_provenance(site)
    )


def write_site_keys(folder: Path) -> None:
    """Write a site's key pair in its workspace ``folder``."""
    site = read_workspace(folder).site
    assert site is not None  # This is a site's workspace.
    write_owner_key_pair(folder, site)


def agent_private_key(role: str) -> PprlFile:
    """Return an agent's private key file, which is not written to disk."""
    return owner_key_files(role)[0]


def recipient_key_pair(folder: Path) -> Path:
    """Write the recipient's key pair in ``folder``, if it has none.

    Return the path of the public key file.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    public = folder / file_name("public_key", "recipient")
    if not public.exists():
        _pprl_file.write(
            folder / file_name("private_key", "recipient"),
            "private_key",
            owner_key_files("recipient")[0].members,
            provenance=key_provenance(),
        )
        _pprl_file.write(
            public,
            "public_key",
            public_key_members("recipient"),
            provenance=key_provenance(),
        )
    return public


def site_key(secret: str = SYNTH_SECRET) -> dict:
    """Return the ``key`` member of a site's opened bundle, with ``secret``."""
    return {"secret": secret, **agent_keys()}


def link_key(sites: Sequence[str] = SITES) -> dict:
    """Return the ``key`` member of the link agent's opened bundle."""
    return {site: owner_public_key(site) for site in sites}


def merge_key(public_key: Path) -> dict:
    """Return the ``key`` member of the merge agent's opened bundle.

    The public key file at ``public_key`` has one role's key: the recipient's, or
    another that stands in for it.
    """
    key_file = _pprl_file.read(public_key)
    [role] = key_file.members[Member.KEY]
    return {"public": _locking.public_key(_locking.role_key(key_file, role))}


def recipient_key(signing: str | None = None) -> dict:
    """Return the ``key`` member of the recipient's opened bundle.

    ``signing`` replaces the merge agent's public signing key.
    """
    return {"signing": signing or merge_signing_key()}
