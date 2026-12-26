"""Make each role's test keys, and the files that hold them."""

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


# The bytes of each agent's private key in a test: an ML-KEM-768 seed of 64
# bytes, then an X25519 private key of 32.
_AGENT_PRIVATE = {"link": bytes([1]) * 96, "merge": bytes([2]) * 96}

# The roles whose key pairs belong to no site.
SITELESS_ROLES = ("link", "merge", "recipient")

# The bytes of the merge agent's signing key in a test.
_MERGE_SIGNING = bytes([3]) * 32

# The bytes of the coordinator's signing key in a test.
_COORDINATOR_SIGNING = bytes([4]) * 32


def public_key_of(private: bytes) -> str:
    """Return the public key of the private key bytes ``private``, in hexadecimal.

    ``private`` is an ML-KEM-768 seed then an X25519 private key, and the
    public key is their public keys in the same order, as X-Wing lays them
    out.
    """
    mlkem = MLKEM768PrivateKey.from_seed_bytes(private[:64]).public_key()
    x25519 = X25519PrivateKey.from_private_bytes(private[64:]).public_key()
    raw = mlkem.public_bytes_raw() + x25519.public_bytes(Encoding.Raw, PublicFormat.Raw)
    return raw.hex()


def other_public_key() -> str:
    """Return a new public key, of no role in a test, in hexadecimal."""
    return public_key_of(os.urandom(96))


def unusable_public_key() -> str:
    """Return a public key, in hexadecimal, that reads as a key but can't be locked to.

    Its ML-KEM-768 part is a real key's, but its X25519 part is a point that
    every key exchange would agree on.
    """
    return other_public_key()[: -2 * 32] + "00" * 32


def agent_keys() -> dict[str, str]:
    """Return the agents' public keys, by role, in hexadecimal.

    These are the keys that a test's site bundles hold beside the secret.
    """
    return {role: public_key_of(private) for role, private in _AGENT_PRIVATE.items()}


def merge_signing_key() -> str:
    """Return the merge agent's public signing key in a test, in hexadecimal.

    It verifies what the merge agent's test private key signs (see
    agent_private_key).
    """
    return _public_signing(_MERGE_SIGNING)


def coordinator_signing_key() -> str:
    """Return the coordinator's public signing key in a test, in hexadecimal.

    It verifies every bundle a test writes (see coordinator_key_file).
    """
    return _public_signing(_COORDINATOR_SIGNING)


def _public_signing(private: bytes) -> str:
    """Return the public half of the signing key ``private``, in hexadecimal."""
    signing = Ed25519PrivateKey.from_private_bytes(private)
    return signing.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


def coordinator_key_file(signing: bytes = _COORDINATOR_SIGNING) -> PprlFile:
    """Return the coordinator's private key file of a test, though unwritten.

    It holds the signing key ``signing``: by default, the one whose public
    half every test role's private key file keeps (see owner_key_files).
    """
    header = key_provenance() | {
        "kind": "private_key",
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "pprl:coordinator:private_key")),
        "inputs": [],
    }
    path = Path(file_name("private_key", "coordinator"))
    return PprlFile(header, path, {Member.KEY: {"signing": signing.hex()}})


def _owner_private(owner: str) -> bytes:
    """Return the bytes of ``owner``'s private key in a test.

    The agents' are fixed (see _AGENT_PRIVATE), and every other owner's is
    made from its name, so each test owner has a key of its own.
    """
    if owner in _AGENT_PRIVATE:
        return _AGENT_PRIVATE[owner]
    return hashlib.sha256(f"pprl test key {owner}".encode()).digest() * 3


def owner_public_key(owner: str) -> str:
    """Return the test public key of ``owner``, a site or role, in hexadecimal."""
    return public_key_of(_owner_private(owner))


def owner_key_files(owner: str) -> tuple[PprlFile, PprlFile]:
    """Return ``owner``'s test key pair, as read, though unwritten: (private, public).

    The private key keeps the test coordinator's public signing key. The
    merge agent's also holds the test signing key (see merge_signing_key).
    """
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
    """Return the members of a participant's public key file, as pprl init writes it.

    The participant holds the role of each of ``owners``, each a site or a
    role, and the file holds each one's test public key, by role (see
    owner_key_files).
    """
    return {
        Member.KEY: {
            ("site" if owner not in SITELESS_ROLES else owner): owner_key_files(owner)[
                1
            ].members[Member.KEY]
            for owner in owners
        }
    }


def write_owner_key_pair(folder: Path, owner: str) -> None:
    """Write ``owner``'s test key pair in the workspace ``folder``, as init names it.

    The private key is in the folder and the public key file in
    outbox/coordinator/ (see owner_key_files).
    """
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


def write_agent_key_pair(folder: Path, role: str) -> None:
    """Write an agent's key pair in its workspace ``folder``, as pprl init names it.

    Its private key is the one whose public key a test's site bundles hold
    (see agent_keys), so the agent unlocks what a test site locks to it.
    The merge agent's pair also holds a signing key.
    """
    write_owner_key_pair(folder, role)


def write_site_keys(folder: Path) -> None:
    """Give a site's workspace the key pair that pprl init gives it.

    These are, in ``folder``: the private key, and the public key in
    outbox/coordinator/. They are the site's test keys (see
    owner_key_files), so the site opens what a test locks to it.
    """
    site = read_workspace(folder).site
    assert site is not None  # This is a site's workspace.
    write_owner_key_pair(folder, site)


def agent_private_key(role: str) -> PprlFile:
    """Return an agent's private key file of a test, as read, though unwritten.

    Its public key is the one a test's site bundles hold for the agent of
    ``role`` (see agent_keys). The merge agent's also holds its signing key
    (see merge_signing_key).
    """
    return owner_key_files(role)[0]


def recipient_key_pair(folder: Path) -> Path:
    """Write the recipient's test key pair in ``folder``, once, as pprl init names it.

    It is the recipient's test key pair (see owner_key_files), so the
    recipient's workspace opens its bundle with it. Return the path of the
    public key file.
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
    """Return a site's opened bundle's ``key`` member, as pprl bundles makes it.

    It holds ``secret``, with the test agents' keys (see agent_keys).
    """
    return {"secret": secret, **agent_keys()}


def link_key(sites: Sequence[str] = SITES) -> dict:
    """Return the link agent's opened bundle's ``key`` member, as pprl bundles makes it.

    It holds each of ``sites``' test public keys (see owner_public_key).
    """
    return {site: owner_public_key(site) for site in sites}


def merge_key(public_key: Path) -> dict:
    """Return the merge agent's bundle's ``key`` member, as pprl bundles makes it.

    It holds the recipient's public key, from the public key file at
    ``public_key``, which holds one role's key: the recipient's, or another
    that stands in for it.
    """
    key_file = _pprl_file.read(public_key)
    [role] = key_file.members[Member.KEY]
    return {"public": _locking.public_key(_locking.role_key(key_file, role))}


def recipient_key(signing: str | None = None) -> dict:
    """Return the recipient's bundle's ``key`` member, as pprl bundles makes it.

    It holds the public signing key ``signing``, in hexadecimal: by default
    the test merge agent's (see merge_signing_key).
    """
    return {"signing": signing or merge_signing_key()}
