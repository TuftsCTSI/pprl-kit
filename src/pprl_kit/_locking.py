"""Lock each file to the one role that may read it, and make the person keys.

Who can open what
-----------------

The coordinator's ``pprl invite`` makes a signing key. Its public half is in every
invitation. ``pprl init`` makes a key pair for each role of every other participant,
before any bundle is written. It keeps the coordinator's public signing key beside each
private key. The merge agent also gets a signing key.

    file       written by  locked to                    signed by
    bundle     bundles     each role of its owner       the coordinator
    hashes     hash        the link agent
    linkage    link        the site that it is for
    tables     pack        the merge agent
    merged     merge       the recipient                the merge agent

So each of these files opens only for the one role that it is for. Each part of a bundle
is for one role. A signature is checked before anything is opened.

The signatures are needed because anyone with a public key can lock a file to it. The
link agent, for example, holds every site's public key, and could lock a bundle to a
site with a secret and agents' keys of their own. The signature shows that the
coordinator made the bundle, or that the merge agent made the merged dataset file. Hash,
linkage and tables files have no signature, so they do not show who made them.

The encryption
--------------

Files are locked with HPKE (RFC 9180) in its base mode, with the hybrid KEM ML-KEM-768 +
X25519 (X-Wing), HKDF-SHA256 and AES-256-GCM. A file locked today stays locked against a
quantum computer later, so long as ML-KEM-768 holds, and against any computer, so long
as X25519 holds. Signatures are Ed25519.

A public key is the ML-KEM-768 public key (1184 bytes) and then the X25519 public key
(32 bytes), as X-Wing lays them out. A private key is the ML-KEM-768 seed (64 bytes) and
then the X25519 private key (32 bytes).

Key files and bundles
---------------------

Each one has a JSON member, ``key``, with its bytes in hexadecimal. A key pair belongs
to no bundle set, so a later set of bundles can use the same keys. Each role has a
private key file of its own. A participant has one public key file, with a public key
for each role. In these examples, the merge agent is also the recipient:

    private_key   coordinator.private_key.pprl
                                            {"signing": "..."}
                  site_a.private_key.pprl   {"private": "...",
                                             "coordinator": "..."}
                  merge.private_key.pprl    {"private": "...",
                                             "coordinator": "...",
                                             "signing": "..."}
    public_key    site_a.public_key.pprl    {"site": {"public": "..."}}
                  merge.public_key.pprl     {"merge": {"public": "...",
                                                       "signing": "..."},
                                             "recipient": {"public": "..."}}
    bundle        site_a.bundle.pprl        {"locked": {"site": "..."},
                                             "signature": "..."}
                  merge.bundle.pprl         {"locked": {"merge": "...",
                                                        "recipient": "..."},
                                             "signature": "..."}

``coordinator`` is the coordinator's public signing key, from the invitation.

A bundle's ``locked`` has a part for each role of its owner. Each part is an HPKE seal,
locked to that role's public key as if a different person had the role. So one role's
private key opens its own part and no other. A part holds the role's ``settings``, and
for these roles a ``key``:

    site_a        {"secret": "...", "link": "...", "merge": "..."}
    link          {"site_a": "...", "site_b": "..."}
    merge         {"public": "..."}
    recipient     {"signing": "..."}

A site gets the project's secret and both agents' public keys. ``pprl bundles`` keeps no
copy of the secret. The link agent gets each site's public key, the merge agent the
recipient's, and the recipient the merge agent's public signing key.

Each seal is bound, by its ``info``, to its role, project, bundle set and site. So it
cannot be passed off as another role's part, or as a part of another project's, bundle
set's or site's bundle. The bundle's signature covers its project, bundle set, site and
every part at once, so no part can be dropped, added or swapped.

Hash, linkage, tables and merged dataset files
----------------------------------------------

These are too large to lock as a bundle is. A random file key encrypts the tables, and
HPKE seals the file key, with each table's rows and columns, in the member
``sealed key``. No table's name can contain a space, so none can clash with this
member's.

The seal is bound, by its ``info``, to the kind of file, project, bundle set, site,
inputs and table names. So no locked file can be passed off as one of another kind, or
as that of another project, bundle set or site.

A table's member is its CSV, compressed with zlib and then encrypted with AES-256-GCM,
CHUNK bytes at a time. A chunk's nonce holds the member's place in the file (4 bytes),
the chunk's place in the member (7 bytes), and whether the chunk is the last (1 byte).
So a chunk that is changed, moved, dropped or added does not decrypt, nor does a member
that is cut short or moved.

A merged dataset file's signature covers the seal and its ``info``. The seal holds the
file key, so no table can be changed without a new seal, which the signature does not
cover.

A small file could hold a table that decompresses to fill the disk. So unlocking stops
once a table grows past a limit.

Group ids and person keys
-------------------------

``pprl link`` gives each group of linked records a random group id, and each record that
it leaves unlinked one of its own. ``pprl hash`` gives a random group id to each patient
who was not hashed, and it never leaves the site. ``pprl pack`` turns each group id into
a person key: its HMAC-SHA256, under a key derived from the secret. Linked records at
different sites have the same group id, so they get the same person key.

Hashing and person keys use separate keys. Each is derived from the project's one secret
with HKDF-SHA256, under a label of its own, and one key does not reveal the other. The
key for person keys is also bound to the project and the bundle set.

What the agents can learn
-------------------------

Separate link and merge agents hold no key that joins their data, even if they work
together. The link agent knows the group id of every hash, and the merge agent knows the
person key of every row. Only the secret turns one into the other, and only the sites
hold it. The same is true of the patients who were not hashed. From a site's numbers of
hashes and person keys, the two agents could count those patients, but the keys do not
show which they are.

The agents could still compare the sites where each group and each person key has
records. A combination of sites that few people share narrows the match, and one that a
single person has gives it away. The values in the tables could narrow it further.

One person who is both agents holds no such key either, but would hold the hashes and
the tables together if both were in the workspace at once. Three things prevent that:

1. ``pprl link`` deletes the hash files and the link agent's private key once it has
   linked.
2. A site cannot pack its tables until its linkage file arrives.
3. ``pprl merge`` refuses to run while a hash file or that key is in the workspace.

pprl cannot tell whether a copy was kept elsewhere.
"""

import contextlib
import hashlib
import hmac
import io
import json
import secrets
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.mlkem import (
    MLKEM768PrivateKey,
    MLKEM768PublicKey,
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.hpke import (
    AEAD,
    KDF,
    KEM,
    MLKEM768X25519PrivateKey,
    MLKEM768X25519PublicKey,
    Suite,
)
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from . import _messages as msg
from . import _pprl_file
from ._io import (
    BLOCK,
    CHUNK_ROWS,
    as_file,
    display_name,
    for_writing,
    for_writing_folder,
    for_writing_together,
    make_folder,
    read_strings_csv,
)
from ._names import TABLE, problems
from ._pprl_file import PprlFileError, Streamed
from ._progress import add_work, advance
from ._shared import SIGNING_ROLE, Member, Role

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
    from typing import BinaryIO

    import pandas as pd

    from ._pprl_file import PprlFile
    from ._working import WorkingFile

_SUITE = Suite(KEM.MLKEM768_X25519, KDF.HKDF_SHA256, AEAD.AES_256_GCM)
# The lengths, in bytes, of the ML-KEM-768 parts, which come first in a key.
_MLKEM_PUBLIC = 1184
_MLKEM_SEED = 64
# The labels of what a bundle's signature, and the seal of each part, are bound to.
_BUNDLE_INFO = b"pprl bundle 2 "
_PART_INFO = b"pprl bundle part 1 "
# The agent who opens each kind of file that a site sends.
AGENT_OF = {"hashes": Role.LINK, "tables": Role.MERGE}
# The label of the ``info`` of each kind of locked file.
_LOCKED_INFO = {
    "hashes": b"pprl hashes 1 ",
    "linkage": b"pprl linkage 1 ",
    "tables": b"pprl tables 1 ",
    "merged": b"pprl merged 1 ",
}
# The label of what is signed. The ``info`` after it starts with a label of its own.
_SIGNED_INFO = b"pprl signature 1 "
_REKEY_INFO = b"pprl rekey 1 "
_GROUP_ID_BYTES = 16  # 128 random bits
# How many bytes of a compressed table each chunk encrypts. The last can be shorter.
CHUNK = BLOCK
_TAG = 16  # The bytes that AES-256-GCM adds to each chunk
_KEY_LENGTH = 32  # The bytes of an AES-256 key
# A table may decompress to at most this many times the encrypted bytes read so far,
# plus the headroom. Every table that pprl locks has a column of random ids, so its CSV
# never compresses this well.
_MAX_RATIO = 100
_HEADROOM = 1 << 30


def write_signing_key(path: Path | str, provenance: dict) -> str:
    """Write the coordinator's private key file, and return its public signing key.

    It holds no key to unlock with, because nothing is locked to the coordinator.
    """
    key = Ed25519PrivateKey.generate()
    signing = key.private_bytes_raw().hex()
    _pprl_file.write(
        path, "private_key", {Member.KEY: {"signing": signing}}, provenance=provenance
    )
    return _raw(key.public_key()).hex()


def write_key_pairs(
    private_paths: Mapping[Role, Path | str],
    public_path: Path | str,
    provenance: dict,
    *,
    coordinator: str,
) -> None:
    """Write a new key pair for each role. Write every file, or none.

    ``private_paths`` has a path for each role's private key. The one file at
    ``public_path`` holds every role's public key. ``coordinator`` is the coordinator's
    public signing key, from the invitation. Each private key file keeps it, to check
    the bundle's signature.
    """
    privates, publics = {}, {}
    for role in private_paths:
        mlkem_key, x25519_key = (
            MLKEM768PrivateKey.generate(),
            X25519PrivateKey.generate(),
        )
        raw = mlkem_key.private_bytes_raw() + x25519_key.private_bytes_raw()
        private = {"private": raw.hex(), "coordinator": coordinator}
        public = {"public": _public_bytes(mlkem_key, x25519_key).hex()}
        if role == SIGNING_ROLE:
            signing_key = Ed25519PrivateKey.generate()
            private["signing"] = signing_key.private_bytes_raw().hex()
            public["signing"] = _raw(signing_key.public_key()).hex()
        privates[role], publics[str(role)] = private, public
    with for_writing_together(*private_paths.values(), public_path):
        for role, path in private_paths.items():
            _pprl_file.write(
                path, "private_key", {Member.KEY: privates[role]}, provenance=provenance
            )
        _pprl_file.write(
            public_path, "public_key", {Member.KEY: publics}, provenance=provenance
        )


def role_key(public_file: PprlFile, role: str) -> PprlFile:
    """Return ``role``'s public key as a public key file of its own.

    Raise PprlFileError if a participant's ``public_file`` has no key for the role.
    """
    keys = public_file.members.get(Member.KEY)
    if not isinstance(keys, dict) or not isinstance(keys.get(str(role)), dict):
        raise PprlFileError(
            msg.KEY_NO_ROLE(
                name=display_name(public_file.path),
                who=msg.owner(role, public_file.header.get("site")),
            )
        )
    return _pprl_file.PprlFile(
        public_file.header, public_file.path, {Member.KEY: keys[str(role)]}
    )


def _raw(public_key: X25519PublicKey | Ed25519PublicKey) -> bytes:
    """Return the bytes of ``public_key``."""
    return public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def _public_bytes(mlkem_key: MLKEM768PrivateKey, x25519_key: X25519PrivateKey) -> bytes:
    """Return the public key of a private key's two parts, as a key file holds it."""
    return mlkem_key.public_key().public_bytes_raw() + _raw(x25519_key.public_key())


def _private_parts(data: bytes) -> tuple[MLKEM768PrivateKey, X25519PrivateKey]:
    """Return the two parts of a private key, or raise ValueError if it is not one."""
    return (
        MLKEM768PrivateKey.from_seed_bytes(data[:_MLKEM_SEED]),
        X25519PrivateKey.from_private_bytes(data[_MLKEM_SEED:]),
    )


def _private_key(data: bytes) -> MLKEM768X25519PrivateKey:
    """Return the key to unlock with, or raise ValueError if ``data`` is not one."""
    return MLKEM768X25519PrivateKey(*_private_parts(data))


def _public_key(data: bytes) -> MLKEM768X25519PublicKey:
    """Return the key to lock to, or raise ValueError if ``data`` is not one."""
    return MLKEM768X25519PublicKey(
        MLKEM768PublicKey.from_public_bytes(data[:_MLKEM_PUBLIC]),
        X25519PublicKey.from_public_bytes(data[_MLKEM_PUBLIC:]),
    )


def _stored_bytes(pprl_file: PprlFile, name: str, member: str = Member.KEY) -> bytes:
    """Return the bytes that ``member`` holds, in hexadecimal, under ``name``.

    Raise PprlFileError if there are none.
    """
    try:
        return bytes.fromhex(pprl_file.members[member][name])
    except KeyError, TypeError, ValueError, AttributeError:
        raise _damaged(pprl_file) from None


def _damaged(pprl_file: PprlFile) -> PprlFileError:
    return PprlFileError(msg.FILE_DAMAGED(name=display_name(pprl_file.path)))


def _bundle_info(header: dict) -> bytes:
    """Return what a bundle's signature is bound to, besides its seals."""
    fields = {key: header[key] for key in ("project", "bundle_set", "site")}
    return _BUNDLE_INFO + json.dumps(fields, sort_keys=True).encode("utf-8")


def _part_info(header: dict, role: str) -> bytes:
    """Return the HPKE ``info`` that the seal of ``role``'s part is bound to."""
    fields = {key: header[key] for key in ("project", "bundle_set", "site")}
    fields["role"] = str(role)
    return _PART_INFO + json.dumps(fields, sort_keys=True).encode("utf-8")


def _parts_data(parts: object) -> bytes:
    """Return the bytes of a bundle's seals that its signature covers.

    The order of ``parts`` does not change them.

    >>> _parts_data({"recipient": "02", "merge": "01"})
    b'{"merge": "01", "recipient": "02"}'
    """
    return json.dumps(parts, sort_keys=True).encode("utf-8")


def public_key(public_file: PprlFile) -> str:
    """Return the public key in ``public_file``, in hexadecimal.

    Raise PprlFileError if it cannot be locked to.
    """
    check_public_key(public_file)
    return _stored_bytes(public_file, "public").hex()


def fingerprint(key_file: PprlFile) -> str:
    """Return the SHA-256 of a role's public key, in hexadecimal.

    It is the same for the role's private key file and its public key file, and reveals
    nothing about the private key. It names the workspace whose ``pprl init`` made the
    key pair. Raise PprlFileError if the file holds no key.
    """
    if key_file.header["kind"] == "private_key":
        try:
            public = _public_bytes(*_private_parts(_stored_bytes(key_file, "private")))
        except ValueError:
            raise _damaged(key_file) from None
    else:
        public = _stored_bytes(key_file, "public")
    return hashlib.sha256(public).hexdigest()


def signing_key(public_file: PprlFile) -> str:
    """Return the merge agent's public signing key, in hexadecimal.

    Raise PprlFileError if ``public_file`` does not hold one.
    """
    try:
        value = bytes.fromhex(public_file.members[Member.KEY]["signing"])
    except KeyError:
        raise PprlFileError(
            msg.KEY_NOT_SIGNING(name=display_name(public_file.path))
        ) from None
    except TypeError, ValueError, AttributeError:
        raise _damaged(public_file) from None
    if not is_signing_key(value.hex()):
        raise _damaged(public_file)
    return value.hex()


def is_signing_key(value: object) -> bool:
    """Tell whether ``value`` is a public signing key, in hexadecimal."""
    if not isinstance(value, str):
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(value))
    except ValueError:
        return False
    return True


def public_signing_key(private_file: PprlFile) -> str:
    """Return the public half of the signing key in ``private_file``, in hexadecimal.

    Raise PprlFileError if the file holds no usable signing key.
    """
    return _raw(_signer(private_file).public_key()).hex()


def lock_bundle(
    parts: Mapping[str, tuple[dict, PprlFile]],
    provenance: dict,
    signing_file: PprlFile,
) -> dict:
    """Lock each part of a bundle to its role's public key, and sign them all.

    ``parts`` has each role's settings and keys, and the public key file to lock them
    to. ``provenance`` is the bundle's project, bundle set and site. ``signing_file`` is
    the coordinator's private key file. Return the bundle's ``key`` member. Raise
    PprlFileError if a file has no usable key.
    """
    signer = _signer(signing_file)
    locked = {}
    for role, (contents, key_file) in parts.items():
        # The members keep their order: a project's fields are listed in order.
        data = json.dumps(contents).encode("utf-8")
        info = _part_info(provenance, role)
        locked[str(role)] = _sealed(key_file, data, info).hex()
    signed = _signed_bytes(_bundle_info(provenance), _parts_data(locked))
    return {"locked": locked, "signature": signer.sign(signed).hex()}


def bundle_roles(bundle_file: PprlFile) -> list[str]:
    """List the roles that a bundle has a part for, before any part is opened.

    Raise PprlFileError if it has no parts.
    """
    key = bundle_file.members.get(Member.KEY)
    locked = key.get("locked") if isinstance(key, dict) else None
    if not (
        isinstance(locked, dict)
        and locked
        and all(isinstance(v, str) for v in locked.values())
    ):
        raise _damaged(bundle_file)
    return list(locked)


def _is_signed_bundle(bundle_file: PprlFile, verifier: Ed25519PublicKey) -> bool:
    """Tell whether ``verifier`` verifies the signature of every part of a bundle.

    Raise PprlFileError if it has no parts.
    """
    bundle_roles(bundle_file)
    locked = bundle_file.members[Member.KEY]["locked"]
    try:
        signature = bytes.fromhex(bundle_file.members[Member.KEY]["signature"])
    except KeyError, TypeError, ValueError, AttributeError:
        return False
    signed = _signed_bytes(_bundle_info(bundle_file.header), _parts_data(locked))
    try:
        verifier.verify(signature, signed)
    except InvalidSignature:
        return False
    return True


def open_bundle(bundle_file: PprlFile, private_file: PprlFile, role: str) -> PprlFile:
    """Check the coordinator's signature of a bundle, and then open ``role``'s part.

    The key that checks the signature is in ``private_file``, the role's private key
    file. Return the bundle with the part's contents as its members.

    Raise PprlFileError if the coordinator did not sign the bundle, or it was changed
    since. Also raise it if the bundle has no part for the role, if the part was locked
    to a different key, or if either file is unusable.
    """
    try:
        private_key = _private_key(_stored_bytes(private_file, "private"))
    except ValueError:
        raise _damaged(private_file) from None
    roles = bundle_roles(bundle_file)
    if not _is_signed_bundle(bundle_file, _verifier(private_file, "coordinator")):
        raise PprlFileError(msg.BUNDLE_NOT_SIGNED(name=display_name(bundle_file.path)))
    if str(role) not in roles:
        raise _damaged(bundle_file)
    info = _part_info(bundle_file.header, role)
    try:
        locked = bytes.fromhex(bundle_file.members[Member.KEY]["locked"][str(role)])
        opened = _SUITE.decrypt(locked, private_key, info=info)
    except InvalidTag, ValueError:
        owner = bundle_file.path.name.partition(".")[0]
        raise PprlFileError(
            msg.BUNDLE_OTHER_KEY(name=display_name(bundle_file.path), owner=owner)
        ) from None
    try:
        members = json.loads(opened.decode("utf-8"))
    except ValueError:
        raise _damaged(bundle_file) from None
    if not (
        isinstance(members, dict)
        and isinstance(members.get(Member.SETTINGS), dict)
        and set(members) <= {Member.SETTINGS, Member.KEY}
        and isinstance(members.get(Member.KEY, {}), dict)
    ):
        raise _damaged(bundle_file)
    return _pprl_file.PprlFile(bundle_file.header, bundle_file.path, members)


def secret_of(site_bundle: PprlFile) -> str:
    """Return the secret in a site's opened bundle.

    Raise PprlFileError if it has none.
    """
    secret = site_bundle.members.get(Member.KEY, {}).get("secret")
    if not isinstance(secret, str) or not secret.isascii():
        raise _damaged(site_bundle)
    return secret


# ---------------------------------------------------------------------------
# Group ids and person keys
# ---------------------------------------------------------------------------


def group_ids(count: int) -> list[str]:
    """Draw ``count`` distinct group ids, in hexadecimal.

    Each is drawn anew from the operating system's randomness, so the ids reveal nothing
    about the groups or their order.

    >>> ids = group_ids(3)
    >>> len(set(ids)), len(ids[0])
    (3, 32)
    """
    drawn: dict[str, None] = {}
    while len(drawn) < count:
        drawn[secrets.token_hex(_GROUP_ID_BYTES)] = None
    return list(drawn)


def rekeying_key(secret: str, provenance: dict) -> bytes:
    """Derive the key that turns group ids into person keys.

    The key is bound to the project and the bundle set in ``provenance``. It is not a
    key that hashes, and does not reveal one, although both come from ``secret``.
    """
    fields = {key: provenance[key] for key in ("project", "bundle_set")}
    info = _REKEY_INFO + json.dumps(fields, sort_keys=True).encode("utf-8")
    return HKDF(algorithm=SHA256(), length=_KEY_LENGTH, salt=None, info=info).derive(
        secret.encode("ascii")
    )


def person_key(key: bytes, group_id: str) -> str:
    """Return the person key of ``group_id``, in hexadecimal.

    ``key`` is from ``rekeying_key``.

    >>> len(person_key(bytes(32), "00" * 16))
    64
    """
    return hmac.digest(key, group_id.encode("ascii"), "sha256").hex()


# ---------------------------------------------------------------------------
# Hash, linkage, tables and merged dataset files
# ---------------------------------------------------------------------------


@dataclass
class Compressed:
    """A table's compressed CSV, in a working file or in memory.

    It can be encrypted any number of times.
    """

    source: WorkingFile | bytes
    rows: int
    columns: list

    @property
    def size(self) -> int:
        """The bytes that the compressed table takes."""
        if isinstance(self.source, bytes):
            return len(self.source)
        return self.source.size

    def reader(self) -> BinaryIO:
        """Open the compressed table to read its bytes."""
        if isinstance(self.source, bytes):
            return io.BytesIO(self.source)
        return as_file(self.source.blocks())


@contextlib.contextmanager
def compressing(file: WorkingFile) -> Generator[Callable[[bytes], object]]:
    """Compress what is written in the block into the working file ``file``.

    Yield the function that writes a part of a table's CSV. The file is whole once the
    block ends.
    """
    compressor = zlib.compressobj(6)
    yield lambda data: file.write(compressor.compress(data))
    file.write(compressor.flush())


def compress_frame(frame: pd.DataFrame) -> Compressed:
    """Compress ``frame``'s CSV in memory, so that it is never on disk unlocked."""
    # pragma: no mutate start, only the size depends on the level, "\n" is the
    # default where the tests run, and any floor above 0 gives a header for no rows
    compressor = zlib.compressobj(6)
    options = {"index": False, "lineterminator": "\n"}
    stop = max(1, len(frame))
    # pragma: no mutate end
    parts = []
    for start in range(0, stop, CHUNK_ROWS):
        rows = frame.iloc[start : start + CHUNK_ROWS]
        text = rows.to_csv(header=start == 0, **options)
        parts.append(compressor.compress(text.encode("utf-8")))
    parts.append(compressor.flush())
    return Compressed(b"".join(parts), len(frame), list(frame.columns))


def write_merged(
    path: Path | str,
    tables: dict[str, Compressed],
    key_file: PprlFile,
    private_file: PprlFile,
    *,
    provenance: dict,
    inputs: Iterable[PprlFile | dict],
) -> dict:
    """Write a merged dataset file, locked to the recipient and signed.

    ``key_file`` is the merge agent's opened bundle, which has the recipient's public
    key. ``private_file`` is the merge agent's private key file, which signs. ``inputs``
    are the files that this one was made from, or their lineage. Return the file's
    header. Raise PprlFileError if a file has no usable key.
    """
    return _write_locked(
        path,
        "merged",
        tables,
        (key_file, "public"),
        provenance=provenance,
        inputs=inputs,
        signer=_signer(private_file),
    )


def write_for_agent(
    path: Path | str,
    kind: str,
    tables: dict[str, Compressed],
    secret_file: PprlFile,
    *,
    provenance: dict,
    inputs: Iterable[PprlFile | dict],
) -> dict:
    """Write a site's file of ``kind``, locked to the agent who opens that kind.

    ``secret_file`` is the site's opened bundle, which has the agents' public keys.
    Return the file's header. Raise PprlFileError if the bundle has no usable key.
    """
    return _write_locked(
        path,
        kind,
        tables,
        (secret_file, AGENT_OF[kind]),
        provenance=provenance,
        inputs=inputs,
    )


def write_linkage(
    path: Path | str,
    linkage: Compressed,
    link_bundle: PprlFile,
    *,
    provenance: dict,
    inputs: Iterable[PprlFile | dict],
) -> dict:
    """Write a site's linkage file, locked to the site in ``provenance``.

    ``link_bundle`` is the link agent's opened bundle, which has each site's public key.
    Return the file's header. Raise PprlFileError if the bundle has no usable key for
    the site.
    """
    return _write_locked(
        path,
        "linkage",
        {Member.LINKAGE: linkage},
        (link_bundle, provenance["site"]),
        provenance=provenance,
        inputs=inputs,
    )


def _write_locked(
    path: Path | str,
    kind: str,
    tables: dict[str, Compressed],
    key: tuple[PprlFile, str],
    *,
    provenance: dict,
    inputs: Iterable[PprlFile | dict],
    signer: Ed25519PrivateKey | None = None,
) -> dict:
    """Write a locked file of ``kind``, and return its header.

    ``key`` is the file that holds the public key to lock to, and the key's name in it.
    If there is a ``signer``, sign the seal.
    """
    lineage = [f.lineage if isinstance(f, _pprl_file.PprlFile) else f for f in inputs]
    bound = {
        "project": provenance["project"],
        "bundle_set": provenance["bundle_set"],
        "site": provenance.get("site"),
        "inputs": lineage,
    }
    file_key = AESGCM.generate_key(bit_length=8 * _KEY_LENGTH)
    sealed = {
        "key": file_key.hex(),
        "tables": [
            {"name": name, "rows": table.rows, "columns": list(table.columns)}
            for name, table in tables.items()
        ],
    }
    key_file, key_name = key
    info = _locked_info(kind, bound, list(tables))
    locked = _sealed(key_file, json.dumps(sealed).encode("utf-8"), info, key_name)
    aead = AESGCM(file_key)
    members: dict = {Member.SEAL: _seal_member(signer, info, locked)}
    # The seal is the first member, at place 0.
    for place, (name, table) in enumerate(tables.items(), start=1):
        size = table.size
        chunks = max(1, -(-size // CHUNK))
        members[name] = Streamed(
            size + _TAG * chunks,
            _encrypted(aead, table, place),
            table.rows,  # pragma: no mutate, only the progress bar counts them
        )
    return _pprl_file.write(path, kind, members, provenance=provenance, inputs=lineage)


def check_public_key(key_file: PprlFile, name: str = "public") -> None:
    """Check that a key in ``key_file`` can be locked to, or raise PprlFileError.

    A site's bundle has the agents' public keys under their roles. Some keys can be read
    but not locked to, so this locks nothing to the key.
    """
    # pragma: no mutate start, any bytes test that the key can be locked to
    nothing = b""
    # pragma: no mutate end
    _sealed(key_file, nothing, nothing, name)


def _sealed(
    key_file: PprlFile, data: bytes, info: bytes, name: str = "public"
) -> bytes:
    """Seal ``data`` with HPKE to the key ``name`` in ``key_file``, bound to ``info``.

    Raise PprlFileError if it is not a usable public key.
    """
    try:
        public_key = _public_key(_stored_bytes(key_file, name))
        return _SUITE.encrypt(data, public_key, info=info)
    except ValueError:
        raise _damaged(key_file) from None


def unlock_merged(
    merged_file: PprlFile,
    private_file: PprlFile,
    key_file: PprlFile,
    folder: Path | str,
) -> dict[str, int]:
    """Unlock a merged dataset file into the new folder ``folder``, a CSV per table.

    First check the merge agent's signature, with the public signing key in
    ``key_file``, the recipient's opened bundle. Then decrypt with ``private_file``. The
    folder appears only once every chunk has decrypted, and every table has the rows and
    columns that were sealed. So a failure leaves nothing. Return each table's rows.

    Raise PprlFileError if the merge agent did not sign the file, if it was changed or
    locked to another key, or if any of the files is unusable.
    """
    _check_signature(merged_file, key_file)
    other_key = msg.MERGED_OTHER_KEY(name=display_name(merged_file.path))
    unlocked = _open_seal(merged_file, private_file, other_key)
    tables = unlocked.tables
    add_work(sum(rows for rows, _columns in tables.values()))
    with for_writing_folder(Path(folder)) as staged:
        make_folder(staged)
        for name in tables:
            path = staged / f"{name}.csv"
            with for_writing(path, binary=True) as out:
                out.writelines(unlocked.blocks(name))
            for frame in unlocked.checked(name, path, CHUNK_ROWS):
                advance(len(frame))
    return {name: rows for name, (rows, _columns) in tables.items()}


def check_signer(private_file: PprlFile) -> None:
    """Check that ``private_file`` has a usable signing key, or raise PprlFileError."""
    _signer(private_file)


def check_verifier(key_file: PprlFile) -> None:
    """Check that the recipient's ``key_file`` has a usable public signing key.

    Raise PprlFileError if it does not.
    """
    _verifier(key_file)


def _signer(private_file: PprlFile) -> Ed25519PrivateKey:
    """Return the signing key in ``private_file``.

    Raise PprlFileError if it has no usable one.
    """
    try:
        return Ed25519PrivateKey.from_private_bytes(
            _stored_bytes(private_file, "signing")
        )
    except ValueError:
        raise _damaged(private_file) from None


def _verifier(key_file: PprlFile, name: str = "signing") -> Ed25519PublicKey:
    """Return the public signing key under ``name`` in ``key_file``.

    A recipient's bundle has the merge agent's under ``signing``. A private key file has
    the coordinator's under ``coordinator``. Raise PprlFileError if there is no usable
    one.
    """
    try:
        return Ed25519PublicKey.from_public_bytes(_stored_bytes(key_file, name))
    except ValueError:
        raise _damaged(key_file) from None


def _signed_bytes(info: bytes, locked: bytes) -> bytes:
    """Return the bytes to sign, for the seal ``locked`` and its ``info``.

    The length of ``info`` comes before it, so that no two pairs sign the same.

    >>> _signed_bytes(b"ab", b"c")[-11:].hex()
    '0000000000000002616263'
    """
    return _SIGNED_INFO + _big_endian(len(info), 8) + info + locked


def _big_endian(number: int, size: int) -> bytes:
    """Write ``number`` in ``size`` bytes, the most significant first.

    >>> _big_endian(258, 3).hex()
    '000102'
    """
    return number.to_bytes(size, "big")  # pragma: no mutate, also the default


def _seal_member(signer: Ed25519PrivateKey | None, info: bytes, locked: bytes) -> dict:
    """Return the ``sealed key`` member, with a signature if there is a ``signer``."""
    member = {"locked": locked.hex()}
    if signer is not None:
        member["signature"] = signer.sign(_signed_bytes(info, locked)).hex()
    return member


def _is_signed(pprl_file: PprlFile, info: bytes, verifier: Ed25519PublicKey) -> bool:
    """Tell whether ``verifier`` verifies the signature of ``pprl_file``'s seal.

    ``info`` is what the seal is bound to. Raise PprlFileError if the file is signed but
    has no seal.
    """
    try:
        signature = bytes.fromhex(pprl_file.members[Member.SEAL]["signature"])
    except KeyError, TypeError, ValueError, AttributeError:
        return False
    try:
        locked = _stored_bytes(pprl_file, "locked", Member.SEAL)
        verifier.verify(signature, _signed_bytes(info, locked))
    except InvalidSignature:
        return False
    return True


def _check_signature(merged_file: PprlFile, key_file: PprlFile) -> None:
    """Check the merge agent's signature of ``merged_file``.

    Raise PprlFileError if it is missing or wrong, or if ``key_file``, the recipient's
    bundle, is unusable.
    """
    verifier = _verifier(key_file)
    header = merged_file.header
    names = [m["name"] for m in header["members"] if m["type"] == "locked"]
    info = _locked_info(header["kind"], header, names)
    if not _is_signed(merged_file, info, verifier):
        raise PprlFileError(msg.MERGED_NOT_SIGNED(name=display_name(merged_file.path)))


@dataclass(frozen=True)
class Unlocked:
    """A locked file's tables, decrypted in memory each time they are read.

    ``tables`` has each table's rows and columns, as they were sealed, because the
    header does not give them. ``places`` has each table's place in the file.
    """

    file: PprlFile
    aead: AESGCM
    places: dict[str, int]
    tables: dict[str, tuple[int, list]]

    def blocks(self, name: str) -> Generator[bytes]:
        """Decrypt and decompress the table ``name``, a block of its CSV at a time.

        The table is whole only once every block has been read. Raise PprlFileError if a
        chunk does not decrypt, the table is not whole, or it grows past the limit.
        """
        damaged = _damaged(self.file)
        decompressor = zlib.decompressobj()
        read, grown = 0, 0

        def within_limit(block: bytes) -> bytes:
            nonlocal grown
            grown += len(block)
            if grown > _MAX_RATIO * read + _HEADROOM:
                name = display_name(self.file.path)
                raise PprlFileError(msg.FILE_TOO_LARGE(name=name))
            return block

        with contextlib.closing(self.file.blocks(name, CHUNK + _TAG)) as pieces:
            piece, counter = next(pieces, None), 0
            if piece is None:
                raise damaged
            try:
                while piece is not None:
                    following = next(pieces, None)
                    nonce = _nonce(self.places[name], counter, last=following is None)
                    data = self.aead.decrypt(nonce, piece, None)
                    read += len(piece)
                    while data:
                        yield within_limit(decompressor.decompress(data, BLOCK))
                        data = decompressor.unconsumed_tail
                    piece, counter = following, counter + 1
                yield within_limit(decompressor.flush())
            except InvalidTag, zlib.error:
                raise damaged from None
        if not decompressor.eof or decompressor.unused_data:
            raise damaged

    def chunks(self, name: str, chunk_rows: int) -> Generator[pd.DataFrame]:
        """Read the table ``name``, up to ``chunk_rows`` rows at a time, as strings.

        A table with no rows yields one empty DataFrame. The table is whole, and as it
        was sealed, only once every chunk has been read. Raise PprlFileError if it is
        not.
        """
        with contextlib.closing(self.blocks(name)) as blocks:
            yield from self.checked(name, as_file(blocks), chunk_rows)

    def checked(
        self, name: str, source: Path | BinaryIO, chunk_rows: int
    ) -> Generator[pd.DataFrame]:
        """Read the table ``name`` from its CSV, ``source``, as ``chunks`` does."""
        damaged = _damaged(self.file)
        rows, columns = self.tables[name]
        found = 0
        try:
            # A CSV without even a header row fails to read.
            for frame in read_strings_csv(source, chunksize=chunk_rows):
                if list(frame.columns) != columns:
                    raise damaged
                found += len(frame)
                yield frame
        except ValueError, UnicodeDecodeError:  # pandas' ParserError is a ValueError
            raise damaged from None
        if found != rows:
            raise damaged

    def frame(self, name: str) -> pd.DataFrame:
        """Read the whole table ``name``, as a DataFrame of strings.

        Raise PprlFileError as ``chunks`` does.
        """
        import pandas as pd  # noqa: PLC0415 (slow to load)

        add_work(self.tables[name][0])
        frames = []
        for frame in self.chunks(name, CHUNK_ROWS):
            frames.append(frame)
            advance(len(frame))
        return pd.concat(frames)


def unlock_for_agent(locked_file: PprlFile, private_file: PprlFile) -> Unlocked:
    """Open a hash file or a tables file with its agent's ``private_file``.

    The tables are decrypted only as they are read, and never written to disk. Raise
    PprlFileError if the file was locked to another key, if its seal was changed, or if
    either file is unusable.
    """
    header = locked_file.header
    other_key = msg.AGENT_OTHER_KEY(
        name=display_name(locked_file.path),
        site=header["site"],
        file=msg.FILE_KINDS[header["kind"]],
    )
    return _open_seal(locked_file, private_file, other_key)


def unlock_hashes(hash_file: PprlFile, private_file: PprlFile) -> pd.DataFrame:
    """Decrypt a hash file with the link agent's ``private_file``.

    Raise PprlFileError if the file was locked to another key, if it was changed, or if
    either file is unusable.
    """
    return unlock_for_agent(hash_file, private_file).frame(Member.HASHES)


def unlock_linkage(linkage_file: PprlFile, private_file: PprlFile) -> pd.DataFrame:
    """Decrypt a linkage file with its site's ``private_file``.

    Raise PprlFileError if the file was locked to another key, if it was changed, or if
    either file is unusable.
    """
    other_key = msg.LINKAGE_OTHER_KEY(
        name=display_name(linkage_file.path), site=linkage_file.header["site"]
    )
    return _open_seal(linkage_file, private_file, other_key).frame(Member.LINKAGE)


def _open_seal(
    locked_file: PprlFile, private_file: PprlFile, other_key: str
) -> Unlocked:
    """Open the seal of ``locked_file`` with the private key in ``private_file``.

    ``other_key`` is the message for a file that was locked to another key.
    """
    try:
        private_key = _private_key(_stored_bytes(private_file, "private"))
    except ValueError:
        raise _damaged(private_file) from None
    header = locked_file.header
    places = {
        described["name"]: place
        for place, described in enumerate(header["members"])
        if described["type"] == "locked"
    }
    locked = _stored_bytes(locked_file, "locked", Member.SEAL)
    try:
        opened = _SUITE.decrypt(
            locked,
            private_key,
            info=_locked_info(header["kind"], header, list(places)),
        )
    except InvalidTag, ValueError:
        raise PprlFileError(other_key) from None
    file_key, tables = _seal_contents(opened, list(places), locked_file)
    return Unlocked(locked_file, AESGCM(file_key), places, tables)


def _locked_info(kind: str, header: dict, tables: list[str]) -> bytes:
    """Return the HPKE ``info`` that a locked file's seal is bound to.

    It has the names of the file's ``tables``, in order. A merged dataset file has no
    site.
    """
    fields = {key: header[key] for key in ("project", "bundle_set", "site", "inputs")}
    fields["tables"] = tables
    text = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return _LOCKED_INFO[kind] + text.encode("utf-8")


def _nonce(place: int, counter: int, *, last: bool) -> bytes:
    """Return the nonce of a chunk of the member at ``place`` in its file.

    >>> _nonce(1, 2, last=True).hex()
    '000000010000000000000201'
    """
    return _big_endian(place, 4) + _big_endian(counter, 7) + bytes([last])


def _encrypted(aead: AESGCM, table: Compressed, place: int) -> Iterator[bytes]:
    """Encrypt ``table`` as the member at ``place``, a chunk at a time.

    An empty table is one empty chunk, so every member has a last chunk.
    """
    with table.reader() as fh:
        block, counter = fh.read(CHUNK), 0
        while True:
            following = fh.read(CHUNK)
            last = not following
            yield aead.encrypt(_nonce(place, counter, last=last), block, None)
            if last:
                return
            block, counter = following, counter + 1


def _seal_contents(
    opened: bytes, names: list[str], locked_file: PprlFile
) -> tuple[bytes, dict[str, tuple[int, list]]]:
    """Return the file key, and each table's rows and columns, from the opened seal.

    Raise PprlFileError unless the tables are those that the header names, in its order.
    Each name must be safe as a file's name.
    """
    damaged = _damaged(locked_file)
    try:
        sealed = json.loads(opened.decode("utf-8"))
        file_key = bytes.fromhex(sealed["key"])
        tables = {
            entry["name"]: (entry["rows"], entry["columns"])
            for entry in sealed["tables"]
        }
        listed = [entry["name"] for entry in sealed["tables"]]
    except KeyError, TypeError, ValueError, AttributeError:
        raise damaged from None
    if len(file_key) != _KEY_LENGTH or listed != names or any(problems(names, TABLE)):
        raise damaged
    for rows, columns in tables.values():
        if not (
            type(rows) is int
            and rows >= 0
            and isinstance(columns, list)
            and all(isinstance(column, str) for column in columns)
        ):
            raise damaged
    return file_key, tables
