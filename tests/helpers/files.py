"""Write and read a test project's hash, linkage, prepared and tables files.

By default, each file is locked to its reader's test public key, and is unlocked with
the matching private key. A key given as text is in hexadecimal.
"""

import json
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from pprl_kit import _link, _locking, _pprl_file
from pprl_kit._pprl_file import PprlFile, file_name
from pprl_kit._shared import GROUP_ID, PERSON_KEY, STUDY_ID, Member
from pprl_kit._workspace import read as read_workspace
from tests.helpers.keys import (
    agent_keys,
    agent_private_key,
    owner_key_files,
    owner_public_key,
)
from tests.helpers.project import (
    SITES,
    SYNTH_ID,
    SYNTH_SECRET,
    linkage_names,
    provenance,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


# How a pprl file writes the length of a part.
_LENGTH = struct.Struct(">Q")


def workspace_provenance(folder: Path) -> dict:
    """Return the provenance of the files that a command writes in ``folder``."""
    marker = read_workspace(folder)
    assert marker.bundle_name is not None  # Every role here has a bundle.
    header = _pprl_file.read_header(Path(folder) / marker.bundle_name)
    return {
        "project": marker.project,
        "bundle_set": header["bundle_set"],
        "site": marker.site,
    }


def write_for_agent(
    path: Path,
    kind: str,
    tables: dict[str, pd.DataFrame],
    *,
    provenance: dict,
    inputs: Sequence[PprlFile | dict] = (),
    key: str | None = None,
) -> None:
    """Write a site's file of ``kind`` with ``tables``, locked to its agent.

    ``key`` replaces the agent's public key.
    """
    path = Path(path)
    role = _locking.AGENT_OF[kind]
    secret_file = PprlFile({}, path, {Member.KEY: {role: key or agent_keys()[role]}})
    _locking.write_for_agent(
        path,
        kind,
        {name: _locking.compress_frame(rows) for name, rows in tables.items()},
        secret_file,
        provenance=provenance,
        inputs=list(inputs),
    )


def write_locked_hashes(
    path: Path,
    rows: pd.DataFrame,
    *,
    provenance: dict,
    inputs: Sequence[PprlFile | dict] = (),
    link_key: str | None = None,
) -> None:
    """Write a hash file with ``rows`` at ``path``, as pprl hash writes it.

    ``link_key`` replaces the link agent's public key.
    """
    write_for_agent(
        path,
        "hashes",
        {Member.HASHES: rows},
        provenance=provenance,
        inputs=inputs,
        key=link_key,
    )


def hash_rows(hash_file: PprlFile) -> pd.DataFrame:
    """Return the rows of ``hash_file``."""
    return _locking.unlock_hashes(hash_file, agent_private_key("link"))


def read_hashes(path: Path) -> pd.DataFrame:
    """Return the rows of the hash file at ``path``."""
    return hash_rows(_pprl_file.read(path))


def sent_hashes(folder: Path) -> PprlFile:
    """Read the hash file in the outbox of a site's workspace."""
    site = read_workspace(folder).site
    return _pprl_file.read(Path(folder) / "outbox" / "link" / file_name("hashes", site))


def write_locked_tables(
    path: Path,
    tables: dict[str, pd.DataFrame],
    *,
    provenance: dict,
    inputs: Sequence[PprlFile | dict] = (),
    merge_key: str | None = None,
) -> None:
    """Write a tables file with ``tables`` at ``path``, as pprl pack writes it.

    ``merge_key`` replaces the merge agent's public key.
    """
    write_for_agent(
        path,
        "tables",
        tables,
        provenance=provenance,
        inputs=inputs,
        key=merge_key,
    )


def packed_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Return the tables in the tables file at ``path``, by name."""
    unlocked = _locking.unlock_for_agent(
        _pprl_file.read(path), agent_private_key("merge")
    )
    return {name: unlocked.frame(name) for name in unlocked.tables}


def linked_records(
    linkage_files: list[PprlFile], private_keys: dict[str, PprlFile] | None = None
) -> pd.DataFrame:
    """Return the records that link, from the sites' linkage files.

    These are the records whose group has records at two or more of the files' sites,
    with the columns group_id, site and study_id. Tests judge a linkage by them.
    ``private_keys`` has the sites' private key files, by site, if they are not the test
    ones.
    """
    keys = private_keys or {}
    return _link._linked(
        [
            linkage_rows(linkage_file, keys.get(linkage_file.header["site"]))
            for linkage_file in linkage_files
        ],
        [linkage_file.header["site"] for linkage_file in linkage_files],
    )


def linkage_rows(
    linkage_file: PprlFile, private: PprlFile | None = None
) -> pd.DataFrame:
    """Return the rows of ``linkage_file``, unlocked with ``private`` if it is given."""
    if private is None:
        private = owner_key_files(linkage_file.header["site"])[0]
    return _locking.unlock_linkage(linkage_file, private)


def linked_groups(folder: Path, sites: Sequence[str] = SITES) -> pd.DataFrame:
    """Return the records that link, from ``sites``' linkage files in ``folder``."""
    files = [_pprl_file.read(Path(folder) / name) for name in linkage_names(sites)]
    return linked_records(files)


def groups_of(folder: Path, sites: Sequence[str] = SITES) -> list:
    """List the groups in ``sites``' linkage files, each as its (site, study_id) pairs.

    The order does not depend on the random group ids.
    """
    linked = linked_groups(folder, sites)
    return sorted(
        sorted(zip(group["site"], group[STUDY_ID], strict=True))
        for _, group in linked.groupby(GROUP_ID)
    )


def write_linkage(
    folder: Path,
    groups: dict[str, str] | None = None,
    inputs: Sequence[PprlFile] | None = None,
) -> PprlFile:
    """Write a site workspace's linkage file, and return it as read.

    Each study_id in the hash file that the site sent gets its group id from ``groups``,
    or else a group id of its own. The file names ``inputs`` as its hash files, or else
    only the site's own.
    """
    of_site = workspace_provenance(folder)
    site = of_site["site"]
    hashes = sent_hashes(folder)
    study_ids = sorted(hash_rows(hashes)[STUDY_ID], key=int)
    drawn = _locking.group_ids(len(study_ids))
    rows = pd.DataFrame(
        {
            STUDY_ID: study_ids,
            GROUP_ID: [
                (groups or {}).get(s, own)
                for s, own in zip(study_ids, drawn, strict=True)
            ],
        }
    )
    path = Path(folder) / file_name("linkage", site)
    write_locked_linkage(
        path, rows, provenance=of_site, inputs=list(inputs or [hashes])
    )
    return _pprl_file.read(path)


def write_locked_linkage(
    path: Path,
    rows: pd.DataFrame,
    *,
    provenance: dict,
    inputs: Sequence[PprlFile | dict] = (),
    site_key: str | None = None,
) -> None:
    """Write a linkage file with ``rows`` at ``path``, as pprl link writes it.

    ``site_key`` replaces the site's public key.
    """
    path = Path(path)
    site = provenance["site"]
    link_bundle = PprlFile(
        {}, path, {Member.KEY: {site: site_key or owner_public_key(site)}}
    )
    _locking.write_linkage(
        path,
        _locking.compress_frame(rows),
        link_bundle,
        provenance=provenance,
        inputs=list(inputs),
    )


def person_keyed(
    rows: pd.DataFrame, linkage_file: PprlFile, secret: str = SYNTH_SECRET
) -> pd.DataFrame:
    """Return ``rows`` with pprl pack's person keys in place of study_ids."""
    group_of = linkage_rows(linkage_file).set_index(STUDY_ID)[GROUP_ID]
    key = _locking.rekeying_key(secret, linkage_file.header)
    keys = [_locking.person_key(key, group_of[s]) for s in rows[STUDY_ID]]
    return rows.assign(**{STUDY_ID: keys}).rename(columns={STUDY_ID: PERSON_KEY})


def write_packed(
    path: Path,
    tables: dict[str, pd.DataFrame],
    linkage_file: PprlFile,
    secret: str = SYNTH_SECRET,
) -> None:
    """Write ``tables`` as the tables file that pprl pack writes from ``linkage_file``.

    The tables have study_ids, which become person keys.
    """
    site = linkage_file.header["site"]
    write_locked_tables(
        path,
        {
            name: person_keyed(rows, linkage_file, secret)
            for name, rows in tables.items()
        },
        provenance=provenance(site),
        inputs=[linkage_file],
    )


def write_prepared(
    path: Path,
    site: str,
    tables: dict[str, pd.DataFrame],
    id_column: str = SYNTH_ID,
    *,
    study_ids: pd.DataFrame | None = None,
    not_hashed: pd.DataFrame | None = None,
) -> PprlFile:
    """Write a site's prepared file with ``tables``, and return it as read.

    By default, each patient's study_id is their site id, and every patient is hashed.
    """
    ids = sorted({i for df in tables.values() for i in df[id_column] if i != ""})
    if study_ids is None:
        study_ids = pd.DataFrame({id_column: ids, STUDY_ID: ids}, dtype=str)
    if not_hashed is None:
        not_hashed = pd.DataFrame(columns=[id_column, GROUP_ID], dtype=str)
    _pprl_file.write(
        path,
        "prepared",
        {Member.STUDY_IDS: study_ids, Member.NOT_HASHED: not_hashed, **tables},
        provenance=provenance(site),
    )
    return _pprl_file.read(path)


def rewrite_header(path: Path, **changes: object) -> None:
    """Change the header of the pprl file at ``path``, as only a deliberate edit could.

    The members stay as they are.
    """
    original = _pprl_file.read(path, check_build=False)
    header = original.header | changes
    write_again(path, original.members, header)


def write_again(path: Path, members: dict, header: dict) -> None:
    """Write ``members`` as the pprl file at ``path``, replacing any file there.

    Each key in ``header``, such as an id or a release, replaces what pprl would give a
    new file.
    """
    header = dict(header)
    header.pop("members", None)  # Writing the members describes them again.
    Path(path).unlink(missing_ok=True)
    written = _pprl_file.write(
        path,
        header["kind"],
        members,
        provenance=header,
        inputs=header.get("inputs", []),
    )
    if written | header != written:
        reheader(path, written | header)


def reheader(path: Path, header: dict) -> None:
    """Replace the header of a pprl file, and keep its members' bytes, even locked ones.

    Only a deliberate edit could do this.
    """
    _first, _newline, compressed = Path(path).read_bytes().partition(b"\n")
    data = zlib.decompress(compressed)
    (length,) = _LENGTH.unpack(data[: _LENGTH.size])
    encoded = json.dumps(header).encode("utf-8")
    body = _LENGTH.pack(len(encoded)) + encoded + data[_LENGTH.size + length :]
    first = _pprl_file.FIRST_LINE.format(kind=header["kind"], release=header["release"])
    Path(path).write_bytes(first.encode("ascii") + zlib.compress(body))


def members(path: Path, name: str) -> pd.DataFrame:
    """Return the member ``name`` of the pprl file at ``path``."""
    return _pprl_file.read(path).members[name]
