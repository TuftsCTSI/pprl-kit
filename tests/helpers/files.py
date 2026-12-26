"""Write and read a test project's hash, linkage, prepared and tables files."""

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


# How a pprl file writes the length of each part.
_LENGTH = struct.Struct(">Q")


def workspace_provenance(folder: Path) -> dict:
    """Return the provenance of the files a command writes in the workspace ``folder``.

    It is the workspace's project and site, and its bundle's set.
    """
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
    """Write a site's file of ``kind`` holding ``tables`` at ``path``, locked.

    It is locked as the site's command locks it, for its agent (see
    _locking.AGENT_OF): to ``key``, a public key in hexadecimal, or else to
    the agent's key in a test's site bundles (see agent_keys).
    ``provenance`` and ``inputs`` are as _pprl_file.write takes them.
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
    """Write a hash file holding ``rows`` at ``path``, locked as pprl hash locks it.

    It is locked to ``link_key``, or else to the link agent's key in a
    test's site bundles (see write_for_agent).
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
    """Return the rows of ``hash_file``, unlocked as a test's link agent unlocks it.

    See agent_private_key.
    """
    return _locking.unlock_hashes(hash_file, agent_private_key("link"))


def read_hashes(path: Path) -> pd.DataFrame:
    """Return the rows of the hash file at ``path`` (see hash_rows)."""
    return hash_rows(_pprl_file.read(path))


def sent_hashes(folder: Path) -> PprlFile:
    """Read the hash file in a site workspace's outbox, which the site sent."""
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
    """Write a tables file holding ``tables`` at ``path``, locked as pprl pack locks it.

    It is locked to ``merge_key``, or else to the merge agent's key in a
    test's site bundles (see write_for_agent).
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
    """Return the tables in the tables file at ``path``, by name.

    The file is unlocked as the merge agent of a test unlocks it (see
    agent_private_key).
    """
    unlocked = _locking.unlock_for_agent(
        _pprl_file.read(path), agent_private_key("merge")
    )
    return {name: unlocked.frame(name) for name in unlocked.tables}


def linked_records(
    linkage_files: list[PprlFile], private_keys: dict[str, PprlFile] | None = None
) -> pd.DataFrame:
    """Join the sites' linkage files into the records that link, by group.

    Return one row for each record whose group holds records at two or more
    of the files' sites, with the columns group_id, site and study_id. A
    test judges a linkage by these rows. Each file is unlocked with
    its site's private key file in ``private_keys``, if given (see
    linkage_rows).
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
    """Return the rows of ``linkage_file``.

    It is unlocked with the private key file ``private``, or else as the
    site of a test unlocks it (see owner_key_files).
    """
    if private is None:
        private = owner_key_files(linkage_file.header["site"])[0]
    return _locking.unlock_linkage(linkage_file, private)


def linked_groups(folder: Path, sites: Sequence[str] = SITES) -> pd.DataFrame:
    """Read the records that link, from each of ``sites``' linkage files in ``folder``.

    There is a row for each record whose group holds records at two or more
    sites, with the columns group_id, site and study_id (see
    linked_records).
    """
    files = [_pprl_file.read(Path(folder) / name) for name in linkage_names(sites)]
    return linked_records(files)


def groups_of(folder: Path, sites: Sequence[str] = SITES) -> list:
    """List the groups in ``sites``' linkage files in ``folder``, as (site, study_id).

    Each group is sorted, and so is the list, so that it doesn't depend on
    the random group ids.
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
    """Write a site workspace's linkage file, as pprl link writes it.

    Each study_id in the hash file in the site's outbox gets its group id
    from ``groups``, or else a group id of its own. The file is locked to
    the site's test public key (see owner_key_files), and names ``inputs``
    as its hash files: by default the site's own alone, as if no other
    site's records were linked. Return the file, as read.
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
    """Write a linkage file holding ``rows`` at ``path``, locked as pprl link locks it.

    It is for the site of ``provenance``, and locked to ``site_key``, a
    public key in hexadecimal, or else to the site's test public key (see
    owner_public_key).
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
    """Return ``rows``, keyed by study_id, with person keys as pprl pack makes them.

    The group ids come from the site's ``linkage_file``, and the key from
    ``secret``, for the file's project and bundle set.
    """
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
    """Write ``tables``, keyed by study_id, as the tables file pprl pack writes.

    The file is for ``linkage_file``'s site, keyed by person keys (see
    ``person_keyed``), names the linkage file as its input, and is locked
    to the merge agent's key (see ``write_locked_tables``).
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
    """Write ``tables`` in the prepared file of ``site`` at ``path``.

    ``tables`` maps names to DataFrames keyed by the site's ids. They are
    written as pprl hash writes the rows it kept, with each patient's
    ``study_ids`` and the patients ``not_hashed``. By default, each patient of
    the tables has their site id as their study_id, and every patient is
    hashed. Return the file, as read.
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
    """Rewrite the pprl file at ``path`` with ``changes`` to its header.

    The members stay as they were. Only a deliberate edit could do this.
    Tests use it for a file from another build, project, set or site.
    """
    original = _pprl_file.read(path, check_build=False)
    header = original.header | changes
    write_again(path, original.members, header)


def write_again(path: Path, members: dict, header: dict) -> None:
    """Write ``members`` as the pprl file at ``path``, using ``header``'s keys.

    Any existing file is replaced. The header's kind, provenance, inputs and
    any other keys it gives (such as a release or an id) replace those that
    pprl would give a new file.
    """
    header = dict(header)
    header.pop("members", None)  # Recomputed as the members are written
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
    """Replace the header of the pprl file at ``path`` with ``header``.

    The members' bytes stay as they are, even locked ones. Only a deliberate
    edit could do this.
    """
    _first, _newline, compressed = Path(path).read_bytes().partition(b"\n")
    data = zlib.decompress(compressed)
    (length,) = _LENGTH.unpack(data[: _LENGTH.size])
    encoded = json.dumps(header).encode("utf-8")
    body = _LENGTH.pack(len(encoded)) + encoded + data[_LENGTH.size + length :]
    first = _pprl_file.FIRST_LINE.format(kind=header["kind"], release=header["release"])
    Path(path).write_bytes(first.encode("ascii") + zlib.compress(body))


def members(path: Path, name: str) -> pd.DataFrame:
    """Read the member ``name`` of the pprl file at ``path`` as a DataFrame."""
    return _pprl_file.read(path).members[name]
