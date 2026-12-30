"""Run ``pprl pack``: prepare a site's kept tables for merging.

pack reads the rows that pprl hash kept, from the prepared file. It writes
them to the tables file, with a person key in place of each site id.

The person key is a keyed hash of the patient's group id, with a key derived
from the project's secret. The linkage file gives the group id of each
patient who was hashed. The prepared file gives a random group id to each
patient who was not. So linked patients have the same person key at every
site, and only a holder of the secret can make a person key.

- The merge agent cannot match the tables to the hashes, even with the link
  agent's help. An agent with both roles deletes the hashes before they send
  the linkage files. pack needs the linkage file, so that agent never holds
  the hashes and the tables together.
- Every patient gets the same kind of person key. So the merge agent cannot
  tell a patient who was not hashed from a patient who was not linked.
- The rows are sorted, to hide the order of the site's export and of its
  study_ids.

pack checks each row against the project's rules again, although pprl hash
keeps only rows that obey them.

A table can be much larger than memory (tens of millions of rows), so pack
works on one chunk or one bucket of rows at a time.

The tables file names the linkage file as its input. From this, merge
confirms that every site packed with linkage files from the same run of pprl
link.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import _locking
from . import _messages as msg
from ._checks import ValidationContext
from ._inputs import (
    check_exact_columns,
    check_output,
    check_pprl_input,
    delete_spent,
    unlocked_secret,
)
from ._io import CHUNK_ROWS, display_name
from ._log import fact
from ._messages import Label
from ._pprl_file import PprlFileError, lineage_ids
from ._progress import advance, finish_progress, step, stoppable
from ._rules import bucket_rows, check_site_tables, keys_from, looked_in, violations
from ._schema import check_id_column
from ._shared import (
    GROUP_ID,
    LINKAGE_COLUMNS,
    PERSON_KEY,
    STUDY_ID,
    Member,
    Role,
    present,
)
from ._ui import ok_user
from ._working import Buckets, working_files

if TYPE_CHECKING:
    from ._pprl_file import PprlFile
    from ._working import WorkingFile, WorkingFiles

# The approximate number of rows of the largest table in one bucket. A bucket
# takes a few hundred MB of memory, whatever the size of the table.
BUCKET_ROWS = 1_000_000
# The number of hexadecimal digits, from the start of a person key, that choose
# its bucket.
_BUCKET_DIGITS = 8


@dataclass(frozen=True)
class _FileNames:
    """The names of the files that must come from the same run."""

    linkage: str
    hashes: str
    prepared: str


@dataclass(frozen=True)
class _Patients:
    """The patients in the prepared file: hashed, with study_ids, and not hashed."""

    study_ids: pd.DataFrame
    not_hashed: pd.DataFrame


def _listed_patients(
    ctx: ValidationContext,
    prepared_file: PprlFile | None,
    id_column: str | None,
) -> _Patients | None:
    """Return the patients in the prepared file, each listed only once.

    Check the columns against ``id_column``, unless it is None.
    """
    if prepared_file is None:
        return None
    name = display_name(prepared_file.path)
    with ctx.attempt(Label.PREPARED_FILE, PprlFileError) as attempt:
        study_ids, not_hashed = (
            pd.concat(list(prepared_file.chunks(member, CHUNK_ROWS)))
            for member in (Member.STUDY_IDS, Member.NOT_HASHED)
        )
    if attempt.failed:
        return None
    if id_column is not None:
        columns_ok = [
            check_exact_columns(ctx, label, member, [id_column, other], name)
            for label, member, other in (
                (Label.STUDY_IDS_COLUMNS, study_ids, STUDY_ID),
                (Label.NOT_HASHED_COLUMNS, not_hashed, GROUP_ID),
            )
        ]
        if all(columns_ok):
            ids = pd.concat([study_ids[id_column], not_hashed[id_column]])
            if ids.duplicated().any():
                ctx.fail(Label.PREPARED_FILE, msg.FILE_DAMAGED(name=name))
                return None
    return _Patients(study_ids, not_hashed)


def pack(
    tables: dict,
    id_column: str,
    prepared: str,
    *,
    exports: str,
    patients: str,
    linkage: str,
    hashes: str,
    bundle: str,
    private_key: str,
    output: str,
    provenance: dict,
    folder: Path | str,
) -> int:
    """Write a site's kept tables, with person keys in place of the site ids.

    Parameters
    ----------
    tables : dict
        The columns, primary key and rules of each table.
    id_column : str
        The name of the site's id column (the project's `patient_id`).
    prepared : str
        Filename of the prepared file.
    exports : str
        Name of the folder of exported tables, with one CSV file for each.
    patients : str
        Filename of the patient file.
    linkage : str
        Filename of the linkage file.
    hashes : str
        Filename of the hash file that the site sent, in the outbox.
    bundle : str
        Filename of the bundle, which holds the secret and the merge agent's
        public key.
    private_key : str
        Filename of the private key file, which unlocks the secret.
    output : str
        Filename of the tables file to write.
    provenance : dict
        The ``project``, ``bundle_set`` and ``site`` of the files.
    folder : Path or str
        The workspace. It holds every file named here.

    Returns
    -------
    int
        0 on success, 1 on validation failure.
    """
    inputs = _checked_inputs(
        tables,
        id_column,
        prepared,
        linkage=linkage,
        hashes=hashes,
        bundle=bundle,
        private_key=private_key,
        output=output,
        provenance=provenance,
        folder=folder,
    )
    if inputs is None:
        return 1
    with working_files(folder) as working:
        packed = _checked_tables(inputs, working)
        if packed is None:
            return 1
        _write_tables(inputs, packed, working)
    finish_progress()
    ok_user(msg.WROTE_TABLES(output=display_name(inputs.out_path), id=id_column))
    _delete_spent(
        Path(folder),
        tables,
        exports=exports,
        patients=patients,
        made=[inputs.prepared_file.path, inputs.linkage_file.path],
        sent=Path(folder) / hashes,
    )
    return 0


@dataclass(frozen=True)
class _Inputs:
    """The inputs of pack, after they pass their checks.

    The rows of the tables are not checked yet (see ``_checked_tables``).

    ``group_of`` gives the group id of each site id, whether or not the
    patient was hashed.
    """

    tables: dict
    id_column: str
    prepared_file: PprlFile
    linkage_file: PprlFile
    group_of: pd.Series
    site_bundle: PprlFile
    out_path: Path
    provenance: dict


def _checked_inputs(
    tables: dict,
    id_column: str,
    prepared: str,
    *,
    linkage: str,
    hashes: str,
    bundle: str,
    private_key: str,
    output: str,
    provenance: dict,
    folder: Path | str,
) -> _Inputs | None:
    """Check every input of pack except the rows of the tables, and return them.

    If a check fails, show every problem, then return None.
    """
    ctx = ValidationContext()
    names = _FileNames(linkage=linkage, hashes=hashes, prepared=prepared)
    id_ok = check_id_column(ctx, id_column)
    check_site_tables(ctx, tables, id_column if id_ok else None)
    # pragma: no mutate start, the setting is named only for a name pprl never gives
    out_path = check_output(ctx, Label.OUTPUT_FILE, "output", output, folder)
    # pragma: no mutate end
    prepared_file = check_pprl_input(
        ctx,
        Label.PREPARED_FILE,
        prepared,
        folder,
        "prepared",
        provenance=provenance,
        site=provenance["site"],
        lazy=True,  # pragma: no mutate, only the memory it takes
    )
    linkage_file = _linkage(ctx, names, prepared_file, folder, provenance)
    _secret, site_bundle, private = unlocked_secret(
        ctx, bundle, private_key, folder, provenance, agent=Role.MERGE
    )
    linkage_rows = _unlocked_linkage(ctx, linkage_file, private)
    patients = _listed_patients(ctx, prepared_file, id_column if id_ok else None)
    group_of_study_id = _group_ids(ctx, linkage_rows, patients, names)
    if ctx.conclude():
        return None
    patients = present(patients)
    study_ids, not_hashed = patients.study_ids, patients.not_hashed
    groups = study_ids[STUDY_ID].map(present(group_of_study_id))
    return _Inputs(
        tables=tables,
        id_column=id_column,
        prepared_file=present(prepared_file),
        linkage_file=present(linkage_file),
        group_of=pd.Series(
            [*groups, *not_hashed[GROUP_ID]],
            index=[*study_ids[id_column], *not_hashed[id_column]],
            dtype=object,  # pragma: no mutate, the values are text either way
        ),
        site_bundle=present(site_bundle),
        out_path=present(out_path),
        provenance=provenance,
    )


def _checked_tables(inputs: _Inputs, working: WorkingFiles) -> dict[str, _Table] | None:
    """Give each row its person key, in ``working``, and check each row.

    If a check fails, show every problem, then return None.
    """
    ctx = ValidationContext()
    described = inputs.prepared_file.header["members"]
    size = sum(m["rows"] for m in described if m["name"] in inputs.tables)
    stoppable("pack", size)
    step(msg.STEP_REPLACING_IDS, size)
    secret = _locking.secret_of(inputs.site_bundle)
    key_of = _person_keys(inputs.group_of, secret, inputs.provenance)
    packed = _bucketed(ctx, inputs, key_of, working=working)
    if without_key := sum(table.rows_without_key for table in packed.values()):
        prepared = display_name(inputs.prepared_file.path)
        ctx.fail(
            Label.PREPARED_FILE,
            msg.PACK_UNKNOWN_PATIENTS(count=without_key, prepared=prepared),
        )
    step(msg.STEP_CHECKING_TABLES, sum(len(t.buckets) for t in packed.values()))
    with_rows = _check_rules(ctx, packed, inputs.prepared_file, inputs.id_column)
    fact(
        "packed",
        {
            name: {"with_rows": found, "without_rows": len(key_of) - found}
            for name, found in with_rows.items()
        },
    )
    return None if ctx.conclude() else packed


def _write_tables(
    inputs: _Inputs, packed: dict[str, _Table], working: WorkingFiles
) -> None:
    """Sort each ``packed`` table in ``working``, and write the tables file.

    The tables file is locked to the merge agent's public key, from the site's
    bundle.
    """
    step(msg.STEP_SORTING, sum(table.buckets.rows for table in packed.values()))
    compressed = {
        name: _without_export_order(table, working.new(), inputs.id_column)
        for name, table in packed.items()
    }
    step(msg.STEP_WRITING_PACKED)
    _locking.write_for_agent(
        inputs.out_path,
        "tables",
        compressed,
        inputs.site_bundle,
        provenance=inputs.provenance,
        inputs=[inputs.linkage_file],
    )


def _delete_spent(
    folder: Path,
    tables: dict,
    *,
    exports: str,
    patients: str,
    made: list[Path],
    sent: Path,
) -> None:
    """Delete the site's exports, and every file made from them.

    No command can use these files after the tables file is written:

    - ``patients``, the patient file in ``folder``
    - ``tables``, the project's tables in the ``exports`` folder
    - ``made``, the prepared file and the linkage file
    - ``sent``, the hash file in the outbox
    """
    exported = [folder / exports / f"{name}.csv" for name in tables]
    delete_spent(
        [folder / patients, *exported, *made, sent], [folder / exports, sent.parent]
    )


def _linkage(
    ctx: ValidationContext,
    names: _FileNames,
    prepared_file: PprlFile | None,
    folder: Path | str,
    provenance: dict,
) -> PprlFile | None:
    """Check the site's linkage file against its other files, and return it.

    The linkage file must be linked from the hash file that the site sent, and
    from ``prepared_file``.
    """
    site = provenance["site"]
    linkage_file = check_pprl_input(
        ctx,
        Label.LINKAGE_FILE,
        names.linkage,
        folder,
        "linkage",
        provenance=provenance,
        site=site,
    )
    hashes_file = check_pprl_input(
        ctx,
        Label.SENT_HASHES,
        names.hashes,
        folder,
        "hashes",
        provenance=provenance,
        site=site,
        lazy=True,  # pragma: no mutate, only the memory it takes
    )
    if linkage_file is None:
        return None
    lineage = linkage_file.header["inputs"]
    if hashes_file and lineage_ids(lineage, "hashes").get(site) != hashes_file.id:
        ctx.fail(
            Label.LINKAGE_FILE,
            msg.PACK_OTHER_HASHES(linkage=names.linkage, hashes=names.hashes),
        )
        return None
    if prepared_file and lineage_ids(lineage, "prepared").get(site) != prepared_file.id:
        ctx.fail(
            Label.LINKAGE_FILE,
            msg.FILE_OTHER_RUN(name=names.prepared, linkage=names.linkage, site=site),
        )
        return None
    return linkage_file


def _unlocked_linkage(
    ctx: ValidationContext, linkage_file: PprlFile | None, private: PprlFile | None
) -> pd.DataFrame | None:
    """Return the rows of the site's ``linkage_file``, unlocked with ``private``.

    The file must be locked to the site's public key.
    """
    if linkage_file is None:
        return None
    if not linkage_file.locked:
        ctx.fail(
            Label.LINKAGE_FILE,
            msg.LINKAGE_NOT_LOCKED(
                name=display_name(linkage_file.path),
                site=linkage_file.header["site"],
            ),
        )
        return None
    if private is None:
        return None
    with ctx.attempt(Label.LINKAGE_FILE, PprlFileError):
        return _locking.unlock_linkage(linkage_file, private)
    return None


def _group_ids(
    ctx: ValidationContext,
    rows: pd.DataFrame | None,
    patients: _Patients | None,
    names: _FileNames,
) -> pd.Series | None:
    """Return the group id of each study_id, from the linkage file's ``rows``.

    The linkage file must give exactly one group id to the study_id of each of
    the ``patients``, and must hold no other study_id.
    """
    if rows is None or patients is None or STUDY_ID not in patients.study_ids:
        return None
    if list(rows.columns) != list(LINKAGE_COLUMNS):
        ctx.fail(Label.LINKAGE_FILE, msg.FILE_DAMAGED(name=names.linkage))
        return None
    linked, hashed = rows[STUDY_ID], patients.study_ids[STUDY_ID]
    if linked.duplicated().any() or set(linked) != set(hashed):
        ctx.fail(
            Label.LINKAGE_FILE,
            msg.PACK_LINKAGE_STUDY_IDS(linkage=names.linkage, prepared=names.prepared),
        )
        return None
    return pd.Series(rows[GROUP_ID].to_numpy(), index=linked.to_numpy())


def _person_keys(group_of: pd.Series, secret: str, provenance: dict) -> pd.Series:
    """Return the person key of each site id.

    ``group_of`` gives the group id of each site id. The key that makes the
    person keys is derived from ``secret``, for the project and bundle set in
    ``provenance``.
    """
    key = _locking.rekeying_key(secret, provenance)
    return pd.Series(
        [_locking.person_key(key, group) for group in group_of],
        index=group_of.index,
        dtype=object,  # pragma: no mutate, the values are text either way
    )


@dataclass
class _Table:
    """The settings of a kept table, and its rows in buckets on disk.

    Each row in the buckets has a person key in place of its site id. The
    buckets do not hold the rows counted in ``rows_without_key``.
    """

    settings: dict
    buckets: Buckets
    rows_without_key: int = 0


def _bucketed(
    ctx: ValidationContext,
    inputs: _Inputs,
    key_of: pd.Series,
    *,
    working: WorkingFiles,
) -> dict[str, _Table]:
    """Write each table of the prepared file to buckets in ``working``.

    Read one chunk at a time. Each bucket covers a range of person keys, and
    the ranges are the same for every table. ``key_of`` gives the person key
    of each site id. If a row's site id has no person key, count the row but
    do not write it.

    Return an empty dict if the file cannot be read, or does not hold the
    project's tables as pprl hash writes them.
    """
    tables, id_column = inputs.tables, inputs.id_column
    prepared_file = inputs.prepared_file
    found = {name: prepared_file.member(name) for name in tables}
    described = {name: member for name, member in found.items() if member is not None}
    if len(described) != len(found) or any(
        described[name].get("columns") != settings["columns"]
        for name, settings in tables.items()
    ):
        ctx.fail(
            Label.PREPARED_FILE,
            msg.FILE_DAMAGED(name=display_name(prepared_file.path)),
        )
        return {}
    largest = max(described[name]["rows"] for name in tables)
    # pragma: no mutate start, any count of buckets packs the same rows
    count = max(1, math.ceil(largest / BUCKET_ROWS))
    # pragma: no mutate end
    packed = {}
    with ctx.attempt(Label.PREPARED_FILE, PprlFileError):
        for name, settings in tables.items():
            table = _Table(settings, Buckets(working, count, settings["columns"]))
            for chunk in prepared_file.chunks(name, CHUNK_ROWS):
                keys = chunk[id_column].map(key_of)
                known = keys.notna()
                table.rows_without_key += int((~known).sum())
                rows = chunk[known].copy()
                rows[id_column] = keys[known]
                table.buckets.append(rows, _bucket_of(rows[id_column], count))
                advance(len(chunk))
            packed[name] = table
        return packed
    return {}


def _bucket_of(keys: pd.Series, count: int) -> pd.Series:
    """Return the number of the bucket for each of the person ``keys``.

    There are ``count`` buckets, numbered from 0. Each bucket covers an equal
    range of keys, so the buckets in order hold the keys in order.

    The first _BUCKET_DIGITS digits of each key are read as one big-endian
    whole number. All the keys are decoded together.

    >>> list(_bucket_of(pd.Series(["00" * 32, "80" * 32, "ff" * 32]), 4))
    [0, 2, 3]
    >>> list(_bucket_of(pd.Series([], dtype=object), 4))
    []
    """
    digits = "".join(keys.str.slice(stop=_BUCKET_DIGITS))
    prefixes = np.frombuffer(bytes.fromhex(digits), f">u{_BUCKET_DIGITS // 2}")
    buckets = prefixes.astype("int64") * count // (1 << (4 * _BUCKET_DIGITS))
    return pd.Series(buckets, index=keys.index)


def _check_rules(
    ctx: ValidationContext,
    packed: dict[str, _Table],
    prepared_file: PprlFile,
    id_column: str,
) -> dict[str, int]:
    """Check that each row of each ``packed`` table obeys the project's rules.

    Check one bucket at a time, for every table in turn. Some rules look in
    another table. Read each bucket of that table only once, for those rules
    and for its own check.

    Return the number of patients who have rows in each table. This is the
    number of different person keys in ``id_column``. In every table, all the
    rows of one person key are in one bucket, so no patient is counted twice.
    """
    buckets = {name: table.buckets for name, table in packed.items()}
    looked = looked_in({name: table.settings for name, table in packed.items()})
    bad, with_rows = dict.fromkeys(packed, 0), dict.fromkeys(packed, 0)
    # Every table has the same number of buckets (see _bucketed).
    # pragma: no mutate start, with no table, a bucket to check holds nothing either
    count = max((len(b) for b in buckets.values()), default=0)
    # pragma: no mutate end
    for b in range(count):
        rows = bucket_rows(buckets, b, looked)
        keys = keys_from(rows)
        for name, table in packed.items():
            found = rows(name)
            bad[name] += violations(table.settings, found, keys)
            with_rows[name] += found[id_column].nunique()
            advance()
    for name, count_bad in bad.items():
        if count_bad:
            ctx.fail(
                Label.TABLE(table=name),
                msg.PACK_NOT_SELECTED(
                    count=count_bad, table=name, name=display_name(prepared_file.path)
                ),
            )
    return with_rows


def _without_export_order(
    table: _Table, file: WorkingFile, id_column: str
) -> _locking.Compressed:
    """Sort a table's rows by person key, and compress them into ``file``.

    Sort one bucket at a time. Sort rows with the same person key by their
    values, compared as text. Only identical rows can then change places, so
    the order of the export is lost.
    """
    columns = [PERSON_KEY if c == id_column else c for c in table.settings["columns"]]

    def in_order(part: pd.DataFrame) -> pd.DataFrame:
        advance(len(part))
        by = [id_column, *(c for c in part.columns if c != id_column)]
        return part.sort_values(by).set_axis(columns, axis="columns")

    with _locking.compressing(file) as write:
        rows = table.buckets.spool(write, columns, in_order)
    return _locking.Compressed(file, rows, columns)
