"""Run ``pprl hash``: prepare a site's exports, and hash the study's patients.

1. Check the tables, and keep the rows that the project's rules keep. The patients of
   those rows are the study's. In a project with no tables, the study's patients are
   everyone in the patient file.
2. Check the rows of those patients in the patient file.
3. Show every problem in the exports, the settings and the bundle. If there are any,
   write nothing.
4. Hash the patients, and write the hash file, locked to the link agent's public key. In
   a project with tables, write the prepared file too, with what pprl pack needs.

Until the site's bundle arrives, pprl hash takes the settings from the invitation, and
does only steps 1 to 3. So a site can correct its exports early, without the secret.

- No identifier is written to any file but as a hash.
- The prepared file stays in the workspace. It holds the kept rows of the tables, and
  each patient's site id with their study_id, or with a random group id if they were not
  hashed.
- Both files are written, or neither. The hash file names the prepared file as its
  input, so that pack can tell that both come from one run.
- pprl hash does not run while the hash file or the tables file is in the outbox. To
  correct its exports, a site deletes a hash file that it has not sent, and runs pprl
  hash again. That run replaces the prepared file, the only file that pprl replaces.
  Once the tables are packed, it cannot be replaced, because pack has read it.
"""

from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import TYPE_CHECKING

from . import _encoding, _locking, _patients, _pprl_file, _select, _system
from . import _messages as msg
from ._checks import ValidationContext
from ._inputs import check_output, unlocked_secret
from ._io import display_name, for_writing_together, remove
from ._log import fact
from ._messages import Label
from ._progress import advance, finish_progress, step, stoppable
from ._schema import check_fields, check_id_column
from ._shared import HASH_COLUMNS, RECORD_COLUMNS, Member, Role, paired, present
from ._ui import fail, ok_user
from ._workers import worker_pool
from ._working import working_files

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pandas as pd

    from ._pprl_file import PprlFile
    from ._working import WorkingFiles

# If there is more than one chunk, worker processes hash them. The result is the same.
HASH_CHUNK_ROWS = 10_000


def hash_all(
    rows: pd.DataFrame,
    secret: str,
    settled: _encoding.Encoding,
    workers: int | None = None,
    chunk_rows: int = HASH_CHUNK_ROWS,
) -> list:
    """Hash each row of ``rows``, in order, as ``settled`` says.

    ``rows`` holds the record columns, and the fields prepared for hashing.
    """
    order, chunks, keys = [], [], []
    for positions, records, shared_keys in _encoding.keyed_records(
        rows, secret, settled
    ):
        order.extend(positions)
        for start in range(0, len(records), chunk_rows):
            chunks.append(records[start : start + chunk_rows])
            keys.append(shared_keys)
    workers = min(workers or _system.cpus(), len(chunks))
    if workers <= 1:  # pragma: no mutate, only the speed
        hashed = _collected(map(_encoding.encode_chunk, chunks, keys, repeat(settled)))
    else:
        with worker_pool(workers) as run:
            hashed = _collected(
                run(_encoding.encode_chunk, chunks, keys, repeat(settled))
            )
    in_order = [None] * len(hashed)
    for place, value in paired(order, hashed):
        in_order[place] = value
    return in_order


def _collected(results: Iterable) -> list:
    """Collect every hash from ``results``, which gives a list for each chunk.

    The progress bar counts records, and never chunks. The number of chunks can depend
    on the records' values, through their keys, so it could reveal something about them.
    """
    hashed = []
    for clks in results:
        hashed.extend(clks)
        advance(len(clks))
    return hashed


def hash_site(
    *,
    merging: bool,
    tables: dict | None,
    id_column: str,
    fields: dict,
    hashing: dict | None,
    exports: str,
    patients: str,
    bundle: str,
    private_key: str,
    prepared: str,
    output: str,
    packed: str,
    provenance: dict,
    folder: Path | str,
    check_only: bool = False,
) -> int:
    """Prepare a site's exports, and hash its patients.

    Parameters
    ----------
    merging : bool
        Whether the project merges the sites' tables. If not, there are no tables and no
        prepared file.
    tables : dict
        The columns, primary key and rules of each table.
    id_column : str
        The name of the site's id column (the project's `patient_id`).
    fields : dict
        The columns to hash, each with its share and type.
    hashing : dict
        The project's hashing settings, or None if ``check_only``.
    exports : str
        Name of the folder of exported tables, with one CSV file for each.
    patients : str
        Filename of the patient file.
    bundle : str
        Filename of the bundle, which holds the secret and the link agent's public key.
    private_key : str
        Filename of the private key file, which unlocks the secret.
    prepared : str
        Filename of the prepared file. It is replaced if it exists.
    output : str
        Filename of the hash file.
    packed : str
        Filename of the tables file. If it exists, nothing is hashed.
    provenance : dict
        The ``project``, ``bundle_set`` and ``site`` of the files.
    folder : Path or str
        The workspace. It holds every file named here.
    check_only : bool, optional
        Whether to only check the exports, before the bundle arrives. The fields then
        have no shares.

    Returns
    -------
    int
        0 on success, even if some patients cannot be hashed, and 1 on failure.
    """
    if refused := _refusal(folder, output, packed):
        return fail(refused)
    with working_files(folder) as working:
        inputs = _checked_inputs(
            working,
            merging=merging,
            tables=tables,
            id_column=id_column,
            fields=fields,
            hashing=hashing,
            exports=exports,
            patients=patients,
            bundle=bundle,
            private_key=private_key,
            prepared=prepared,
            output=output,
            provenance=provenance,
            folder=folder,
            check_only=check_only,
        )
        if inputs is None:
            return 1
        if inputs.output is None:
            _report_checked(inputs)
            return 0
        records = _write_hashed(inputs, inputs.output, working)
    _report_hashed(inputs, inputs.output, records)
    return 0


@dataclass(frozen=True)
class _Output:
    """How the patients are hashed, and where the files go.

    ``site_bundle`` is the opened bundle, with the secret and the link agent's public
    key.
    """

    settled: _encoding.Encoding
    site_bundle: PprlFile
    prepared_path: Path
    hashes_path: Path
    provenance: dict


@dataclass(frozen=True)
class _Inputs:
    """The checked inputs of pprl hash.

    ``selection`` is None in a project with no tables. ``output`` is None if the exports
    are only checked. ``told`` says whether the user knows how to cancel.
    """

    id_column: str
    patients: _patients.Patients
    selection: _select.Selection | None
    output: _Output | None
    told: bool


def _checked_inputs(
    working: WorkingFiles,
    *,
    merging: bool,
    tables: dict | None,
    id_column: str,
    fields: dict,
    hashing: dict | None,
    exports: str,
    patients: str,
    bundle: str,
    private_key: str,
    prepared: str,
    output: str,
    provenance: dict,
    folder: Path | str,
    check_only: bool,
) -> _Inputs | None:
    """Check every input of pprl hash. Return None if a check fails.

    ``working`` holds the rows that are kept from the tables. The other arguments are
    the same as for hash_site.
    """
    ctx = ValidationContext()
    site_bundle = hashes_path = None
    if not check_only:
        _secret, site_bundle, _private = unlocked_secret(
            ctx, bundle, private_key, folder, provenance, agent=Role.LINK
        )
    usable_id = id_column if check_id_column(ctx, id_column, fields) else None
    types = check_fields(ctx, fields, shares=not check_only)
    if not check_only:
        hashes_path = _hashing_checked(ctx, hashing, fields, (output, folder))
    told = merging and stoppable("tables", _select.export_size(tables, exports, folder))
    before = len(ctx.rows)
    selection = None
    if merging:
        selection = _select.select(
            ctx, tables, usable_id, exports, folder, working=working
        )
    tables_ok = selection is not None and len(ctx.rows) == before
    found = _patients.check(
        ctx,
        patients,
        usable_id,
        fields,
        types,
        study=selection.cohort if selection and selection.cohort else None,
        folder=folder,
        whole_file=not merging,
    )
    nothing_kept = selection and selection.complete and not selection.cohort
    if ctx.has_failures and selection and (tables_ok or nothing_kept):
        finish_progress()
        _select.report(selection)
    if ctx.conclude():
        return None
    to_write = None
    if not check_only:
        to_write = _Output(
            settled=_encoding.settle(fields, present(hashing)),
            site_bundle=present(site_bundle),
            prepared_path=Path(folder) / prepared,
            hashes_path=present(hashes_path),
            provenance=provenance,
        )
    return _Inputs(id_column, present(found), selection, to_write, told)


def _write_hashed(inputs: _Inputs, output: _Output, working: WorkingFiles) -> int:
    """Hash the patients, write the files, and return how many records were hashed."""
    rows = inputs.patients.rows
    if not inputs.told:
        stoppable("patients", len(rows))
    step(msg.STEP_HASHING, len(rows))
    secret = _locking.secret_of(output.site_bundle)
    hashes = hashes_of(rows, secret, output.settled)
    if inputs.selection is None:
        step(msg.STEP_WRITING_HASHES)
        with for_writing_together(output.hashes_path):
            write_hashes(
                output.hashes_path,
                hashes,
                provenance=output.provenance,
                link_key=output.site_bundle,
            )
    else:
        step(msg.STEP_WRITING_PREPARED, _select.kept_count(inputs.selection))
        members = {
            Member.STUDY_IDS: inputs.patients.study_ids,
            Member.NOT_HASHED: inputs.patients.not_hashed,
            **_select.kept_rows(inputs.selection, working),
        }
        _write_prepared(output, hashes, members)
    return len(hashes)


def _report_hashed(inputs: _Inputs, output: _Output, records: int) -> None:
    """Report and record what pprl hash found and wrote."""
    finish_progress()
    hashes = display_name(output.hashes_path)
    if inputs.selection is not None:
        _select.report(inputs.selection)
    _patients.report(inputs.patients, inputs.id_column, hashes)
    _record(inputs)
    fact("records", records)
    if inputs.selection is not None:
        prepared = display_name(output.prepared_path)
        ok_user(msg.WROTE_PREPARED(output=prepared, id=inputs.id_column))
    ok_user(msg.WROTE_HASHES(site=output.provenance["site"], output=hashes))


def _write_prepared(output: _Output, hashes: pd.DataFrame, members: dict) -> None:
    """Write the prepared file, with ``members``, and the hash file together."""
    prepared_path, hashes_path = output.prepared_path, output.hashes_path
    if prepared_path.exists():
        remove(prepared_path)
    with for_writing_together(prepared_path, hashes_path):
        header = _pprl_file.write(
            prepared_path, "prepared", members, provenance=output.provenance
        )
        step(msg.STEP_WRITING_HASHES)
        write_hashes(
            hashes_path,
            hashes,
            provenance=output.provenance,
            link_key=output.site_bundle,
            inputs=[_pprl_file.lineage_of(header)],
        )


def hashes_of(
    rows: pd.DataFrame, secret: str, settled: _encoding.Encoding
) -> pd.DataFrame:
    """Hash each of ``rows``, and return each record's study_id with its hash."""
    hashes = rows[list(RECORD_COLUMNS)].copy()
    hashes["hash"] = [_encoding.hash_text(x) for x in hash_all(rows, secret, settled)]
    return hashes


def _hashing_checked(
    ctx: ValidationContext,
    hashing: dict | None,
    fields: dict,
    output: tuple[str, Path | str],
) -> Path | None:
    """Check the hashing settings, and the hash file's name and folder, ``output``.

    Return the path of the hash file.
    """
    _encoding.check_settings(ctx, hashing, [fields])
    key = "output"  # pragma: no mutate, named only for a name pprl never gives
    return check_output(ctx, Label.OUTPUT_FILE, key, *output)


def _report_checked(inputs: _Inputs) -> None:
    """Report a check of the exports that found no problem.

    The run's data line says that this was only a check, so that the project's report
    does not count it as hashing.
    """
    finish_progress()
    if inputs.selection is not None:
        _select.report(inputs.selection)
    _patients.report(inputs.patients, inputs.id_column)
    _record(inputs)
    fact("checked", value=True)
    ok_user(msg.HASH_CHECKED())


def _record(inputs: _Inputs) -> None:
    """Record in the run's data line what selecting and checking counted."""
    found = inputs.patients
    if inputs.selection is None:
        fact("cohort", len(found.study_ids) + len(found.not_hashed))
    else:
        _select.record(inputs.selection)
    _patients.record(found)


def _refusal(folder: Path | str, hashes: str, packed: str) -> str | None:
    """Say why pprl hash cannot run, if the hash file or the tables file exists."""
    if (Path(folder) / packed).exists():
        return msg.HASH_AFTER_PACK(tables=packed)
    if (Path(folder) / hashes).exists():
        return msg.HASH_FILE_EXISTS(name=hashes)
    return None


def write_hashes(
    path: Path,
    hashes: pd.DataFrame,
    *,
    provenance: dict,
    link_key: PprlFile,
    inputs: Iterable[PprlFile | dict] = (),
) -> dict:
    """Write ``hashes``, with each record's study_id, as a hash file at ``path``.

    The file is locked to the link agent's public key in ``link_key``, the site's opened
    bundle. Return the file's header.
    """
    hashes = hashes[list(HASH_COLUMNS)]
    return _locking.write_for_agent(
        path,
        "hashes",
        {Member.HASHES: _locking.compress_frame(hashes)},
        link_key,
        provenance=provenance,
        inputs=inputs,
    )
