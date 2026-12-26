"""Run ``pprl hash``: prepare a site's exports, and hash the study's patients.

In a merged dataset project, the site exports its tables and its patient
file. In a linkage report project, which has no tables, it exports only the
study's patients: everyone in its patient file is in the study, step 1 is
skipped, and the hash file is all that pprl hash writes.

The site exports its tables and its patient file, and runs pprl hash to
check them as soon as its workspace is made. Until its bundle arrives, pprl
hash takes the settings from the site's invitation, and only does steps 1
to 3: it reports every problem, and warns of the patients who can't be
linked, but writes nothing and needs no secret. Once the bundle is saved,
pprl hash does every step.

1. It checks the tables and applies the project's ``keep`` rules (see
   _select). The patients left are the study's.
2. It checks the patient file's rows of those patients (see _patients).
3. It reports every problem in both, and in the settings and the bundle. If
   there are any, it writes nothing.
4. It hashes the study's patients, and writes the hash file to the outbox,
   locked to the link agent's public key. What pprl pack needs stays in the
   workspace, in the prepared file: the kept rows of the tables, and each
   patient's site id with their study_id, or with a random group id if they
   were not hashed. No identifier is written to any file but as a hash.

The two files are written together, or not at all. The hash file names the
prepared file as its input, so pack can tell that both come from one run.

pprl hash refuses to run while the site's hash file is in the outbox, or
its tables file. To correct the exports after a run, the site deletes the
hash file, if it has not been sent, and runs pprl hash again. That run then
replaces the prepared file, the one file that pprl replaces. Once the
tables are packed, the prepared file can't be replaced, since pack read it.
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

# Records are hashed in chunks of HASH_CHUNK_ROWS. When there is more than one
# chunk, the chunks run in worker processes. The result is the same either
# way.
HASH_CHUNK_ROWS = 10_000


def hash_all(
    rows: pd.DataFrame,
    secret: str,
    settled: _encoding.Encoding,
    workers: int | None = None,
    chunk_rows: int = HASH_CHUNK_ROWS,
) -> list:
    """Hash each row of ``rows``, in order, as ``settled`` says.

    The work runs in worker processes that leave Ctrl+C to pprl.

    ``rows`` is a DataFrame of the record columns and the fields, as
    Patients.rows holds them (see _patients). Records that share their keys are hashed
    together, in chunks.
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
    # The repeat() iterator never ends, so the chunks decide the length.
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
    """Collect every hash from ``results``, each chunk as encode_chunk returns it.

    The progress bar counts records, never chunks. The number of chunks can
    depend on the records' values, through their keys, so showing it could
    reveal something about them.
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
    """Prepare a site's exports and hash its patients (see the module docstring).

    Parameters
    ----------
    merging : bool
        Whether the project merges the sites' tables. Without, there are no
        tables, everyone in the patient file is in the study, and no
        prepared file is written.
    tables : dict
        Each table's columns, primary key and rules, from the bundle. Not
        used without ``merging``.
    id_column : str
        The name of the site's id column (the project's `patient_id`).
    fields : dict
        The columns to hash, each with its share and type.
    hashing : dict
        The project's hashing settings, such as the hashes' length. None
        when ``check_only``.
    exports : str
        The folder of the site's tables, each <table>.csv.
    patients : str
        Filename of the site's patient file.
    bundle, private_key : str
        Filenames of the site's bundle and private key file. The key unlocks
        the secret, and the bundle holds the link agent's public key beside
        it.
    prepared : str
        Filename of the prepared file, which pprl pack reads. It is
        replaced if it exists.
    output : str
        Filename of the hash file.
    packed : str
        Filename of the site's tables file, as pprl pack writes it. While it
        exists, nothing is hashed.
    provenance : dict
        The ``project``, ``bundle_set`` and ``site`` the files are for.
    folder : Path or str
        The workspace, which holds every file named here.
    check_only : bool, optional
        Whether to check the exports alone, before the bundle arrives, with
        the settings of the site's invitation. Its fields have no shares,
        and nothing is hashed or written.

    Returns
    -------
    int
        0 on success (even if some patients can't be hashed), 1 on failure.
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
    """How the patients are hashed, and where what pprl hash writes goes.

    The bundle is the site's, opened. It holds the secret, and the link
    agent's public key. ``provenance`` is as hash_site takes it.
    """

    settled: _encoding.Encoding
    site_bundle: PprlFile
    prepared_path: Path
    hashes_path: Path
    provenance: dict


@dataclass(frozen=True)
class _Inputs:
    """What pprl hash works from, once every input has passed its checks.

    ``selection`` holds the rows kept from the tables, or is None in a
    project with no tables. ``output`` is None if the exports are only
    checked, before the bundle arrives. ``told`` tells whether the user has
    been told how to cancel.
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
    """Check every input of pprl hash, and return them, ready to use.

    The rows kept from the tables are held in ``working``. The other
    arguments are as hash_site takes them. Return None if any check fails,
    once every problem has been shown.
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
    # Any of these is None only after a failure, which conclude has reported.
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
    """Hash the patients of ``inputs``, and write what ``output`` says.

    This is the hash file and, in a project with tables, the prepared file.
    Return how many records were hashed.
    """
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
    """Report and record what pprl hash found and wrote.

    ``records`` is how many records were hashed.
    """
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
    """Write the prepared file and the hash file together, as ``output`` says.

    ``members`` are the prepared file's. An earlier prepared file is
    replaced. The hash file names the prepared file as its input.
    """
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
    """Hash each of ``rows``, and return each record's study_id with its hash.

    ``rows`` holds the record columns and the fields, each prepared for
    hashing, as ``hash_all`` takes them.
    """
    hashes = rows[list(RECORD_COLUMNS)].copy()
    hashes["hash"] = [_encoding.hash_text(x) for x in hash_all(rows, secret, settled)]
    return hashes


def _hashing_checked(
    ctx: ValidationContext,
    hashing: dict | None,
    fields: dict,
    output: tuple[str, Path | str],
) -> Path | None:
    """Check the hashing settings, and where the hash file goes.

    ``output`` is the hash file's name and its folder. Return its path, or
    None if it can't be written there; ``ctx`` records the problem.
    """
    _encoding.check_settings(ctx, hashing, [fields])
    key = "output"  # pragma: no mutate, named only for a name pprl never gives
    return check_output(ctx, Label.OUTPUT_FILE, key, *output)


def _report_checked(inputs: _Inputs) -> None:
    """Report a check of the exports that found no problem.

    The run's data line says that nothing was hashed, so that the report
    doesn't count it as hashing.
    """
    finish_progress()
    if inputs.selection is not None:
        _select.report(inputs.selection)
    _patients.report(inputs.patients, inputs.id_column)
    _record(inputs)
    fact("checked", value=True)
    ok_user(msg.HASH_CHECKED())


def _record(inputs: _Inputs) -> None:
    """Record what selecting and checking counted in the run's data line.

    In a project with no tables, everyone in the patient file is in the
    study.
    """
    found = inputs.patients
    if inputs.selection is None:
        fact("cohort", len(found.study_ids) + len(found.not_hashed))
    else:
        _select.record(inputs.selection)
    _patients.record(found)


def _refusal(folder: Path | str, hashes: str, packed: str) -> str | None:
    """Say why pprl hash can't run, if the hash file or the tables file exists."""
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
    """Write ``hashes``, each record's study_id and hash, as a hash file at ``path``.

    The file is locked to the link agent's public key, which ``link_key``,
    the site's opened bundle, holds beside the secret. ``provenance`` and
    ``inputs`` are as ``_pprl_file.write`` takes them. Return the file's
    header.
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
