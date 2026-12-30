"""Check a command's inputs, and record each problem as a row of a table.

Each check returns what it checked: a path, a DataFrame or a value.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from . import _encoding, _locking, _pprl_file, _wording
from . import _messages as msg
from ._io import (
    OutsideWorkspaceError,
    csv_chunks,
    display_name,
    remove,
    remove_folder,
    spreadsheet_rows,
    validated_file_path,
    validated_out_path,
)
from ._log import info_log
from ._messages import Label
from ._names import SITE, check_names
from ._schema import FORMATS, PREPARERS, required_fields
from ._shared import Role
from ._ui import note_user, warn_user

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from ._checks import ValidationContext
    from ._pprl_file import PprlFile

# ---------------------------------------------------------------------------
# Files and their names
# ---------------------------------------------------------------------------


def _checked_path(
    ctx: ValidationContext,
    label: str,
    find: Callable[[], Path],
    problems: tuple[type[Exception], ...],
) -> Path | None:
    """Return the path that ``find()`` returns, or record one of ``problems``."""
    with ctx.attempt(label, problems):
        return find()
    return None


def check_input(
    ctx: ValidationContext,
    label: str,
    key: str,
    kind: str,
    name: str | None,
    *,
    folder: Path | str,
    supplied: bool,
) -> Path | None:
    """Check that the input file ``name``, from the setting ``key``, exists.

    If the user ``supplied`` the name, the log withholds it.
    """
    return _checked_path(
        ctx,
        label,
        lambda: validated_file_path(key, kind, name, folder, supplied=supplied),
        (FileNotFoundError, TypeError, ValueError),
    )


def check_output(
    ctx: ValidationContext,
    label: str,
    key: str,
    name: str | None,
    folder: Path | str,
) -> Path | None:
    """Check that the output ``name``, from the setting ``key``, does not exist yet.

    The output can be a file or a folder. It must be inside the workspace.
    """
    return _checked_path(
        ctx,
        label,
        lambda: validated_out_path(key, name, folder),
        (FileExistsError, OutsideWorkspaceError, TypeError, ValueError),
    )


# How many bytes at the start of a file show how it was saved.
_SAMPLED = 64 * 1024


def _endings(data: bytes) -> str:
    r"""Return the line ending that ``data`` uses, or "mixed" or "none".

    >>> _endings(b"a,b\r\n1,2\r\n"), _endings(b"a\nb\r\n"), _endings(b"a,b")
    ('\r\n', 'mixed', 'none')
    """
    windows = data.count(b"\r\n")
    unix = data.count(b"\n") - windows
    mac = data.count(b"\r") - windows
    found = [e for e, n in (("\r\n", windows), ("\n", unix), ("\r", mac)) if n]
    return found[0] if len(found) == 1 else ("mixed" if found else "none")


def log_csv(path: Path, rows: int, columns: int, *, supplied: bool) -> None:
    """Log how a CSV file that a command read was saved, and its shape.

    Never log its contents or its column names, which the user supplied. If the user
    ``supplied`` its name, the log withholds that too.
    """
    with Path(path).open("rb") as handle:
        start = handle.read(_SAMPLED)  # pragma: no mutate, a sample is enough to tell
    encoding = "utf-8-sig" if start.startswith(b"\xef\xbb\xbf") else "utf-8"
    info_log(
        msg.INFO_INPUT_CSV(
            name=display_name(path, supplied=supplied),
            size=_wording.size(path.stat().st_size),
            rows=rows,
            columns=columns,
            encoding=msg.ENCODINGS[encoding],
            endings=msg.LINE_ENDINGS[_endings(start)],
        )
    )


def log_pprl_file(path: Path, pprl_file: PprlFile) -> None:
    """Log what the header of a pprl file says.

    The header has no rows and columns for a locked table, so the log has none either.
    """
    header = pprl_file.header
    members = _wording.listed(
        msg.INFO_MEMBER(name=m["name"], rows=m["rows"], columns=len(m["columns"]))
        if "rows" in m
        else m["name"]
        for m in header["members"]
    )
    inputs = _wording.listed(
        msg.INFO_FROM_FILE(kind=entry["kind"], id=entry["id"])
        for entry in header["inputs"]
    )
    info_log(
        msg.INFO_INPUT_PPRL(
            name=_file_name(path),
            size=_wording.size(path.stat().st_size),
            kind=header["kind"],
            release=header["release"],
            code=pprl_file.build.short_code,
            id=header["id"],
            bundle_set=(
                msg.INFO_BUNDLE_SET(id=header["bundle_set"])
                if header["bundle_set"] is not None
                else ""
            ),
            members=members,
            inputs=msg.INFO_FROM(files=inputs) if inputs else "",
        )
    )


def check_csv(
    ctx: ValidationContext,
    label: str,
    path: Path | None,
    *,
    need_rows: bool,
    supplied: bool,
    needed: Collection[str] | None = None,
) -> tuple[pd.DataFrame | None, bool]:
    """Read the CSV file at ``path``, and record its problems.

    Return its rows, and whether the whole file was read without a problem. If not, the
    rows are those that could be read, or None, and are only for checking.

    - ``need_rows`` says that a file without rows is a problem.
    - If the user ``supplied`` the file's name, the log withholds it.
    - ``needed`` gives the columns that the caller will use, or None for all of them.
    """
    if path is None:
        return None, False
    chunks = []
    with ctx.attempt(label, ValueError) as attempt:
        for chunk in csv_chunks(path, supplied=supplied, needed=needed):
            chunks.append(chunk)  # noqa: PERF402 (keeps the chunks before a problem)
    df = pd.concat(chunks) if chunks else None
    if attempt.failed or df is None:
        return df, False
    log_csv(path, len(df), len(df.columns), supplied=supplied)
    if need_rows and len(df) == 0:
        # pragma: no mutate start, no caller that needs rows reads a file the user named
        ctx.fail(label, msg.FILE_NO_ROWS(name=display_name(path, supplied=supplied)))
        # pragma: no mutate end
        return df, False
    return df, True


def check_input_csv(
    ctx: ValidationContext,
    labels: tuple[str, str],
    key: str,
    kind: str,
    name: str | None,
    *,
    folder: Path | str,
    supplied: bool,
) -> tuple[Path | None, pd.DataFrame | None]:
    """Run check_input, then check_csv. ``labels`` are for the file and its contents.

    Return the path, and the rows that could be read, or None if a problem left none.
    """
    file_label, content_label = labels
    path = check_input(
        ctx, file_label, key, kind, name, folder=folder, supplied=supplied
    )
    df, whole = check_csv(ctx, content_label, path, need_rows=False, supplied=supplied)
    return path, df if whole or (df is not None and len(df)) else None


# ---------------------------------------------------------------------------
# File contents
# ---------------------------------------------------------------------------


def check_sites(
    ctx: ValidationContext,
    sites: object,
    not_list: _wording.Message,
    at_least: int = 1,
) -> None:
    """Check that `sites` is a list of at least ``at_least`` names of sites.

    ``not_list`` is the message if it is no such list.
    """
    if not (isinstance(sites, list) and len(sites) >= at_least):
        ctx.fail(Label.SITES, not_list(value=_wording.shown(sites)))
        return
    check_names(ctx, Label.SITES, sites, SITE)


def check_columns(
    ctx: ValidationContext,
    label: str,
    df: pd.DataFrame,
    required: Iterable[str],
    path: Path | str | None,
) -> bool:
    """Check that ``df`` has every ``required`` column, and return whether it does."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        ctx.fail(label, _missing_columns(df, missing, path))
        return False
    return True


def ignored_columns(found: Iterable[str], used: Collection[str]) -> list[str]:
    """List the columns ``found`` in a site's export that the project does not use."""
    return [column for column in found if column not in used]


def note_ignored_columns(path: Path | str, columns: list[str]) -> None:
    """Name the ``columns`` of the export at ``path`` that were ignored, if any.

    The user supplied their names, so the log withholds them.
    """
    if columns:
        note_user(
            msg.IGNORED_COLUMNS(
                name=display_name(path), columns=[_wording.supplied(c) for c in columns]
            )
        )


def _file_name(path: Path | str | None) -> str:
    """Return the name of the file whose rows are checked."""
    if path is None:  # Never: a file's rows always come with its name.
        raise AssertionError
    return display_name(path)


def _missing_columns(
    df: pd.DataFrame, missing: Iterable[str], path: Path | str | None
) -> str:
    """Return the message for missing columns, which also lists the file's columns."""
    return msg.MISSING_COLUMNS(
        name=_file_name(path),
        columns=[_wording.supplied(column) for column in missing],
        found=_wording.supplied_list(df.columns),
    )


def badly_written(ids: pd.Series) -> pd.Series:
    """Find the ids that are blank or have spaces around them.

    pprl compares ids exactly as they are written, and never repairs one.

    >>> list(badly_written(pd.Series(["1", "", " ", "2 ", "A 3"])))
    [False, True, True, True, False]
    """
    stripped = ids.str.strip()
    return (stripped == "") | (ids != stripped)


# ---------------------------------------------------------------------------
# Patient files and their fields
# ---------------------------------------------------------------------------


def check_formats(
    ctx: ValidationContext,
    df: pd.DataFrame,
    types: dict,
    name: str | None,
    message: _wording.Message,
) -> None:
    """Check every date, zip and state field against its format, as written.

    So spaces around a value, or a lowercase state, are errors. An empty value passes. A
    field that ``df`` has no column for is skipped.

    ``message`` lists the rows by number, and never gives a value or an id.
    """
    for column, field_type in types.items():
        if field_type not in FORMATS or column not in df.columns:
            continue
        has_format = FORMATS[field_type]
        bad = df[(df[column] != "") & ~df[column].map(has_format).astype(bool)]
        if len(bad):
            description, how = msg.FORMATS[field_type]
            ctx.fail(
                Label.FORMAT(column=_wording.supplied(column)),
                message(
                    count=len(bad),
                    column=_wording.supplied(column),
                    name=name,
                    format=description,
                    rows=spreadsheet_rows(bad.index),
                    how=how,
                ),
            )


def prepared_fields(df: pd.DataFrame, types: dict) -> pd.DataFrame:
    """Prepare each field of ``df`` for hashing, as its type says."""
    return pd.DataFrame(
        {column: df[column].map(PREPARERS[kind]) for column, kind in types.items()},
        index=df.index,  # pragma: no mutate, each field's column carries it
    )


@dataclass
class Unhashed:
    """The rows of a patient file that are not hashed, and why.

    A value counts as empty if nothing is left once it is prepared for hashing, such as
    a value of only spaces or punctuation.

    - ``no_identifiers`` marks the rows with every field empty. If they were hashed,
      they would all match each other.
    - ``no_value`` marks, for each required field, the other rows where it is empty.
    """

    no_identifiers: pd.Series
    no_value: dict[str, pd.Series]

    @property
    def missing_required(self) -> pd.Series:
        """Mark the rows that have a value, but not in every required field."""
        found = pd.Series(data=False, index=self.no_identifiers.index)
        for rows in self.no_value.values():
            found |= rows
        return found

    @property
    def rows(self) -> pd.Series:
        """Mark every row that is not hashed."""
        return self.no_identifiers | self.missing_required


def find_unhashed(prepared: pd.DataFrame, fields: dict) -> Unhashed:
    """Find the rows that are not hashed, from their ``prepared_fields``."""
    empty = prepared == ""
    nothing = empty.all(axis="columns")
    return Unhashed(
        nothing, {name: empty[name] & ~nothing for name in required_fields(fields)}
    )


def check_exact_columns(
    ctx: ValidationContext,
    label: str,
    df: pd.DataFrame,
    columns: list[str],
    path: Path | str | None,
) -> bool:
    """Check that a file has exactly ``columns``, in any order."""
    name = _file_name(path)
    missing = [c for c in columns if c not in df.columns]
    unexpected = [c for c in df.columns if c not in columns]
    if missing:
        ctx.fail(label, _missing_columns(df, missing, path))
    if unexpected:
        ctx.fail(
            label,
            msg.UNEXPECTED_COLUMNS(
                name=name, columns=[_wording.supplied(c) for c in unexpected]
            ),
        )
    return not (missing or unexpected)


def check_pprl_input(
    ctx: ValidationContext,
    label: str,
    name: object,
    folder: Path | str,
    kind: str,
    *,
    provenance: dict | None = None,
    site: str | None = None,
    lazy: bool = False,
) -> PprlFile | None:
    """Check the pprl file ``name`` in ``folder``, and return it.

    It must be a complete file of ``kind`` from this build of pprl. If ``provenance`` is
    given, it must also belong to that ``project`` and ``bundle_set``, and to ``site``
    if given. If ``lazy``, load only the JSON members.
    """
    provenance = provenance or {}
    problems = (FileNotFoundError, TypeError, ValueError, _pprl_file.PprlFileError)
    with ctx.attempt(label, problems) as attempt:
        path = validated_file_path(
            kind, msg.FILE_KINDS[kind], name, folder, supplied=False
        )
        pprl_file = _pprl_file.read(
            path,
            kind,
            project=provenance.get("project"),
            bundle_set=provenance.get("bundle_set"),
            site=site,
            lazy=lazy,  # pragma: no mutate, only the memory it takes
        )
    if attempt.failed:
        return None
    log_pprl_file(path, pprl_file)
    return pprl_file


def checked_key_file(
    ctx: ValidationContext,
    label: str,
    name: object,
    folder: Path | str,
    kind: str,
    *,
    check: Callable[[PprlFile], None],
    provenance: dict,
) -> PprlFile | None:
    """Check the pprl file ``name`` as check_pprl_input does, then the key in it.

    ``check`` raises PprlFileError if the key cannot be used.
    """
    key_file = check_pprl_input(ctx, label, name, folder, kind, provenance=provenance)
    if key_file is None:
        return None
    with ctx.attempt(label, _pprl_file.PprlFileError) as attempt:
        check(key_file)
    return None if attempt.failed else key_file  # pragma: no mutate, ctx has it


def opened_bundle(
    ctx: ValidationContext,
    bundle: object,
    private_file: PprlFile | None,
    folder: Path | str,
    provenance: dict,
    *,
    role: str,
    check: Callable[[PprlFile], object],
) -> PprlFile | None:
    """Check a bundle, and open ``role``'s part of it with its ``private_file``.

    ``check`` raises PprlFileError if a key that the command needs cannot be used.

    This does not check the site, because the workspace checks that its bundle is for
    its own project, role and site before any command runs.
    """
    bundle_file = check_pprl_input(
        ctx,
        Label.OWN_BUNDLE,
        bundle,
        folder,
        "bundle",
        provenance=provenance,
    )
    if bundle_file is None or private_file is None:
        return None
    with ctx.attempt(Label.OWN_BUNDLE, _pprl_file.PprlFileError) as attempt:
        opened = _locking.open_bundle(bundle_file, private_file, role)
        check(opened)
    return None if attempt.failed else opened  # pragma: no mutate, ctx has it


def unlocked_secret(
    ctx: ValidationContext,
    bundle: object,
    private_key: object,
    folder: Path | str,
    provenance: dict,
    *,
    agent: str,
) -> tuple[str | None, PprlFile | None, PprlFile | None]:
    """Open the site's ``bundle`` with the site's private key, for its secret.

    Return the secret, the opened bundle and the private key file, each None if it
    fails. The opened bundle must also hold a usable public key for ``agent``, the role
    that the command's output is locked to.

    This does not check the project or the site, because the workspace checks its
    private key and its bundle before any command runs.
    """
    private = check_pprl_input(
        ctx, Label.PRIVATE_KEY, private_key, folder, "private_key"
    )

    def usable(opened: PprlFile) -> None:
        _locking.secret_of(opened)
        _locking.check_public_key(opened, agent)

    opened = opened_bundle(
        ctx, bundle, private, folder, provenance, role=Role.SITE, check=usable
    )
    if opened is None:
        return None, None, private
    return _locking.secret_of(opened), opened, private


# ---------------------------------------------------------------------------
# Hash files
# ---------------------------------------------------------------------------


@dataclass
class HashFile:
    """A hash file that has been checked, with its rows, and their hashes as bitarrays.

    ``file`` is None for hashes that were made in memory, as a sweep makes them.
    """

    file: _pprl_file.PprlFile | None
    site: str
    rows: pd.DataFrame
    hashes: list = field(default_factory=list)


def check_hash_files(
    ctx: ValidationContext,
    hashes: object,
    folder: Path | str,
    sites: list[str],
    provenance: dict,
    *,
    private_key: PprlFile | None,
) -> list[HashFile | None]:
    """Check the hash files for link, and return a HashFile or None for each, in order.

    There must be at least two files, the first from the first of ``sites``, and so on.
    Each must be locked and have rows, and every hash in every file must have the same
    length.

    ``private_key`` is the link agent's file, or None if it failed its own checks. The
    files are then not unlocked.
    """
    names: list = []
    if isinstance(hashes, list) and len(hashes) > 1:
        names = hashes
    else:
        ctx.fail(Label.HASH_FILES, msg.HASHES_NOT_LIST(value=_wording.shown(hashes)))

    n_files = len(names)
    found: list[HashFile | None] = [None] * n_files
    for i in range(n_files):
        n = i + 1
        pprl_file = check_pprl_input(
            ctx,
            Label.HASH_FILE(n=n),
            names[i],
            folder,
            "hashes",
            provenance=provenance,
            site=sites[i],
        )
        if pprl_file is None:
            continue
        df = _hashes_of(ctx, pprl_file, Label.HASH_FILE(n=n), private_key)
        if df is None:
            continue
        if len(df) == 0:
            ctx.fail(Label.HASH_RECORDS(n=n), msg.FILE_NO_ROWS(name=names[i]))
            continue
        found[i] = HashFile(pprl_file, pprl_file.header["site"], df)

    _check_hashes(ctx, names, found)
    return found


def _hashes_of(
    ctx: ValidationContext,
    pprl_file: PprlFile,
    label: str,
    private_key: PprlFile | None,
) -> pd.DataFrame | None:
    """Unlock the hash file ``pprl_file``, and return its rows."""
    name = display_name(pprl_file.path)
    if not pprl_file.locked:
        ctx.fail(label, msg.HASHES_NOT_LOCKED(name=name, site=pprl_file.header["site"]))
        return None
    if private_key is None:  # Its own check failed.
        return None
    with ctx.attempt(label, _pprl_file.PprlFileError):
        return _locking.unlock_hashes(pprl_file, private_key)
    return None


def checked_hash_files(found: list[HashFile | None]) -> list[HashFile]:
    """Return the hash files, after the checks have concluded without a failure."""
    usable = [hash_file for hash_file in found if hash_file is not None]
    if len(usable) != len(found):  # Never: a failure would have stopped the run.
        raise AssertionError
    return usable


def _check_hashes(
    ctx: ValidationContext, hashes: list, found: list[HashFile | None]
) -> None:
    """Read each file's hashes, and check that they all have the same length.

    In ``found``, set a file that fails to None.
    """
    bit_lengths = []
    for i, record in enumerate(found):
        if record is None:
            continue
        try:
            record.hashes = list(map(_encoding.hash_from_text, record.rows["hash"]))
        except ValueError:
            ctx.fail(Label.HASH_VALUES(n=i + 1), msg.HASHES_UNREADABLE(name=hashes[i]))
            found[i] = None
            continue
        if len(set(map(len, record.hashes))) > 1:
            ctx.fail(Label.HASH_VALUES(n=i + 1), msg.HASHES_UNEVEN(name=hashes[i]))
            found[i] = None
            continue
        bit_lengths.append((i, len(record.hashes[0])))
    if len({bits for _, bits in bit_lengths}) > 1:
        details = _wording.listed(
            msg.HASH_BITS(name=hashes[i], bits=bits) for i, bits in bit_lengths
        )
        ctx.fail(Label.HASH_LENGTH, msg.HASH_LENGTH_MISMATCH(details=details))


# ---------------------------------------------------------------------------
# Inputs that are no longer needed
# ---------------------------------------------------------------------------


def delete_spent(files: Sequence[Path], folders: Sequence[Path] = ()) -> None:
    """Delete ``files``, which no later command can need, then each empty folder.

    Log every file that was deleted, and warn of every one that could not be. The
    command has done its work, so it succeeds either way.
    """
    deleted, left = [], []
    for path in files:
        try:
            remove(path)
        except FileNotFoundError:
            continue
        except OSError:
            left.append(path)
        else:
            deleted.append(path)
    for folder in folders:
        try:
            remove_folder(folder)
        except OSError:  # It is missing, or still holds something.
            continue
    if deleted:
        info_log(msg.DELETED_SPENT(names=_listed_names(deleted)))
    if left:
        warn_user(msg.SPENT_LEFT(names=_listed_names(left)))


def _listed_names(paths: Sequence[Path]) -> str:
    """List the names of ``paths`` as the user knows them."""
    return _wording.listed([display_name(p) for p in paths])
