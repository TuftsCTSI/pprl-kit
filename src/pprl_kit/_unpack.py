"""Run ``pprl unpack``: unlock the merged dataset in the recipient's workspace.

unpack checks that the merge agent signed the merged dataset file, unlocks it with the
recipient's private key, and writes each table as a CSV file in a new folder.

- A file that the merge agent did not sign, or that has changed since, is refused before
  anything is unlocked.
- If any check fails, or the file does not unlock whole, nothing is written.
- Once every table is written, unpack deletes the merged dataset file, which nothing
  else can use. If the recipient is also the merge agent, it also deletes the sites'
  tables files that the merged file was made from.
"""

from typing import TYPE_CHECKING

from . import _locking
from . import _messages as msg
from ._checks import ValidationContext
from ._inputs import check_output, check_pprl_input, delete_spent, opened_bundle
from ._io import display_name
from ._log import fact
from ._messages import Label
from ._pprl_file import PprlFileError, lineage_ids
from ._progress import finish_progress
from ._shared import Role, present
from ._ui import ok_user

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def unpack(
    merged: str | None = None,
    bundle: str | None = None,
    private_key: str | None = None,
    output: str | None = None,
    tables: Callable[[str], str] | None = None,
    *,
    role: object = None,
    provenance: dict,
    folder: Path | str,
) -> int:
    """Unlock the recipient's merged dataset file into a folder of CSV files.

    Parameters
    ----------
    merged : str
        Filename of the merged dataset file.
    bundle : str
        Filename of the recipient's bundle, which holds the merge agent's public signing
        key.
    private_key : str
        Filename of the recipient's private key file, which unlocks the merged dataset.
    output : str
        Name of the new folder, with one CSV file for each table.
    tables : callable, optional
        For a recipient who is also the merge agent: gives the name of a site's tables
        file.
    role : str
        The role of the workspace's bundle, which must be the recipient.
    provenance : dict
        The ``project`` and ``bundle_set`` of the files.
    folder : Path or str
        The workspace. It holds every file named here.

    Returns
    -------
    int
        0 on success, 1 on failure.
    """
    ctx = ValidationContext()
    if role != Role.RECIPIENT:
        return ctx.fail_once(Label.RECIPIENT, msg.UNPACK_NOT_RECIPIENT())
    out_path = check_output(ctx, Label.OUTPUT_FOLDER, "output", output, folder)
    merged_file = check_pprl_input(
        ctx,
        Label.MERGED_FILE,
        merged,
        folder,
        "merged",
        provenance=provenance,
        lazy=True,
    )
    private_file = check_pprl_input(
        ctx,
        Label.PRIVATE_KEY,
        private_key,
        folder,
        "private_key",
        provenance=provenance,
    )
    key_file = opened_bundle(
        ctx,
        bundle,
        private_file,
        folder,
        provenance,
        role=Role.RECIPIENT,
        check=_locking.check_verifier,
    )
    rows = None
    if not ctx.has_failures:
        merged_file, private_file = present(merged_file), present(private_file)
        key_file, out_path = present(key_file), present(out_path)
        with ctx.attempt(Label.MERGED_FILE, PprlFileError):
            rows = _locking.unlock_merged(merged_file, private_file, key_file, out_path)
    if ctx.conclude():
        return 1
    rows, out_path = present(rows), present(out_path)
    finish_progress()
    fact("tables", rows)
    ok_user(msg.UNPACKED(name=merged, output=display_name(out_path) + "/"))
    merged_file = present(merged_file)
    spent = [merged_file.path]
    if tables is not None:
        made_from = lineage_ids(merged_file.header["inputs"], "tables")
        spent += [merged_file.path.parent / tables(site) for site in made_from]
    delete_spent(spent)
    return 0
