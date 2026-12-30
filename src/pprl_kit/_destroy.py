"""Destroy a workspace with ``pprl destroy`` at the end of the project.

``pprl destroy`` does the following:

1. Check that the current folder holds a marker, so that it never deletes any other
   folder. A damaged marker, or one from another build, is enough.
2. List every file in the folder, and ask the user to type "yes". The list includes
   hidden and system files, whoever made them.
3. Write the receipt.
4. Delete every file that it can. The private keys are first. So if the run is cut
   short, the files locked to those keys no longer open, unless there is another copy of
   the keys. The marker is last, once nothing else is left.
5. Complete the receipt.

The folder itself stays, because the user created it. It holds the receipt and any files
that could not be deleted, which the receipt lists. If the user runs ``pprl destroy``
again, it deletes the rest and keeps the receipts. It also keeps the final report in the
coordinator's workspace. In any other workspace, a file of that name is deleted like the
rest.

The receipt goes in the outbox, like everything that a role sends. It has the record of
this run and then the workspace's log. The command writes no log, because it deletes the
log.

The data line of the run lets the coordinator's report match the receipt to the bundles
and the public key files that the coordinator saved. If pprl link deleted a key, only
link's own data line has its fingerprint.
"""

import contextlib
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _pprl_file, _wording, _workspace
from ._commands import ROLE_FILES, workspace_bundle
from ._config import ConfigError, read_config
from ._coordinator_files import bundle_name, invitation_name
from ._files import FILES, RECEIPTS, REPORT, SITE, receipt_name, receipt_owner
from ._io import (
    OutsideWorkspaceError,
    files_below,
    inside_workspace,
    is_link,
    make_folder,
    read_text,
    remove,
    remove_empty_folders,
    remove_folder,
    workspace,
    write_text,
)
from ._log import Recorded, held, record
from ._people import HELD_ROLES
from ._progress import add_work, advance, finish_progress, progress
from ._shared import (
    KEY_ROLES,
    PROJECT_FILE,
    Role,
    guide_name,
    is_text,
    outbox,
    owner_name,
    paired,
    participant_name,
)
from ._ui import ask, fail, note_user, ok_user, show
from ._workspace import WorkspaceError

if TYPE_CHECKING:
    from pathlib import Path

    from ._files import File
    from ._workspace import Marker


def _listing(files: list[tuple[str, int]], known: set[str]) -> str:
    """List each (name, size) on its own line, with the sizes lined up."""
    sizes = [_wording.size(size).split() for _, size in files]
    # pragma: no mutate start, a workspace holds its marker, so files is never empty
    name_width = max((len(name) for name, _ in files), default=0)
    number_width = max((len(number) for number, _ in sizes), default=0)
    # pragma: no mutate end
    return "\n".join(
        _named(name, known, f"{name:<{name_width}}")
        + f"  {number:>{number_width}} {unit}"
        for (name, _), (number, unit) in paired(files, sizes)
    )


def _named(name: str, known: set[str], text: str | None = None) -> str:
    """Prepare ``text`` (the file name, by default) for use in a message.

    A name that is not in ``known`` is one that the user gave, so the log and the
    receipt withhold it.
    """
    text = name if text is None else text
    return text if name in known else _wording.supplied(text)


def known_names(marker: Marker | None, settings: dict | None) -> set:
    """List the names that pprl gives the files in a workspace, based on its roles.

    A file to send can have two names: the one its sender writes, and the one its
    receiver saves. If the marker cannot be read, no names that depend on a role are
    included.
    """
    # pragma: no mutate start, the outbox is listed only if a link replaces it
    known = {_workspace.MARKER_NAME, "outbox"}
    # pragma: no mutate end
    if marker is None:
        return known
    known.add(marker.log_name)
    settings = settings or {}
    if Role.COORDINATOR in marker.roles:
        private_key = FILES["private_key"].named(Role.COORDINATOR)
        known |= {private_key, PROJECT_FILE, *_project_files(settings)}
    else:
        known.add(invitation_name(marker.name))
    if marker.bundle_name is None:
        return known
    known.add(marker.bundle_name)
    site = marker.site
    # pragma: no mutate start, _project_files also names a coordinator's own key
    names = [FILES["public_key"].written(marker.name, marker.roles)]
    # pragma: no mutate end
    for role in marker.roles:
        if role not in ROLE_FILES:
            continue
        files = ROLE_FILES[role]
        every = (*files.reads, *files.writes, *files.uploads, *files.downloads)
        names += [
            FILES["private_key"].named(
                owner_name(role, site)  # pragma: no mutate, a site's inputs name it too
            ),
            *(
                name
                for key in files.uploads
                for name in _written(FILES[key], site, settings)
            ),
            *(
                name
                for key in every
                for name in FILES[key].each(site, FILES[key].sites(settings))
            ),
        ]
    tables = settings.get("tables") or {}
    for name in names:
        if name.endswith("/"):
            known.add(name.removesuffix("/"))
            known |= {f"{name}{table}.csv" for table in tables}
        else:
            known.add(name)
    return known


def _project_files(settings: dict) -> list[str]:
    """List the files in the coordinator's workspace that are named for a participant.

    Nothing has checked ``settings``, so this skips any part that is not valid.

    >>> _project_files({"people": ["jo", {"site": 2}, {"site": "site_a"}]})
    ['outbox/site_a/site_a.guide.pdf', 'outbox/site_a/site_a.invitation.pprl', \
'site_a.public_key.pprl', 'outbox/site_a/site_a.bundle.pprl', 'site_a.receipt.txt']
    >>> coordinator = {"role": ["coordinator"], "site": "a"}
    >>> people = [{"role": "x"}, {"role": "link"}, coordinator]
    >>> _project_files({"people": people})[-4:]
    ['link.receipt.txt', 'a.guide.pdf', 'a.public_key.pprl', 'a.bundle.pprl']
    >>> _project_files({"people": [{"role": "link"}, {"role": ["coordinator"]}]})[-2:]
    ['link.receipt.txt', 'coordinator.guide.pdf']
    """
    people = settings.get("people")
    found = []
    for entry in people if isinstance(people, list) else []:
        if not isinstance(entry, dict):
            continue
        listed = entry.get("role")
        roles = listed if isinstance(listed, list) else [listed]
        site = entry.get("site") if is_text(entry.get("site")) else None
        held = [Role(r) for r in roles if isinstance(r, str) and r in HELD_ROLES]
        held += [Role.SITE] if site else []
        if not held:
            continue
        owner = participant_name(held, site)
        public_key = FILES["public_key"].named(owner)
        if held == [Role.COORDINATOR]:
            found.append(guide_name(owner))
        elif Role.COORDINATOR in held:
            found += [guide_name(owner), public_key, bundle_name(owner)]
        else:
            found += [
                outbox(owner, guide_name(owner)),
                outbox(owner, invitation_name(owner)),
                public_key,
                outbox(owner, bundle_name(owner)),
                receipt_name(owner, 1),
            ]
    return found


def _written(file: File, site: str | None, settings: dict) -> list[str]:
    """List where a role keeps ``file``, which it writes to send.

    If an agent writes a copy for each site, it keeps every copy.
    """
    # pragma: no mutate start, no site sends a copy of a file to each site
    if file.sent_to == SITE and site is None:
        # pragma: no mutate end
        return [file.written(s) for s in file.sites(settings)]
    return [file.written(site)]


def contents(folder: Path, marker: Marker | None) -> list[tuple[str, int]]:
    """List every file and link under ``folder``, with its size, in order.

    Links are never followed, so nothing outside the folder is listed or deleted.
    Receipts from earlier runs are left out, and so is the final report if ``marker`` is
    the coordinator's.
    """
    kept = _kept_report(marker)
    found = []
    for path in files_below(folder):
        size = 0 if is_link(path) else path.lstat().st_size
        found.append((path.relative_to(folder).as_posix(), size))
    return sorted(
        entry for entry in found if not _is_receipt(entry[0]) and entry[0] != kept
    )


def _settings(folder: Path, marker: Marker | None) -> dict | None:
    """Return what can be read of the workspace's settings.

    A missing or damaged marker, bundle or project.yml must not stop pprl destroy.
    """
    if marker is None:
        return {}
    settings = _project(folder) if Role.COORDINATOR in marker.roles else {}
    for role in _key_roles(marker):
        with contextlib.suppress(WorkspaceError):
            settings |= workspace_bundle(marker, folder, role) or {}
    return settings


def _project(folder: Path) -> dict:
    """Return the settings in the coordinator's project.yml, or none if unreadable."""
    try:
        return read_config(folder / PROJECT_FILE)
    except ConfigError, OSError:
        return {}


def _key_roles(marker: Marker) -> list[Role]:
    """List the workspace's roles that have a key pair, and a part of its bundle."""
    return [role for role in marker.roles if role in KEY_ROLES]


def _notes(marker: Marker | None) -> list:
    """Note anything unusual about the workspace, for the receipt."""
    if marker is None:
        return [msg.DESTROY_NOTE_MARKER]
    note = _workspace.other_build(
        marker,
        release=msg.DESTROY_NOTE_RELEASE,
        same_release=msg.DESTROY_NOTE_SAME_RELEASE,
    )
    return [] if note is None else [note]


def destroy() -> int:
    """Run ``pprl destroy`` in a workspace, and return the exit code."""
    folder = workspace()
    if not _workspace.is_workspace(folder):
        return fail(msg.DESTROY_NOT_A_WORKSPACE())
    run = Recorded({})
    try:
        marker = _workspace.read(folder)
    except WorkspaceError:
        marker = None
    try:
        receipt = inside_workspace(_receipt_path(folder, marker))
    except OutsideWorkspaceError as e:
        return fail(str(e))
    owner = marker.owner if marker else msg.DESTROY_UNKNOWN_OWNER
    files = contents(folder, marker)
    settings = _settings(folder, marker)
    known = known_names(marker, settings)
    with held() as shown:
        note_user(
            msg.DESTROY_HOLDS(
                folder=_wording.supplied(folder.name),
                owner=owner,
                count=len(files),
                size=_wording.size(sum(size for _, size in files)),
            )
        )
        show(_listing(files, known))
        for note in _notes(marker):
            note_user(note)
        answer = ask(msg.DESTROY_PROMPT, answers=(msg.DESTROY_YES,))
    if answer is None or answer.lower() != msg.DESTROY_YES:
        return fail(msg.DESTROY_DECLINED())
    run.facts = _facts(folder, marker, settings)
    # pragma: no mutate start, the progress bar's name and steps are only shown
    with progress("destroy", ((msg.STEP_DELETING, 1),)):
        # pragma: no mutate end
        return _delete(folder, marker, run, shown, files, receipt=receipt, known=known)


def _facts(folder: Path, marker: Marker | None, settings: dict | None) -> dict:
    """Start the data line of pprl destroy's record. A fact is null if it is unknown."""
    if marker is None:
        return {"participant": None, "command": "destroy"} | dict.fromkeys(
            ("project", "bundle_set", "key_fingerprints")
        )
    return {
        "participant": marker.name,
        "command": "destroy",
        "project": marker.project,
        "bundle_set": (settings or {}).get("bundle_set"),
        "key_fingerprints": _fingerprints(folder, marker),
    }


def _fingerprints(folder: Path, marker: Marker) -> dict[str, str | None]:
    """Return the fingerprint of each role's public key, by role.

    It is None if the private key file cannot be read, or was deleted earlier. The
    coordinator's private key only signs, so it has none.
    """
    from ._locking import fingerprint  # noqa: PLC0415 (loads cryptography)

    found: dict[str, str | None] = {}
    for role in _key_roles(marker):
        name = owner_name(role, marker.site)
        path = folder / _pprl_file.file_name("private_key", name)
        try:
            key = _pprl_file.read(path, "private_key", check_build=False)
            found[str(role)] = fingerprint(key)
        except OSError, _pprl_file.PprlFileError:
            found[str(role)] = None
    return found


def _delete(
    folder: Path,
    marker: Marker | None,
    run: Recorded,
    shown: list[str],
    files: list[tuple[str, int]],
    *,
    receipt: Path,
    known: set[str],
) -> int:
    """Delete every file in the workspace ``folder``, and return the exit code.

    Files never go to a recycle bin. A file that appeared after ``files`` was listed is
    left, and is reported.

    The receipt is written before anything is deleted, so that a run that is cut short
    leaves one. It holds the workspace's log, which is about to be deleted.
    """
    holder = (
        msg.log_holder(marker.roles, marker.site)
        if marker
        else msg.DESTROY_UNKNOWN_OWNER
    )
    log = folder / marker.log_name if marker else None
    # A user can save the log in another encoding, which must not stop destroy.
    log_copy = "\n" + (
        f"{msg.DESTROY_RECEIPT_LOG}\n{read_text(log, errors='replace')}"
        if log and log.is_file()
        else f"{msg.DESTROY_RECEIPT_NO_LOG}\n"
    )
    unfinished = [*shown, msg.DESTROY_RECEIPT_UNFINISHED]
    new_folders = [p for p in (receipt.parent.parent, receipt.parent) if not p.exists()]
    try:
        make_folder(receipt.parent)
        write_text(
            receipt, record(holder, "pprl destroy", run, unfinished, 1) + log_copy
        )
    except OSError:
        for path in reversed(new_folders):  # Leave the workspace as it was.
            with contextlib.suppress(OSError):
                remove_folder(path)
        return fail(msg.DESTROY_RECEIPT_FAILED())
    left = _delete_files(folder, files)
    if not left:
        # While a file that appeared after the listing is there, the marker stays.
        left = [e for e in contents(folder, marker) if e[0] != _workspace.MARKER_NAME]
    if not left:
        try:
            remove(folder / _workspace.MARKER_NAME)
        except OSError:
            left = [e for e in files if e[0] == _workspace.MARKER_NAME]
    # The receipt must not depend on where pprl runs, so it has no [DONE] line.
    if not left:
        finish_progress()
    with held() as rest:
        if left:
            fail(msg.DESTROY_INCOMPLETE(count=len(left)))
            show(_listing(left, known))
        else:
            ok_user(msg.DESTROYED())
            ok_user(msg.DESTROY_RECEIPT(name=receipt.relative_to(folder).as_posix()))
            kept = _kept_report(marker)
            if kept and (folder / kept).is_file():
                ok_user(msg.DESTROY_KEPT_REPORT(name=kept))
    code = 1 if left else 0
    write_text(
        receipt,
        record(holder, "pprl destroy", run, [*shown, *rest], code) + log_copy,
        replace=True,
    )
    return code


def _delete_files(folder: Path, files: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Delete each of ``files`` except the marker, and then the empty folders.

    Return the entries of the files that could not be deleted, sorted by name.
    """
    left = []
    add_work(len(files))
    keys_first = sorted(files, key=lambda entry: not _is_private_key(entry[0]))
    for name, size in keys_first:
        if name != _workspace.MARKER_NAME:
            try:
                remove(folder / name)
            except OSError:
                left.append((name, size))
        advance()
    remove_empty_folders(folder)
    return sorted(left)


def _is_private_key(name: str) -> bool:
    """Tell whether ``name``, a path in a workspace, is named as a private key.

    Any owner's counts, because the marker that names the owner can be damaged.
    """
    return name.endswith(_pprl_file.file_name("private_key"))


def _kept_report(marker: Marker | None) -> str | None:
    """Return the final report's path in a workspace that keeps it, or None.

    Only the coordinator's does. In another workspace, a file of that name can hold
    patient data.
    """
    return REPORT if marker and Role.COORDINATOR in marker.roles else None


def _is_receipt(name: str) -> bool:
    """Tell whether ``name``, a path in a workspace, is a receipt from pprl destroy."""
    folder, _, file_name = name.rpartition("/")
    return folder == RECEIPTS and receipt_owner(file_name) is not None


def _receipt_path(folder: Path, marker: Marker | None) -> Path:
    """Return a path for the receipt that no file has yet."""
    owner = marker.name if marker else msg.DESTROY_NO_OWNER
    n = 1
    while (path := folder / RECEIPTS / receipt_name(owner, n)).exists():
        n += 1
    return path
