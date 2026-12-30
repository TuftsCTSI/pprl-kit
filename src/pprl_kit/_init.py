"""Run ``pprl init``: make a workspace from an invitation.

The user puts the invitation in a new folder, and runs pprl init there. Each
of the participant's roles gets a key pair. The private keys stay in the
workspace, and the public keys go to the outbox, for the coordinator.

Either the whole workspace is made, or the folder is left as it was. So if a
step fails, pprl init undoes the earlier steps. It writes the workspace marker
last.

pprl init reads no file in the folder except the pprl files. A pprl file whose
header cannot be read counts as an invitation, because it might be a damaged
one.
"""

import contextlib
from typing import TYPE_CHECKING

from . import _coordinator_files, _locking, _pprl_file, _wording, _workspace
from . import _messages as msg
from ._checks import ValidationContext
from ._files import FILES
from ._io import (
    OutsideWorkspaceError,
    display_name,
    missing_folders,
    remove,
    remove_folders,
    rename_new,
    workspace,
)
from ._messages import Label
from ._progress import finish_progress
from ._runs import in_workspace
from ._shared import (
    KEY_ROLES,
    PROJECT_FILE,
    Role,
    owner_name,
    participant_name,
)
from ._ui import fail, info_block, note_user, ok_user

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from contextlib import ExitStack
    from pathlib import Path

    from ._workspace import Marker

_STATUS_KEYS = ("invitation", "private_key", "public_key", "marker", "log")


def _private_keys(roles: Iterable[str], site: str | None) -> dict[Role, str]:
    """Return the name of each role's private key file."""
    return {
        Role(role): FILES["private_key"].named(owner_name(role, site))
        for role in roles
        if role in KEY_ROLES or role == Role.COORDINATOR
    }


def _show_statuses(roles: tuple[Role, ...], site: str | None, statuses: dict) -> None:
    """Show each of a workspace's files, with its status and what it is.

    ``statuses`` has the keys in _STATUS_KEYS. If the participant has several
    private keys, show which role each one is for.
    """
    name = participant_name(roles, site)
    keys = _private_keys(roles, site)
    lines = []
    if Role.COORDINATOR not in roles:
        lines.append((_coordinator_files.invitation_name(name), "invitation"))
    lines += [(key, "private_key") for key in keys.values()]
    if any(role in KEY_ROLES for role in roles):
        lines.append((FILES["public_key"].written(name, roles), "public_key"))
    lines += [(_workspace.MARKER_NAME, "marker"), (f"{name}.log", "log")]
    whose = {
        key: msg.INIT_ROLE_KEY(who=msg.owner(role, site))
        for role, key in keys.items()
        if len(keys) > 1
    }
    info_block(
        [
            (
                file,
                msg.INIT_FILE(
                    status=statuses[key], what=whose.get(file, msg.INIT_WHAT[key])
                ),
            )
            for file, key in lines
        ]
    )


def _found_invitations(folder: Path) -> list[Path]:
    """Find the pprl files in ``folder`` that are, or may be, invitations."""
    return sorted(
        path
        for path in folder.glob("*.pprl")
        if path.is_file() and _may_be_invitation(path)
    )


def _may_be_invitation(path: Path) -> bool:
    """Tell whether the file at ``path`` is an invitation, or may be a damaged one."""
    try:
        return _pprl_file.read_header(path)["kind"] == "invitation"
    except FileNotFoundError:  # The file was removed after it was found.
        return False
    except OSError, _pprl_file.PprlFileError:
        return True


def _any_exist(paths: list[Path]) -> bool:
    """Report each of ``paths`` that exists, and tell whether any does."""
    ctx = ValidationContext()
    for path in paths:
        if path.exists():
            ctx.fail(Label.OUTPUT_FILE, msg.OUTPUT_EXISTS(name=display_name(path)))
    return ctx.conclude()


def _write_keys(
    private: Mapping[Role, Path], public: Path, invitation: dict, undo: ExitStack
) -> None:
    """Write a private key file for each role, and one public key file for all.

    The keys belong to no bundle set. Add the removal of the files to
    ``undo``, and of each folder made for them.
    """
    undo.callback(remove_folders, missing_folders([public]))
    _locking.write_key_pairs(
        private,
        public,
        {
            "project": invitation["project"]["id"],
            "bundle_set": None,
            "site": invitation.get("site"),
        },
        coordinator=invitation["signing"],
    )
    undo.callback(_remove_files, [*private.values(), public])


def _remove_files(paths: Iterable[Path]) -> None:
    """Delete each of ``paths`` that can be deleted."""
    for path in paths:
        with contextlib.suppress(OSError):
            remove(path)


def _rename_back(path: Path, renamed: Path) -> None:
    """Give the file renamed from ``path`` to ``renamed`` its old name again."""
    with contextlib.suppress(OSError):
        rename_new(renamed, path)


def _create(command_line: str, invitation: dict, path: Path) -> int:
    """Make the current folder a workspace from ``invitation``; return the exit code.

    ``path`` is the file that the invitation was read from.
    """
    folder = workspace()
    roles, site = invitation["roles"], invitation.get("site")
    statuses = dict.fromkeys(_STATUS_KEYS, msg.INIT_STATUS["created"]())
    name = participant_name(roles, site)
    private = {role: folder / key for role, key in _private_keys(roles, site).items()}
    public = folder / FILES["public_key"].written(name)
    renamed = path.with_name(_coordinator_files.invitation_name(name))
    new_files = [*private.values(), public]
    if path == renamed:
        statuses["invitation"] = msg.INIT_STATUS["kept"]()
    else:
        old_name = _wording.supplied(path.name)
        statuses["invitation"] = msg.INIT_STATUS["renamed"](name=old_name)
        new_files.append(renamed)
    if _any_exist([*new_files, folder / _workspace.MARKER_NAME]):
        return 1

    try:
        with contextlib.ExitStack() as undo:
            _write_keys(private, public, invitation, undo)
            if path != renamed:
                rename_new(path, renamed)
                undo.callback(_rename_back, path, renamed)
            _workspace.create(
                folder, project=invitation["project"]["id"], roles=roles, site=site
            )
            undo.pop_all()
    except (FileExistsError, OutsideWorkspaceError) as e:
        # A file appeared after the check, or the outbox leads out of the folder.
        return fail(str(e))

    def created(_marker: Marker, _: dict | None) -> int:
        finish_progress()
        project = invitation["project"]["name"]
        ok_user(msg.INIT_CREATED(owner=msg.holder(roles, site), project=project))
        _show_statuses(roles, site, statuses)
        return 0

    return in_workspace(command_line, created, "init", needs_bundle=False)


def _not_one(folder: Path, found: list[Path]) -> str:
    """Say why ``folder`` does not have exactly one invitation."""
    if found:
        names = _wording.listed(_wording.supplied(path.name) for path in found)
        return msg.INIT_SEVERAL_INVITATIONS(count=len(found), names=names)
    if any(
        _coordinator_files.is_bundle_name(path.name) for path in folder.glob("*.pprl")
    ):
        return msg.INIT_BUNDLE_FIRST()
    return msg.INIT_NO_INVITATION()


def init(command_line: str) -> int:
    """Run ``pprl init`` in a folder that is not yet a workspace.

    A folder with project.yml and no invitation needs pprl invite instead, so
    say so. Return the exit code.
    """
    folder = workspace()
    found = _found_invitations(folder)
    if not found and (folder / PROJECT_FILE).is_file():
        return fail(msg.INIT_PROJECT_FILE())
    if len(found) != 1:
        return fail(_not_one(folder, found))
    path = found[0]
    try:
        invitation = _coordinator_files.read_invitation(path)
    except FileNotFoundError:  # The invitation was removed after it was found.
        return fail(msg.INIT_NO_INVITATION())
    except _coordinator_files.BundleError as e:
        return fail(
            msg.INIT_INVITATION_UNUSABLE(
                name=_wording.supplied(path.name), reason=str(e)
            )
        )
    return _create(command_line, invitation, path)


def show_files(command_line: str) -> int:
    """Run ``pprl init`` in an existing workspace: show its files.

    Return the exit code.
    """

    def body(marker: Marker, _: dict | None) -> int:
        finish_progress()
        owner = marker.owner
        note_user(msg.INIT_HERE(owner=owner))
        here = dict.fromkeys(_STATUS_KEYS, msg.INIT_STATUS["here"]())
        _show_statuses(marker.roles, marker.site, here)
        return 0

    return in_workspace(command_line, body, "init", needs_bundle=False)
