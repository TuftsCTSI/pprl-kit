"""Define the commands of each role, and run them.

A command takes no arguments from the user. Its settings come from the
bundle in its workspace, and its files have fixed names.
"""

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import _coordinator_files, _pprl_file, _wording
from . import _messages as msg
from ._config import run_command
from ._files import FILES, PATIENTS, TABLES, site_files
from ._log import info_log
from ._pprl_file import file_name
from ._process import MERGED_DATASET
from ._progress import progress
from ._shared import OUTBOX, Role, naming_role, owner_name, participant_name
from ._ui import fail
from ._workspace import WorkspaceError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ._workspace import Marker


def provenance(bundle: dict) -> dict:
    """Return the project, bundle set and site of a command's files.

    Every pprl file that the command reads must belong to them, except the key
    pair, which belongs to no bundle set.
    """
    return {
        "project": bundle["project"]["id"],
        "bundle_set": bundle["bundle_set"],
        "site": bundle.get("site"),
    }


def workspace_bundle(
    marker: Marker,
    folder: Path,
    role: str | None = None,
    *,
    missing_ok: bool = False,
) -> dict | None:
    """Return the settings in one part of the bundle in the workspace ``folder``.

    If the workspace holds ``role``, the part is that role's. Otherwise, it is
    the part of the role that names the workspace.

    Return None if the workspace belongs to a coordinator with no other role,
    who has no bundle. With ``missing_ok``, also return None if the bundle has
    not arrived. Raise WorkspaceError if the bundle cannot be used, or is for
    another project, role or site.
    """
    name = marker.bundle_name
    if name is None:
        return None
    if role not in marker.roles:
        role = naming_role(marker.roles)
    private_name = file_name("private_key", owner_name(role, marker.site))
    if not (folder / name).is_file():
        if missing_ok:
            return None
        raise WorkspaceError(msg.BUNDLE_MISSING(name=name))
    try:
        private = _private_key(folder / private_name, marker)
        bundle = _coordinator_files.read(folder / name, private, role)
    except FileNotFoundError:  # The bundle was removed after it was found.
        raise WorkspaceError(msg.BUNDLE_MISSING(name=name)) from None
    except _coordinator_files.BundleError as e:
        raise WorkspaceError(msg.BUNDLE_UNUSABLE(name=name, reason=str(e))) from None
    except _pprl_file.PprlFileError as e:
        raise WorkspaceError(str(e)) from None
    if (
        bundle["project"]["id"] != marker.project
        or bundle["role"] != role
        or (role == Role.SITE and bundle.get("site") != marker.site)
    ):
        raise WorkspaceError(
            msg.BUNDLE_UNUSABLE(
                name=name, reason=msg.BUNDLE_REASONS["other workspace"]()
            )
        )
    return bundle


def check_settings(marker: Marker, folder: Path) -> dict | int:
    """Return the settings that check a site's exports before its bundle arrives.

    They come from the site's invitation. If the coordinator is also the
    site's participant, they come from project.yml, which must be unchanged
    since pprl invite.

    The settings have the form of a bundle's part, without a bundle set. If
    they cannot be read, report the problem and return the exit code.
    """
    if Role.COORDINATOR not in marker.roles:
        try:
            return invitation_settings(marker, folder)
        except WorkspaceError as e:
            return fail(str(e))
    # This loads pandas, which most commands do not need.
    from ._project import export_checks, fixed_project  # noqa: PLC0415

    project = fixed_project(marker)
    if isinstance(project, int):
        return project
    return {
        "project": {
            "id": marker.project,
            "name": project["name"],
            "output": project["output"],
        },
        "site": marker.site,
        **export_checks(project),
        "role": naming_role(marker.roles),
        "bundle_set": None,
    }


def invitation_settings(marker: Marker, folder: Path) -> dict:
    """Return the settings in the invitation of the workspace ``folder``.

    If the invitation is missing or cannot be used, raise WorkspaceError. The
    error asks for the bundle, because the bundle replaces the invitation.
    """
    name = marker.bundle_name
    missing = WorkspaceError(msg.BUNDLE_MISSING(name=name))
    path = folder / _coordinator_files.invitation_name(marker.name)
    try:
        invitation = _coordinator_files.read_invitation(path)
    except FileNotFoundError, _coordinator_files.BundleError, _pprl_file.PprlFileError:
        raise missing from None
    if (
        invitation["project"]["id"] != marker.project
        or invitation["roles"] != marker.roles
        or invitation.get("site") != marker.site
    ):
        raise missing
    return {**invitation, "role": naming_role(marker.roles), "bundle_set": None}


def _private_key(path: Path, marker: Marker) -> _pprl_file.PprlFile:
    """Read the workspace's private key file at ``path``, which opens its bundle.

    Raise WorkspaceError if there is no file, and PprlFileError if it cannot be
    used. The error says so if pprl link deleted the key, as it does for a
    link agent who is also the merge agent.
    """
    try:
        return _pprl_file.read(
            path, "private_key", project=marker.project, site=marker.site
        )
    except FileNotFoundError:
        deleted = Role.MERGE in marker.roles and path.name == FILES[
            "private_key"
        ].named(str(Role.LINK))
        missing = msg.LINK_KEY_DELETED if deleted else msg.PRIVATE_KEY_MISSING
        raise WorkspaceError(missing(name=path.name)) from None


def _files(bundle: dict) -> dict[str, str]:
    """Return the names of the site's files, by their keys in FILES."""
    return site_files(bundle["site"])


def _written(key: str, bundle: dict, held: Sequence[str]) -> str:
    """Return where FILES[key] is written in a workspace with the roles ``held``."""
    return FILES[key].written(bundle.get("site"), held)


def _bundle_file(bundle: dict, held: Sequence[str]) -> str:
    """Return the name of the bundle file in a workspace with the roles ``held``."""
    return _coordinator_files.bundle_name(participant_name(held, bundle.get("site")))


def _own(key: str, bundle: dict) -> str:
    """Return the name of the workspace's own copy of FILES[key]."""
    return FILES[key].named(owner_name(bundle["role"], bundle.get("site")))


@dataclass(frozen=True, kw_only=True)
class Command:
    """A command of one role.

    - ``module`` and ``function`` name the function to run. The module loads
      only when the command runs.
    - ``reads`` and ``writes`` are keys of FILES.
    - ``settings`` makes the function's arguments, from the role's part of the
      bundle and the roles that the workspace holds.
    - ``steps`` are the steps of the progress bar, each with its share.
    - ``merging_steps`` are the steps that only a merged dataset project has.
    - ``checks`` are the steps that can run before the bundle arrives. Without
      any, the command needs the bundle.
    """

    role: Role
    module: str
    function: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    settings: Callable[[dict, Sequence[str]], dict]
    steps: tuple[tuple[str, float], ...]
    merging_steps: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()

    def bar(self, output: str, *, checking: bool) -> list[tuple[str, float]]:
        """List the steps that a run takes, each with its share of the bar.

        ``checking`` tells whether the run only checks the command's inputs.
        The shares need not add up to 100, because the bar takes them as
        relative.

        >>> COMMANDS["hash"].bar("linkage_report", checking=True)
        [('Reading patient file', 8), ('Checking patients', 8)]
        """
        return [
            (words, share)
            for words, share in self.steps
            if (output == MERGED_DATASET or words not in self.merging_steps)
            and (not checking or words in self.checks)
        ]


# Listed in the order each role uses them.
COMMANDS = {
    "hash": Command(
        role=Role.SITE,
        module="_hash",
        function="hash_site",
        reads=("tables_folder", "patients", "private_key"),
        writes=("prepared", "hashes"),
        settings=lambda bundle, held: {
            "merging": bundle["project"]["output"] == MERGED_DATASET,
            "tables": bundle.get("tables"),
            "id_column": bundle["patient_id"],
            "fields": bundle["fields"],
            "hashing": bundle.get("hashing"),
            "exports": TABLES,
            "patients": PATIENTS,
            "bundle": _bundle_file(bundle, held),
            "private_key": _files(bundle)["private_key"],
            "prepared": _files(bundle)["prepared"],
            "output": _written("hashes", bundle, held),
            "packed": _written("tables", bundle, held),
        },
        steps=(
            (msg.STEP_READING_TABLES, 30),
            (msg.STEP_SELECTING, 17),
            (msg.STEP_READING_PATIENTS, 8),
            (msg.STEP_CHECKING_PATIENTS, 8),
            (msg.STEP_HASHING, 25),
            (msg.STEP_WRITING_PREPARED, 7),
            (msg.STEP_WRITING_HASHES, 5),
        ),
        merging_steps=(
            msg.STEP_READING_TABLES,
            msg.STEP_SELECTING,
            msg.STEP_WRITING_PREPARED,
        ),
        checks=(
            msg.STEP_READING_TABLES,
            msg.STEP_SELECTING,
            msg.STEP_READING_PATIENTS,
            msg.STEP_CHECKING_PATIENTS,
        ),
    ),
    "pack": Command(
        role=Role.SITE,
        module="_pack",
        function="pack",
        reads=("prepared", "private_key", "linkage", "hashes"),
        writes=("tables",),
        settings=lambda bundle, held: {
            "tables": bundle["tables"],
            "id_column": bundle["patient_id"],
            "prepared": _files(bundle)["prepared"],
            "exports": TABLES,
            "patients": PATIENTS,
            "private_key": _files(bundle)["private_key"],
            "bundle": _bundle_file(bundle, held),
            "linkage": _files(bundle)["linkage"],
            "hashes": _written("hashes", bundle, held),
            "output": _written("tables", bundle, held),
        },
        steps=(
            (msg.STEP_READING_PREPARED, 2),
            (msg.STEP_REPLACING_IDS, 43),
            (msg.STEP_CHECKING_TABLES, 16),
            (msg.STEP_SORTING, 23),
            (msg.STEP_WRITING_PACKED, 16),
        ),
    ),
    "link": Command(
        role=Role.LINK,
        module="_link",
        function="link",
        reads=("hashes", "private_key"),
        writes=("linkage",),
        settings=lambda bundle, held: {
            "hashes": FILES["hashes"].each(sites=bundle["sites"]),
            "private_key": _own("private_key", bundle),
            "bundle": _bundle_file(bundle, held),
            "threshold": bundle["linkage"]["threshold"],
            "outputs": [
                FILES["linkage"].written(site, held) for site in bundle["sites"]
            ],
            "linkage_files": bundle["project"]["output"] == MERGED_DATASET,
            "sites": bundle["sites"],
            "delete_key": Role.MERGE in held,
        },
        # The steps after reading get their shares once the sizes of the files
        # are known. Comparing grows with the square of the number of records.
        steps=((msg.STEP_READING_HASHES, 2), (msg.STEP_COMPARING, 98)),
    ),
    "merge": Command(
        role=Role.MERGE,
        module="_merge",
        function="merge",
        reads=("tables", "private_key"),
        writes=("merged",),
        settings=lambda bundle, held: {
            "sites": bundle["sites"],
            "id_column": bundle["patient_id"],
            "tables": bundle["tables"],
            "bundle": _bundle_file(bundle, held),
            "private_key": _own("private_key", bundle),
            "output": FILES["merged"].written(held=held),
            "link_files": [
                *FILES["hashes"].each(sites=bundle["sites"]),
                FILES["private_key"].named(str(Role.LINK)),
            ]
            if Role.LINK in held
            else [],
        },
        steps=(
            (msg.STEP_READING_SITES, 3),
            (msg.STEP_SCANNING, 32),
            (msg.STEP_MERGING, 56),
            (msg.STEP_WRITING_MERGED, 9),
        ),
    ),
    "unpack": Command(
        role=Role.RECIPIENT,
        module="_unpack",
        function="unpack",
        reads=("merged", "private_key"),
        writes=("merged_folder",),
        settings=lambda bundle, held: {
            "role": bundle["role"],
            "merged": FILES["merged"].named(),
            "bundle": _bundle_file(bundle, held),
            "private_key": _own("private_key", bundle),
            "output": FILES["merged_folder"].name,
            "tables": FILES["tables"].named if Role.MERGE in held else None,
        },
        steps=((msg.STEP_UNLOCKING, 1),),
    ),
}


@dataclass(frozen=True)
class RoleFiles:
    """A role's files, as keys of FILES, in the order its commands use them.

    - ``reads`` are files that the user saves in the workspace.
    - ``writes`` are files that the role keeps.
    - ``uploads`` are files that the role sends.
    - ``downloads`` are files that the role receives, except its bundle.
    """

    reads: tuple[str, ...]
    writes: tuple[str, ...]
    uploads: tuple[str, ...]
    downloads: tuple[str, ...]


def _role_files(role: str) -> RoleFiles:
    commands = [command for command in COMMANDS.values() if command.role == role]
    read = dict.fromkeys(key for command in commands for key in command.reads)
    written = dict.fromkeys(key for command in commands for key in command.writes)
    return RoleFiles(
        reads=tuple(k for k in read if k not in written and not FILES[k].sent_to),
        writes=tuple(k for k in written if not FILES[k].sent_to),
        uploads=tuple(k for k in written if FILES[k].sent_to),
        downloads=tuple(k for k in read if FILES[k].sent_to_role == role),
    )


ROLE_FILES = {role: _role_files(role) for role in _coordinator_files.ROLE_KEYS}


def other_bundles(marker: Marker, folder: Path) -> list:
    """List the other bundles in the workspace ``folder`` and its outbox."""
    own = marker.bundle_name
    found = [*Path(folder).glob("*.pprl"), *Path(folder).glob(f"{OUTBOX}/*/*.pprl")]
    return sorted(
        p.relative_to(folder).as_posix()
        for p in found
        if _coordinator_files.is_bundle_name(p.name)
        and p.relative_to(folder).as_posix() != own
    )


def run(command: str, marker: Marker, bundle: dict | None, folder: Path) -> int:
    """Run a role's command in the workspace ``folder``, and return the exit code.

    If the bundle has not arrived, a command with ``checks`` only checks its
    inputs, with the settings in the invitation. If a setting is missing, the
    command stops and names it.
    """
    role_command = COMMANDS[command]
    checking = bool(role_command.checks) and bundle is None
    checking = checking and marker.bundle_name is not None
    if checking:
        found = check_settings(marker, folder)
        if isinstance(found, int):
            return found
        bundle = found
    try:
        settings = role_command.settings(bundle or {}, marker.roles)
    except KeyError as e:
        (setting,) = e.args
        if bundle is None:
            return fail(
                msg.SETTING_NO_BUNDLE(command=f"pprl {command}", setting=setting)
            )
        return fail(
            msg.SETTING_MISSING(
                command=f"pprl {command}",
                setting=setting,
                name=marker.bundle_name,
            )
        )
    if other := other_bundles(marker, folder):
        info_log(msg.INFO_OTHER_BUNDLES(names=_wording.listed(other)))
    if bundle is None:  # Every role command needs a setting from the bundle.
        raise AssertionError
    if checking:
        settings["check_only"] = True
    steps = role_command.bar(bundle["project"]["output"], checking=checking)
    with progress(command, steps):
        module = importlib.import_module(f"{__package__}.{role_command.module}")
        return run_command(
            getattr(module, role_command.function),
            {
                **settings,
                "provenance": provenance(bundle),
                "folder": folder,
            },
        )
