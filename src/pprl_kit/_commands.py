"""Define each role's commands, the files they use, and the bundle they read.

A command takes nothing from the user except the workspace it runs in, and
no file argument. Its settings come from the workspace's bundle, and its files
have fixed names. For site_a, and the other roles:

    site     init   site_a.invitation.pprl
                        -> site_a.private_key.pprl,
                           outbox/coordinator/site_a.public_key.pprl
             hash   tables/<table>.csv, patients.csv, site_a.private_key.pprl
                        -> site_a.prepared.pprl,
                           outbox/link/site_a.hashes.pprl
             pack   site_a.prepared.pprl, site_a.private_key.pprl,
                    site_a.linkage.pprl, outbox/link/site_a.hashes.pprl
                        -> outbox/merge/site_a.tables.pprl
                    then deletes the exports, the prepared file, the
                    linkage file and the hash file
    link     init   link.invitation.pprl
                        -> link.private_key.pprl,
                           outbox/coordinator/link.public_key.pprl
             link   site_X.hashes.pprl for every site, link.private_key.pprl
                        -> outbox/site_X/site_X.linkage.pprl for each site
                    then deletes every hash file
    merge    init   merge.invitation.pprl
                        -> merge.private_key.pprl,
                           outbox/coordinator/merge.public_key.pprl
             merge  site_X.tables.pprl for every site, merge.private_key.pprl
                        -> outbox/recipient/merged.pprl
    recipient
             init   recipient.invitation.pprl
                        -> recipient.private_key.pprl,
                           outbox/coordinator/recipient.public_key.pprl
             unpack merged.pprl, recipient.private_key.pprl
                        -> merged/<table>.csv
                    then deletes merged.pprl

In a linkage report project, which has no tables, a site exports only its
patient file, and pprl hash writes the hash file alone. pprl link writes no
linkage file, and nothing is packed, merged or unpacked.

A file for a role that the writer's participant also holds is not sent, and
stays in the workspace: a merge agent who is the recipient has merged.pprl
there, and their pprl unpack deletes the sites' tables files too. A link
agent who is also the merge agent has their pprl link delete
link.private_key.pprl with the hash files, and their pprl merge refuses to
run while either is in the workspace.

Every command but init also reads the role's bundle, site_a.bundle.pprl,
link.bundle.pprl and so on, which the coordinator sends once every public
key is in. A site's bundle holds the locked secret, the merge agent's the
recipient's public key, and the recipient's the merge agent's public
signing key. Until a site's bundle arrives, pprl hash checks the site's
exports with the settings in its invitation, and writes nothing.

The coordinator writes the rest: each role's invitation, bundle and guide,
in outbox/<role>/. A coordinator who is also a site's participant has the
site's files in their own workspace, with no invitation: pprl invite makes
the site's key pair there, with site_a.public_key.pprl beside the private
key, pprl bundles writes site_a.bundle.pprl there, and until it does, pprl
hash checks the exports with the settings in project.yml.

Each command names the files it reads and writes, as keys of ``FILES``. Each
role's files (``ROLE_FILES``) follow from its commands' files.

Every pprl file a command reads must belong to this workspace's project
and, but for the key pair, to its bundle's set. Any command can be started
in any workspace. If the bundle lacks a setting the command needs, the
command stops and names the setting.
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
    """Return the provenance of a command's files.

    This is the project, bundle set and site. Every pprl file the command
    reads must belong to them, and every file it writes is for them.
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
    """Return the settings of one part of the bundle in the workspace ``folder``.

    ``marker`` is the workspace's marker. The part is ``role``'s, if the
    workspace holds that role, and otherwise that of its naming role (see
    _shared.naming_role), whose settings then lack what a command of
    ``role`` needs. The part is opened with its role's private key, and
    must be for this workspace's project, that role and its site. Raise
    WorkspaceError if not. Return None for the workspace of a coordinator who
    holds no other role, which has no bundle, and with ``missing_ok``, for a
    workspace whose bundle has not arrived. Any set of bundles will do: the
    bundle's set is the one every file a command reads must belong to.
    """
    name = marker.bundle_name
    if name is None:  # This is the workspace of a coordinator alone.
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
    """Return the settings that check a site's exports, before its bundle arrives.

    ``marker`` is the marker of the workspace ``folder``. They are in its
    invitation (see ``invitation_settings``), or for a coordinator who is
    also a site's participant, in project.yml, unchanged since pprl invite.
    Return them as a bundle's part gives them, without a bundle set. If they
    can't be read, report the problem and return the exit code.
    """
    if Role.COORDINATOR not in marker.roles:
        try:
            return invitation_settings(marker, folder)
        except WorkspaceError as e:
            return fail(str(e))
    # project.yml's checks need pandas, which every command should not load.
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

    ``marker`` is the workspace's marker, and the invitation must be for its
    project and site. It is the settings' source until the bundle arrives,
    so if it is missing or can't be used, raise WorkspaceError, which asks
    for the bundle.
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

    It must belong to the workspace's project and site. Raise WorkspaceError
    if there is none, and PprlFileError if it cannot be used. A link agent
    who is also the merge agent has no link agent's key once pprl link has
    run, and is told so.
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
    """List the site's files, keyed by what they are (see site_files)."""
    return site_files(bundle["site"])


def _written(key: str, bundle: dict, held: Sequence[str]) -> str:
    """Return where FILES[key] is written in the workspace of ``bundle``'s role.

    ``held`` are the roles of the workspace's participant (see File.written).
    """
    return FILES[key].written(bundle.get("site"), held)


def _bundle_file(bundle: dict, held: Sequence[str]) -> str:
    """Return the file name of the workspace's bundle, of which ``bundle`` is a part.

    It is named for the workspace's participant, who holds the roles ``held``.
    """
    return _coordinator_files.bundle_name(participant_name(held, bundle.get("site")))


def _own(key: str, bundle: dict) -> str:
    """Return the name of FILES[key] as the owner of ``bundle``'s workspace has it.

    A file of the workspace's own, such as its private key, is named for the
    site, or else for the role.
    """
    return FILES[key].named(owner_name(bundle["role"], bundle.get("site")))


@dataclass(frozen=True)
class Command:
    """A role's command and what it needs to run.

    It records the role whose guide lists the command, the module and name of
    the function it runs, and the files it reads and writes (keys of FILES).
    It also records how to build the function's settings from the bundle's
    part for the role, the roles that the workspace holds, and the fixed
    file names, and the steps of its progress bar, with each step's
    share of the bar. ``run`` imports the module, and adds the provenance and
    the folders.

    ``merging_steps`` names the steps that only a merged dataset project has.

    A command that can check its inputs before the bundle arrives names the
    steps of that check in ``checks``. It then builds its settings from the
    invitation's, with None for each setting that only the bundle holds,
    and the function is told to ``check_only``.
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

        ``output`` is the project's, and ``checking`` tells whether the run
        only checks the command's inputs. The shares of the steps left out
        are not made up for: the bar takes the shares as relative.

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
        Role.SITE,
        "_hash",
        "hash_site",
        ("tables_folder", "patients", "private_key"),
        ("prepared", "hashes"),
        lambda bundle, held: {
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
        # Writing the prepared file has two steps: first the working files,
        # then the pprl file.
        (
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
        Role.SITE,
        "_pack",
        "pack",
        ("prepared", "private_key", "linkage", "hashes"),
        ("tables",),
        lambda bundle, held: {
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
        (
            (msg.STEP_READING_PREPARED, 2),
            (msg.STEP_REPLACING_IDS, 43),
            (msg.STEP_CHECKING_TABLES, 16),
            (msg.STEP_SORTING, 23),
            (msg.STEP_WRITING_PACKED, 16),
        ),
    ),
    "link": Command(
        Role.LINK,
        "_link",
        "link",
        ("hashes", "private_key"),
        ("linkage",),
        lambda bundle, held: {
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
        # Reading gets a small fixed share. The other steps get their shares
        # once the file sizes are known (see _link.work). Comparing grows with
        # the square of the number of records, so it takes up nearly all of a
        # large linkage.
        ((msg.STEP_READING_HASHES, 2), (msg.STEP_COMPARING, 98)),
    ),
    "merge": Command(
        Role.MERGE,
        "_merge",
        "merge",
        ("tables", "private_key"),
        ("merged",),
        lambda bundle, held: {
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
        # Reading checks that every site's file is complete. Scanning and
        # merging each decrypt and read every table.
        (
            (msg.STEP_READING_SITES, 3),
            (msg.STEP_SCANNING, 32),
            (msg.STEP_MERGING, 56),
            (msg.STEP_WRITING_MERGED, 9),
        ),
    ),
    # unpack takes the bundle's role, and runs only in the recipient's
    # workspace: it reads no setting from the recipient's bundle.
    "unpack": Command(
        Role.RECIPIENT,
        "_unpack",
        "unpack",
        ("merged", "private_key"),
        ("merged_folder",),
        lambda bundle, held: {
            "role": bundle["role"],
            "merged": FILES["merged"].named(),
            "bundle": _bundle_file(bundle, held),
            "private_key": _own("private_key", bundle),
            "output": FILES["merged_folder"].name,
            "tables": FILES["tables"].named if Role.MERGE in held else None,
        },
        ((msg.STEP_UNLOCKING, 1),),
    ),
}


@dataclass(frozen=True)
class RoleFiles:
    """A role's files, as keys of FILES, in the order its commands use them.

    - ``reads``: files the user saves in the workspace for the role.
    - ``writes``: files the role writes there for itself.
    - ``uploads``: files the role writes to its outbox to send.
    - ``downloads``: files the role receives from earlier roles, apart from
      its bundle.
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


# The files of each role that runs commands on data.
ROLE_FILES = {role: _role_files(role) for role in _coordinator_files.ROLE_KEYS}


def other_bundles(marker: Marker, folder: Path) -> list:
    """List the bundles in the workspace ``folder`` or its outbox, other than its own.

    Commands leave these bundles alone, but log them.
    """
    own = marker.bundle_name
    found = [*Path(folder).glob("*.pprl"), *Path(folder).glob(f"{OUTBOX}/*/*.pprl")]
    return sorted(
        p.relative_to(folder).as_posix()
        for p in found
        if _coordinator_files.is_bundle_name(p.name)
        and p.relative_to(folder).as_posix() != own
    )


def run(command: str, marker: Marker, bundle: dict | None, folder: Path) -> int:
    """Run a role's command in the workspace ``folder`` and return the exit code.

    The command gets the bundle's settings and provenance, and the workspace
    as its folder. It stops, naming the setting, if the
    workspace has no bundle (the coordinator's) or if the bundle lacks a
    setting the command needs. A command with ``checks``, in a workspace
    whose bundle has not arrived, checks its inputs with the invitation's
    settings instead.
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
