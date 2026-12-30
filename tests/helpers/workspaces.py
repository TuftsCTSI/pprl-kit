"""Make workspaces, and run pprl's commands in them.

Every workspace belongs to the test project, and has its owner's test keys.
"""

import contextlib
import io
import os
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import yaml

from pprl_kit import _coordinator_files, _locking, _pprl_file, _project
from pprl_kit._config import fingerprint
from pprl_kit._io import read_text
from pprl_kit._pprl_file import file_name
from pprl_kit._workspace import MARKER_NAME, is_workspace
from pprl_kit._workspace import create as create_workspace
from pprl_kit._workspace import read as read_workspace
from pprl_kit.cli import main
from tests.helpers.bundles import write_bundle
from tests.helpers.keys import (
    SITELESS_ROLES,
    coordinator_key_file,
    public_key_members,
    write_owner_key_pair,
    write_site_keys,
)
from tests.helpers.output import strip_ansi
from tests.helpers.project import (
    PROJECT_SETTINGS,
    SITES,
    TEST_PROJECT,
    key_provenance,
    project_sites,
    write_yaml,
)
from tools import sweep
from tools.synth import __main__ as synth

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Sequence

    import pytest

    from pprl_kit._workspace import Marker

# Where pprl destroy leaves a receipt.
RECEIPT_GLOB = "outbox/coordinator/*.receipt*.txt"


def make_workspace(
    folder: Path,
    role: str = "site",
    site: str | None = "site_a",
    project: dict | None = None,
    **settings: object,
) -> Marker:
    """Make ``folder`` a workspace, with its keys and its bundle, and return the marker.

    ``settings`` replace those in the bundle.

    A coordinator's workspace has no bundle, and also no invitations or guides. Unless
    it already has a project.yml, it gets the test project's, with ``project`` replacing
    any of the settings. The marker is as if pprl invite had checked it.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if role != "site":
        site = None
    fixed = None
    if role == "coordinator":
        if not (folder / "project.yml").exists():
            write_yaml(folder / "project.yml", PROJECT_SETTINGS | (project or {}))
        fixed = fingerprint(folder / "project.yml")
    create_workspace(
        folder, project=TEST_PROJECT, roles=[role], site=site, settings=fixed
    )
    if role == "site":
        write_site_keys(folder)
    if role in SITELESS_ROLES:
        write_owner_key_pair(folder, role)
    if role == "coordinator":
        key_file = coordinator_key_file()
        _pprl_file.write(
            folder / key_file.path,
            "private_key",
            key_file.members,
            provenance=key_provenance(),
        )
    else:
        write_bundle(folder, **settings)
    return read_workspace(folder)


@contextlib.contextmanager
def cli_in(directory: Path | str) -> Generator[None]:
    """Run the block in ``directory``, made a workspace first if it is not one."""
    directory = Path(directory)
    if not is_workspace(directory):
        make_workspace(directory)
    with contextlib.chdir(directory):
        yield


def write_invitations(folder: Path, sites: Sequence[str] = SITES) -> None:
    """Write every role's invitation in the coordinator's outbox."""
    signing = _locking.public_signing_key(coordinator_key_file())
    checks = {
        "patient_id": PROJECT_SETTINGS["patient_id"],
        "fields": PROJECT_SETTINGS["fields"],
        "tables": _project.site_tables(cast("dict", PROJECT_SETTINGS["tables"])),
    }
    for owner in (*sites, *SITELESS_ROLES):
        role, site = (owner, None) if owner in SITELESS_ROLES else ("site", owner)
        _coordinator_files.write_invitation(
            Path(folder) / "outbox" / owner / _coordinator_files.invitation_name(owner),
            {
                "project": {
                    "id": TEST_PROJECT,
                    "name": PROJECT_SETTINGS["name"],
                    "output": PROJECT_SETTINGS["output"],
                },
                "roles": [role],
                "site": site,
                "signing": signing,
                **(checks if site else {}),
            },
        )


def invitations_workspace(folder: Path) -> Path:
    """Make the coordinator's workspace, with every invitation. Return the folder."""
    folder = Path(folder)
    make_workspace(folder, role="coordinator")
    write_invitations(folder)
    return folder


def save_public_keys(folder: Path, sites: Sequence[str] = SITES) -> None:
    """Save every role's public key file in the coordinator's workspace."""
    for owner in (*sites, *SITELESS_ROLES):
        site = None if owner in SITELESS_ROLES else owner
        _pprl_file.write(
            Path(folder) / file_name("public_key", owner),
            "public_key",
            public_key_members(owner),
            provenance=key_provenance(site),
        )


def coordinator_workspace(folder: Path, **settings: object) -> Marker:
    """Make the coordinator's workspace, with every bundle, and return the marker.

    ``settings`` replace those in the test project's project.yml.
    """
    make_workspace(folder, role="coordinator", project=settings)
    save_public_keys(folder, project_sites(PROJECT_SETTINGS | settings))
    rc, output = run_in(folder, ["bundles"])
    assert rc == 0, output
    return read_workspace(folder)


@contextlib.contextmanager
def _typing(answers: str | None) -> Generator[None]:
    """Run the block with ``answers`` as what the user types, if they are given."""
    if answers is None:
        yield
        return
    typed, sys.stdin = sys.stdin, io.StringIO(answers)
    try:
        yield
    finally:
        sys.stdin = typed


# The developer tools, which are not pprl commands.
TOOLS = {"synth": synth.main, "sweep": sweep.main}


def run_line(argv: list[str]) -> int:
    """Run pprl, or a developer tool, with ``argv``."""
    if argv and argv[0] in TOOLS:
        return TOOLS[argv[0]](argv[1:])
    return main(argv)


def run_in(
    folder: Path, argv: list[str], answers: str | None = None
) -> tuple[int, str]:
    """Run pprl, or a developer tool, in ``folder``, and type ``answers`` if it asks.

    Return the exit code and everything shown, without color codes.
    """
    out = io.StringIO()
    with (
        contextlib.chdir(folder),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(out),
        _typing(answers),
    ):
        rc = run_line(argv)
    return rc, strip_ansi(out.getvalue())


class _Junction:
    """A directory entry that looks like a junction to a folder, as on Windows."""

    def __init__(self, entry: os.DirEntry) -> None:
        self._entry = entry

    def __getattr__(self, name: str) -> object:
        return getattr(self._entry, name)

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:  # noqa: ARG002 (as DirEntry has it)
        return True

    def is_symlink(self) -> bool:
        return False

    def is_junction(self) -> bool:
        return True


def make_junction(link: Path, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``link`` a junction to ``folder``: Windows' own link between folders.

    Python does not count a junction as a symbolic link. Only Windows has them, so
    elsewhere a symbolic link is made to look like one.
    """
    if sys.platform == "win32":
        import _winapi  # noqa: PLC0415 (only on Windows)

        _winapi.CreateJunction(str(folder), str(link))
        return
    link.symlink_to(folder, target_is_directory=True)
    scandir, islink = os.scandir, os.path.islink

    def is_it(path: object) -> bool:
        return os.fspath(cast("str", path)) == str(link)

    @contextlib.contextmanager
    def scanned(path: str = ".") -> Generator[Iterator]:
        with scandir(path) as entries:
            yield (_Junction(e) if is_it(e.path) else e for e in entries)

    monkeypatch.setattr(os, "scandir", scanned)
    monkeypatch.setattr(os.path, "islink", lambda p: not is_it(p) and islink(p))
    monkeypatch.setattr(os.path, "isjunction", is_it)


def files_in(folder: Path) -> list[str]:
    """List every file and folder under ``folder``, with / in names on every system."""
    folder = Path(folder)
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def open_to_others(folder: Path, names: Iterable[str]) -> list[str]:
    """List those of ``names`` that other users can access, such as "755 merged".

    On Windows, this finds nothing, because a file's mode does not show it.
    """
    if os.name == "nt":
        return []
    modes = {name: stat.S_IMODE((folder / name).lstat().st_mode) for name in names}
    return [f"{mode:o} {name}" for name, mode in modes.items() if mode & 0o077]


def rewrite_marker(folder: Path, **changes: object) -> None:
    """Change values in a workspace's marker, as an editor would."""
    path = Path(folder) / MARKER_NAME
    contents = yaml.safe_load(read_text(path)) | changes
    write_yaml(path, contents, replace=True)
