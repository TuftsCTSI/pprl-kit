"""Manage the workspace: the folder that holds one participant's files and its marker.

The workspace is always the current folder, never a parent of it. The marker says
whose workspace it is, which project it is for, and which build of pprl made it. No
other build works there.

The marker names no bundle set, because the workspace is made before its bundle
arrives, and a later bundle may replace the first.

The marker is separate from the log, because users may edit the log before they
send it. The marker is never sent.
"""

import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from . import _builds, _coordinator_files, _system
from . import _messages as msg
from ._installation import CODE
from ._io import YamlParseError, YamlRepeatedKeyError, for_writing, load_yaml
from ._names import SITE, is_name
from ._shared import (
    Build,
    Role,
    UserFacingError,
    is_packages,
    is_text,
    now,
    ordered_roles,
    participant_name,
    running_build,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import IO

    from ._wording import Message

MARKER_NAME = "pprl-workspace.yml"


class WorkspaceError(UserFacingError):
    """Raised for a folder that pprl cannot work in."""


@dataclass(frozen=True)
class Marker:
    """The contents of a workspace's marker.

    - ``project`` is the project's id.
    - ``roles`` are every role of the participant, in Role's order.
    - ``settings`` is the fingerprint of project.yml when pprl invite checked it.
      Only the coordinator's marker has one.
    - ``install`` and ``location`` only help a message to say which copy of pprl made
      the workspace. ``install`` is None if pprl could not find how it was installed.
      ``location`` is a path on the participant's computer, so the log withholds it.
    """

    workspace: str
    project: str
    roles: tuple[Role, ...]
    site: str | None
    settings: str | None
    release: str
    code: str
    packages: dict[str, str | None]
    install: dict | None
    location: str
    created: str

    @property
    def build(self) -> Build:
        """Return the build of pprl that made the workspace."""
        return Build(self.release, self.code, self.packages)

    @property
    def owner(self) -> str:
        """Return a phrase that says whose workspace this is."""
        return msg.holder(self.roles, self.site)

    @property
    def name(self) -> str:
        """Return the name that the participant's own files start with."""
        return participant_name(self.roles, self.site)

    @property
    def log_name(self) -> str:
        """Return the file name of the workspace's log."""
        return f"{self.name}.log"

    @property
    def bundle_name(self) -> str | None:
        """Return the file name of the workspace's bundle.

        Return None if the participant is only the coordinator, who gets no bundle.
        """
        if self.roles == (Role.COORDINATOR,):
            return None
        return _coordinator_files.bundle_name(self.name)


def _problem(roles: object, site: object, settings: object) -> str | None:
    """Say what is wrong with ``roles``, ``site`` and ``settings``, or return None."""
    if not (
        isinstance(roles, (list, tuple))
        and roles
        and all(role in Role for role in roles)
        and tuple(roles) == ordered_roles(roles)
    ):
        return f"a workspace can't hold the roles {roles!r}"
    if (Role.SITE in roles) != (site is not None):
        return "a site's workspace, and only a site's, has a site"
    if site is not None and not (isinstance(site, str) and is_name(site, SITE)):
        return f"a site can't be named {site!r}"
    if (Role.COORDINATOR in roles) != (settings is not None):
        return "the coordinator's workspace, and only that, has settings"
    return None


def create(
    folder: Path,
    *,
    project: str,
    roles: Iterable[str],
    site: str | None = None,
    settings: str | None = None,
) -> Marker:
    """Make the existing folder ``folder`` a workspace, and return its marker.

    ``project`` is the project's id. ``settings`` is the fingerprint of project.yml,
    for the coordinator only. Raise FileExistsError if the folder already has a
    marker.
    """
    listed = tuple(roles)
    problem = _problem(listed, site, settings)
    if problem is not None:
        raise ValueError(problem)
    held = tuple(Role(role) for role in listed)
    build = running_build()
    marker = Marker(
        workspace=str(uuid.uuid4()),
        project=str(project),
        roles=held,
        site=site,
        settings=settings,
        release=build.release,
        code=build.code,
        packages=dict(build.packages),
        install=_system.known_install(),
        location=str(CODE),
        created=now().isoformat(timespec="seconds"),
    )
    with for_writing(Path(folder) / MARKER_NAME) as handle:
        _write(handle, marker)
    return marker


def _write(handle: IO[str], marker: Marker) -> None:
    handle.write(msg.MARKER_HEADER)
    # safe_dump cannot write a Role.
    contents = asdict(marker) | {"roles": [str(role) for role in marker.roles]}
    yaml.safe_dump(contents, handle, sort_keys=False, allow_unicode=True)


def _valid(contents: object) -> bool:
    """Tell whether a marker's contents have the form that ``create`` writes."""
    names = {f.name for f in fields(Marker)}
    if not isinstance(contents, dict) or set(contents) != names:
        return False
    if _problem(contents["roles"], contents["site"], contents["settings"]):
        return False
    if contents["install"] is not None and not _system.is_install(contents["install"]):
        return False
    if not is_packages(contents["packages"]):
        return False
    checked = ("roles", "site", "settings", "packages", "install")
    return all(is_text(v) for name, v in contents.items() if name not in checked)


def is_workspace(folder: Path) -> bool:
    """Tell whether ``folder`` holds a marker, even one that pprl cannot read."""
    return (Path(folder) / MARKER_NAME).is_file()


def read(folder: Path) -> Marker:
    """Read the marker in ``folder``.

    Raise WorkspaceError if there is none, or if pprl cannot read it.
    """
    if not is_workspace(folder):
        raise WorkspaceError(msg.NOT_A_WORKSPACE())
    try:
        contents = load_yaml(Path(folder) / MARKER_NAME)
    except OSError, UnicodeDecodeError, YamlParseError, YamlRepeatedKeyError:
        raise WorkspaceError(msg.MARKER_DAMAGED()) from None
    if not _valid(contents) or not isinstance(contents, dict):
        raise WorkspaceError(msg.MARKER_DAMAGED())
    return Marker(
        workspace=contents["workspace"],
        project=contents["project"],
        roles=tuple(Role(role) for role in contents["roles"]),
        site=contents["site"],
        settings=contents["settings"],
        release=contents["release"],
        code=contents["code"],
        packages=contents["packages"],
        install=contents["install"],
        location=contents["location"],
        created=contents["created"],
    )


def verify(marker: Marker) -> None:
    """Raise WorkspaceError if another build made the workspace."""
    problem = other_build(
        marker,
        release=msg.WORKSPACE_OTHER_RELEASE,
        same_release=msg.WORKSPACE_SAME_RELEASE,
    )
    if problem is not None:
        raise WorkspaceError(problem)


def other_build(
    marker: Marker, *, release: Message, same_release: Message
) -> str | None:
    """Say that another build made the workspace, or return None if this one did.

    ``release`` is the message for a build of another release, and ``same_release``
    is the message for another build of the same release.
    """
    return _builds.other_build(
        marker.build,
        marker.install,
        release=release,
        same_release=same_release,
        location=marker.location,
    )
