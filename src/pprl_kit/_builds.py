"""Say that a workspace, a pprl file or a receipt was made by another build of pprl.

Each records the build that made it: its release, its code and the versions
of its packages (see _shared.Build), and how it was installed (see
_system.install_method). Only the same build may use it, however that build
is installed. This module compares that build with the running one and words
the difference the same way everywhere.
"""

from typing import TYPE_CHECKING

from . import _messages as msg
from . import _system, _wording
from ._installation import CODE
from ._shared import is_other_build, running_build

if TYPE_CHECKING:
    from ._shared import Build
    from ._wording import Message


def other_build(
    build: Build,
    install: dict | None,
    *,
    release: Message,
    same_release: Message,
    location: str | None = None,
    **values: object,
) -> str | None:
    """Say that ``build`` is not the running build, or return None if it is.

    ``release`` is the message for a build of another release, and
    ``same_release`` the one for a build of the same release, which also
    takes what differs, as ``difference``. Each names both builds, as
    ``made_by`` and ``running``, with how each was installed and its version
    of each package that differs, and takes any other ``values`` it needs.
    ``install`` is how ``build`` was installed. Where each was installed is
    named only if ``location``, the folder that held ``build``'s code, is
    given.
    """
    if not is_other_build(build):
        return None
    running = running_build()
    theirs, ours = other_packages(build)
    if build.release == running.release:
        message = same_release
        changed = build.code != running.code, bool(theirs)
        values["difference"] = msg.BUILD_DIFFERENCES[changed]
    else:
        message = release
    return message(
        made_by=_described(build, theirs, install, location),
        running=_described(
            running,
            ours,
            _system.known_install(),
            None if location is None else str(CODE),
        ),
        **values,
    )


def other_packages(build: Build) -> tuple[dict, dict]:
    """Return the packages whose versions differ between ``build`` and this one.

    Return ``build``'s version of each, then the running build's, by name. A
    version is None if that build doesn't have the package, or doesn't record
    it.
    """
    theirs, ours = build.packages, running_build().packages
    differ = [n for n in ours | theirs if theirs.get(n) != ours.get(n)]
    return {n: theirs.get(n) for n in differ}, {n: ours.get(n) for n in differ}


def _described(
    build: Build, packages: dict, install: dict | None, location: str | None
) -> str:
    """Name a build, with how and where it was installed, and ``packages``."""
    values = {
        "release": build.release,
        "code": build.short_code,
        "how": msg.installed(install),
        "packages": msg.BUILD_PACKAGES(packages=msg.versions(packages))
        if packages
        else "",
    }
    if location is None:
        return msg.BUILD(**values)
    return msg.BUILD_AT(**values, location=_wording.supplied(location))
