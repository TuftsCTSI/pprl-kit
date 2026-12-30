"""Compare the build that made something with the running build.

Each workspace, pprl file and receipt records the build that made it. Only
the same build may use it, however that build is installed.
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
    ``same_release`` is the message for another build of the same release.
    Each message is filled in with both builds, and with ``values``.

    ``install`` is how ``build`` was installed. ``location`` is the folder that
    held its code. Give it only to show where each build was installed.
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

    Return the versions that ``build`` has, then those of the running build. A
    version is None if a build does not have the package, or does not record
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
