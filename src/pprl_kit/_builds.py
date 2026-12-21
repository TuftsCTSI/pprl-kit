"""Say that a workspace or a pprl file was made by another build of pprl.

Each records the build that made it: its release and its code (see
_shared.Build), and how it was installed (see _system.install_method). Only
the same build may use it, however that build is installed. This module
compares that build with the running one and words the difference the same
way for both.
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
    code: Message,
    location: str | None = None,
    **values: object,
) -> str | None:
    """Say that ``build`` is not the running build, or return None if it is.

    ``release`` is the message for a build of another release, and ``code``
    the one for other code of the same release. Each names both builds, as
    ``made_by`` and ``running``, with how each was installed, and takes any
    other ``values`` it needs. ``install`` is how ``build`` was installed.
    Where each was installed is named only if ``location``, the folder that
    held ``build``'s code, is given.
    """
    if not is_other_build(build):
        return None
    running = running_build()
    message = code if build.release == running.release else release
    return message(
        made_by=_described(build, install, location),
        running=_described(
            running,
            _system.known_install(),
            None if location is None else str(CODE),
        ),
        **values,
    )


def _described(build: Build, install: dict | None, location: str | None) -> str:
    """Name a build, with how it was installed and, if given, where."""
    values = {
        "release": build.release,
        "code": build.short_code,
        "how": msg.installed(install),
    }
    if location is None:
        return msg.BUILD(**values)
    return msg.BUILD_AT(**values, location=_wording.supplied(location))
