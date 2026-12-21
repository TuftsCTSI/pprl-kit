"""Check that pprl's installed metadata belongs to the code that is running.

pprl's release, and how it was installed, come from the metadata that
installing it left on Python's path. Both are wrong if that metadata belongs
to another copy of pprl: when a copy of the package folder, or a checkout put
on Python's path, runs in place of the copy that was installed, or when the
metadata outlives the code it was installed with. pprl checks this before any
command, and refuses to run if they disagree.

The installed metadata belongs to the running code if:

- it was installed beside the running package, so that its package's
  ``__init__.py`` is the running one, as for a wheel or a source install, or
- it is an editable install of a folder that holds the running code, and the
  release it names is the one in that folder's project file.
"""

import json
import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import Distribution, distributions
from pathlib import Path

from . import _messages as msg
from ._shared import DISTRIBUTION, PACKAGE

# The running code: the package folder that holds this module.
CODE = Path(__file__).parent
# The file that every copy of pprl's package holds.
INIT = "__init__.py"


@dataclass(frozen=True)
class Checkout:
    """A source checkout of pprl, which holds its package in ``src``."""

    folder: Path
    release: str


@dataclass(frozen=True)
class Installed:
    """The installed metadata of pprl, and the code it describes."""

    metadata: Path  # The metadata's own folder
    release: str
    code: Path  # The package folder, or for an editable install its folder
    editable: bool


@dataclass(frozen=True)
class Mismatch:
    """Running code whose installed metadata belongs to other code, or is missing."""

    code: Path
    release: str | None  # The running code's release, if it can be told
    checkout: Checkout | None  # The checkout that holds the running code
    installed: Installed | None  # The metadata on Python's path, if any


def mismatch(code: Path = CODE, path: list[str] | None = None) -> Mismatch | None:
    """Find out whether the installed metadata belongs to the code in ``code``.

    The metadata is the first that ``path`` (by default Python's path)
    holds for pprl-kit. Return None if it belongs to the code, or else what
    is running and what is installed.
    """
    found = distributions(name=DISTRIBUTION, path=sys.path if path is None else path)
    dist = next(iter(found), None)
    installed = None if dist is None else _installed(dist)
    checkout = _checkout(code)
    if installed is not None and _describes(installed, code, checkout):
        return None
    release = checkout.release if checkout else _own_release(code)
    return Mismatch(code=code, release=release, checkout=checkout, installed=installed)


def refusal(found: Mismatch) -> str:
    """Say what is running and what is installed, and which to remove or run.

    If the running code is a checkout, the fix runs pprl from it with uv,
    which installs the checkout's own metadata. Otherwise it removes
    whichever copy is left over: the metadata if the code it describes is
    gone, and the running copy if not.
    """
    known = f"pprl-kit {found.release}" if found.release else None
    code = {"code": found.code, "code_release": known or msg.RELEASE_UNKNOWN}
    if found.checkout is not None:
        code["checkout"] = found.checkout.folder
    installed = found.installed
    if installed is None:
        if found.checkout is not None:
            return msg.NO_METADATA_CHECKOUT(**code)
        return msg.NO_METADATA(**code)
    code |= {
        "metadata": installed.metadata,
        "release": installed.release,
        "described": installed.code,
    }
    if found.checkout is not None:
        return msg.OTHER_METADATA_CHECKOUT(**code)
    if not installed.code.is_dir():
        return msg.STALE_METADATA(**code)
    return msg.OTHER_METADATA_COPY(**code)


def _installed(dist: Distribution) -> Installed:
    """Describe the installed metadata ``dist``, and the code it was installed with.

    The metadata of a wheel or of a source install sits beside the package
    folder it installed, in the folder that its files are listed from.
    """
    site = Path(str(dist.locate_file("")))
    metadata = next(
        (site / file.parent for file in dist.files or [] if file.name == "METADATA"),
        site,
    )
    folder = _editable_folder(dist)
    if folder is not None:
        return Installed(metadata, dist.version, folder, editable=True)
    return Installed(metadata, dist.version, site / PACKAGE, editable=False)


def _editable_folder(dist: Distribution) -> Path | None:
    """Return the folder that ``dist`` is an editable install of, or None.

    An installer records it in direct_url.json, as a file URL (PEP 610).
    """
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
        if not direct["dir_info"].get("editable"):
            return None
        return Path.from_uri(direct["url"])
    except ValueError, LookupError, TypeError, AttributeError:
        return None


def _describes(installed: Installed, code: Path, checkout: Checkout | None) -> bool:
    """Tell whether ``installed`` is the metadata of the code in ``code``."""
    if not installed.editable:
        return _same(installed.code / INIT, code / INIT)
    if not any(_same(installed.code, folder) for folder in (code, *code.parents)):
        return False
    return checkout is None or checkout.release == installed.release


def _checkout(code: Path) -> Checkout | None:
    """Return the checkout that holds the package in ``code``, or None if it isn't one.

    A checkout holds the package in its ``src`` folder, and names pprl-kit
    and its release in its project file.
    """
    if code.parent.name != "src":
        return None
    folder = code.parent.parent
    try:
        project = tomllib.loads((folder / "pyproject.toml").read_text("utf-8"))[
            "project"
        ]
    except OSError, UnicodeError, ValueError, LookupError, TypeError:
        return None
    if project.get("name") != DISTRIBUTION or not isinstance(
        project.get("version"), str
    ):
        return None
    return Checkout(folder, project["version"])


def _own_release(code: Path) -> str | None:
    """Return the release of the metadata beside ``code`` that lists it, or None.

    A wheel installs its metadata in the folder that holds the package, so a
    copy that was installed has it there, even if other metadata comes first
    on Python's path.
    """
    for dist in distributions(name=DISTRIBUTION, path=[str(code.parent)]):
        installed = _installed(dist)
        if not installed.editable and _same(installed.code / INIT, code / INIT):
            return installed.release
    return None


def _same(first: Path, second: Path) -> bool:
    """Tell whether two paths are the same file or folder, both of which exist."""
    try:
        return first.samefile(second)
    except OSError:
        return False


def check() -> str | None:
    """Return the message that refuses to run, or None if pprl may run."""
    found = mismatch()
    return None if found is None else refusal(found)
