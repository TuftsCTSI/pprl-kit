"""Name the files that pprl's wheel ships, and fingerprint them.

The wheel holds every Python file in the package folder, and the data files
that PACKAGE_DATA names. setup.py gives PACKAGE_DATA to setuptools, and
pprl's code fingerprint covers exactly the files that SHIPPED matches, so a
source install and the wheel built from it have the same fingerprint.

This module imports only the standard library so that setup.py can read it
while building the wheel.
"""

import hashlib
from pathlib import Path, PurePosixPath

# The files besides Python files that the wheel ships, as glob patterns in
# the package folder.
PACKAGE_DATA = (
    "derived/*/*/LICENSE",
    "derived/*/*/README.md",
    "process.yml",
    "py.typed",
    "templates/*.typ",
    "templates/parts/*.typ",
    "templates/steps/*.typ",
)

# Every file the wheel ships. Each folder in the package folder is a
# package, so the wheel holds the Python files at any depth.
SHIPPED = ("**/*.py", *PACKAGE_DATA)


def shipped(package: Path) -> list[str]:
    """Return the path of each file in ``package`` that SHIPPED matches, sorted.

    Each path is relative to ``package``, with forward slashes.
    """
    package = Path(package)
    names = (
        PurePosixPath(path.relative_to(package).as_posix())
        for path in package.rglob("*")
        if path.is_file()
    )
    return sorted(
        str(name)
        for name in names
        if any(name.full_match(pattern) for pattern in SHIPPED)
    )


def code_fingerprint(package: Path | None = None) -> str:
    """Return the SHA-256 of the files that pprl ships, as installed.

    It covers each file in pprl's package folder (``package``, by default
    this module's folder) that SHIPPED matches: its path in the folder and
    its contents, in the order of their paths. Each CRLF line ending is read
    as LF, so a checkout with Windows line endings gives the same
    fingerprint. The same code gives the same fingerprint however it was
    installed, from a wheel or from source, and other files in the folder
    don't change it.
    """
    package = Path(__file__).parent if package is None else Path(package)
    digest = hashlib.sha256()
    for name in shipped(package):
        contents = (package / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\0{len(contents)}\0".encode())
        digest.update(contents)
    return digest.hexdigest()
