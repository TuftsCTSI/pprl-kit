"""Name the files that pprl's wheel ships, by patterns in its package folder.

The wheel holds every Python file in the package folder, and the data files
that PACKAGE_DATA names. setup.py gives PACKAGE_DATA to setuptools, and
pprl's code fingerprint covers exactly the files that SHIPPED matches, so a
source install and the wheel built from it have the same fingerprint.

This module imports only the standard library so that setup.py can read it
while building the wheel.
"""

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
