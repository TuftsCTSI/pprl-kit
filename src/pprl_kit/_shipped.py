"""Name the files that pprl's wheel ships, and fingerprint them.

The build of the wheel and the fingerprint use the same list, so a source install
and the wheel built from it have the same fingerprint.

This module imports only the standard library, because the build runs it on its
own.
"""

import hashlib
from pathlib import Path, PurePosixPath

# The files that the wheel ships besides Python files, as glob patterns.
PACKAGE_DATA = (
    "derived/*/*/LICENSE",
    "derived/*/*/README.md",
    "process.yml",
    "py.typed",
    "templates/*.typ",
    "templates/parts/*.typ",
    "templates/steps/*.typ",
)

SHIPPED = ("**/*.py", *PACKAGE_DATA)


def shipped(package: Path) -> list[str]:
    """List the files in ``package`` that the wheel ships, sorted.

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
    """Return the SHA-256 of the paths and contents of the files that pprl ships.

    ``package`` is pprl's own package folder by default. The same code has the same
    fingerprint however it was installed. For this, a Windows line ending counts as
    a newline, and other files in the folder do not count.
    """
    package = Path(__file__).parent if package is None else Path(package)
    digest = hashlib.sha256()
    for name in shipped(package):
        contents = (package / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\0{len(contents)}\0".encode())
        digest.update(contents)
    return digest.hexdigest()
