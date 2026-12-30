"""Pin the exact version of every package that pprl runs with.

    uv run --frozen python -m tests.pins
    uv run --frozen python -m tests.pins --upgrade

The loose requirements under [tool.pprl] requires, in pyproject.toml, are written by
hand. This tool:

1. resolves them, with uv.lock's versions, or with --upgrade, the newest ones they allow
2. writes every package that they bring in, directly or indirectly, with its exact
   version, into [project] dependencies
3. runs `uv lock`

The wheel declares these dependencies. So `uv tool install` of the wheel installs the
versions that the tests ran with, at every site, on any day. A package installed from a
URL also has its wheel's SHA-256 from uv.lock, so uv installs only those exact bytes.
"""

import re
import sys
import tomllib
from pathlib import Path

from pprl_kit._io import read_text, write_text
from tests.commands import run_text

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
LOCK = ROOT / "uv.lock"
# A requirement installed from a URL.
_DIRECT = re.compile(r"^(?P<name>\S+) @ (?P<url>[^\s#;]+)(?:#\S*)?(?P<rest>.*)$")
# The [project] dependencies.
_PINS = re.compile(r"^dependencies = \[\n.*?^\]\n", re.MULTILINE | re.DOTALL)
_HEADER = (
    "# Every package pprl runs with, at its exact version: written by\n"
    "# `uv run --frozen python -m tests.pins` from [tool.pprl] requires; do not edit\n"
)


def _uv(*args: str, cwd: Path) -> str:
    return run_text(["uv", *args], cwd=cwd, check=True, capture_output=True).stdout


def resolved(*, upgrade: bool = False) -> list:
    """List every package that the loose requirements bring in, as pins.

    To resolve them, write them in place of the pins, and lock the project. This keeps
    uv.lock's versions. Then put pyproject.toml back.
    """
    text = read_text(PYPROJECT)
    loose = "".join(f"  {requirement!r},\n" for requirement in requirements())
    try:
        write_text(PYPROJECT, _write(text, loose), replace=True)
        _uv("lock", *(["--upgrade"] if upgrade else []), cwd=ROOT)
        pins = locked()
    finally:
        write_text(PYPROJECT, text, replace=True)
    return pins


def locked() -> list:
    """List every package that uv.lock installs to run pprl, as pins.

    A pin looks like ``numpy==2.5.0``, with any environment marker. A package installed
    from a URL has ``#sha256=`` and its wheel's hash after the URL.
    """
    exported = _uv(
        "export",
        "--frozen",
        "--no-dev",
        "--no-hashes",
        "--no-emit-project",
        "--no-header",
        "--no-annotate",
        cwd=ROOT,
    )
    hashes = _wheel_hashes()
    return [
        _with_hash(line, hashes)
        for line in exported.splitlines()
        if line and not line.startswith("#")
    ]


def _wheel_hashes() -> dict:
    """Return the ``sha256:...`` of each wheel that uv.lock installs from a URL."""
    hashes = {}
    for package in tomllib.loads(read_text(LOCK)).get("package", []):
        url = package.get("source", {}).get("url")
        if url is None:
            continue
        for wheel in package.get("wheels", []):
            if wheel.get("url", "").split("#")[0] == url.split("#")[0]:
                hashes[url.split("#")[0]] = wheel["hash"]
    return hashes


def _with_hash(line: str, hashes: dict) -> str:
    """Return a pin, with its wheel's hash if it names a URL."""
    match = _DIRECT.match(line)
    if match is None:
        return line
    url = match["url"]
    algorithm, _, digest = hashes.get(url, "").partition(":")
    if algorithm != "sha256" or not digest:
        reason = f"uv.lock has no SHA-256 for {url}"
        raise ValueError(reason)
    return f"{match['name']} @ {url}#sha256={digest}{match['rest']}"


def _write(text: str, listed: str) -> str:
    """Return pyproject.toml's text, with ``listed`` as [project] dependencies."""
    text = _PINS.sub(lambda _: f"{_HEADER}dependencies = [\n{listed}]\n", text, count=1)
    return text.replace(_HEADER + _HEADER, _HEADER)


def requirements() -> list:
    """Return pprl's loose requirements."""
    return tomllib.loads(read_text(PYPROJECT))["tool"]["pprl"]["requires"]


def pinned() -> list:
    """Return the pins in [project] dependencies."""
    return tomllib.loads(read_text(PYPROJECT))["project"]["dependencies"]


def main(argv: list[str]) -> int:
    """Write the pins to pyproject.toml, and lock them. Return the exit code."""
    pins = resolved(upgrade="--upgrade" in argv)
    listed = "".join(f'  "{pin}",\n' for pin in pins)
    text = read_text(PYPROJECT)
    if not _PINS.search(text):
        print("pyproject.toml has no [project] dependencies list to write")
        return 1
    write_text(PYPROJECT, _write(text, listed), replace=True)
    _uv("lock", cwd=ROOT)
    print(f"Pinned {len(pins)} packages in pyproject.toml, and locked them.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
