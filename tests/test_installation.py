"""Test that pprl refuses to run when its installed metadata belongs to other code.

pprl's release, and how it was installed, come from the installed metadata.
Before any command, pprl checks that the metadata belongs to the code that
is running: the metadata of a wheel installed beside it, or of an editable
install of the checkout that holds it, at the checkout's release.

Each case lays out a folder on Python's path as an installer would: a
package folder and its metadata, or the metadata of an editable install.
"""

import json
import os
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from pprl_kit import _installation
from pprl_kit import _messages as msg
from pprl_kit._io import write_text
from pprl_kit._shared import PACKAGE, RELEASE
from tests.commands import run_text
from tests.helpers import SOURCE_ROOT

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.reliability


def _package(folder: Path) -> Path:
    """Write a package folder for pprl in ``folder``, and return it."""
    package = folder / PACKAGE
    package.mkdir(parents=True)
    write_text(package / "__init__.py", '"""A copy of pprl."""\n')
    return package


def _metadata(site: Path, release: str, editable: Path | None = None) -> Path:
    """Write the metadata of pprl-kit ``release`` in ``site``, and return its folder.

    Without ``editable``, it is a wheel's, installed beside its package in
    ``site``. With it, it is that of an editable install of that folder.
    """
    info = site / f"pprl_kit-{release}.dist-info"
    info.mkdir(parents=True)
    write_text(
        info / "METADATA",
        f"Metadata-Version: 2.4\nName: pprl-kit\nVersion: {release}\n",
    )
    listed = [f"{info.name}/METADATA", f"{info.name}/RECORD"]
    if editable is None:
        listed.append(f"{PACKAGE}/__init__.py")
    else:
        direct = {"url": editable.as_uri(), "dir_info": {"editable": True}}
        write_text(info / "direct_url.json", json.dumps(direct))
        listed.append(f"{info.name}/direct_url.json")
    write_text(info / "RECORD", "".join(f"{name},,\n" for name in listed))
    return info


def _checkout(folder: Path, release: str) -> Path:
    """Write a checkout of pprl-kit ``release`` in ``folder``; return its package."""
    folder.mkdir(parents=True)
    write_text(
        folder / "pyproject.toml",
        f'[project]\nname = "pprl-kit"\nversion = "{release}"\n',
    )
    return _package(folder / "src")


def _refusal(code: Path, *path: Path) -> str | None:
    """Return the message that refuses to run ``code`` on ``path``, if any."""
    found = _installation.mismatch(code, [str(folder) for folder in path])
    return None if found is None else _installation.refusal(found)


class TestMetadataBelongsToCode:
    """pprl runs when its installed metadata is that of the running code."""

    def test_running_code(self) -> None:
        """The metadata of the pprl the tests run belongs to its code."""
        assert _installation.check() is None

    def test_wheel(self, tmp_path: Path) -> None:
        """A wheel's metadata belongs to the package installed beside it."""
        code = _package(tmp_path)
        _metadata(tmp_path, "5.1.0")
        assert _refusal(code, tmp_path) is None

    def test_editable(self, tmp_path: Path) -> None:
        """An editable install's metadata belongs to its checkout, at its release."""
        code = _checkout(tmp_path / "checkout", "5.1.0")
        _metadata(tmp_path / "site", "5.1.0", editable=tmp_path / "checkout")
        assert _refusal(code, tmp_path / "site") is None


class TestMetadataOfOtherCode:
    """pprl refuses to run, naming both copies, when the metadata is another's."""

    def test_copy_ahead_of_wheel(self, tmp_path: Path) -> None:
        """A copy of the package ahead of the installed wheel is to be removed."""
        site = tmp_path / "site"
        _package(site)
        info = _metadata(site, "5.1.0")
        code = _package(tmp_path / "copy")
        refusal = _refusal(code, site)
        assert refusal == msg.OTHER_METADATA_COPY(
            code=code,
            code_release=msg.RELEASE_UNKNOWN,
            metadata=info,
            release="5.1.0",
            described=site / PACKAGE,
        )

    def test_copy_with_own_metadata(self, tmp_path: Path) -> None:
        """The running copy's own release is named, from the metadata beside it."""
        site = tmp_path / "site"
        _package(site)
        _metadata(site, "5.1.0")
        code = _package(tmp_path / "copy")
        _metadata(tmp_path / "copy", "5.0.0")
        refusal = _refusal(code, site, tmp_path / "copy")
        assert refusal is not None
        assert "pprl-kit 5.0.0" in refusal
        assert "pprl-kit 5.1.0" in refusal

    def test_metadata_without_code(self, tmp_path: Path) -> None:
        """Metadata whose package has gone is to be removed."""
        site = tmp_path / "site"
        info = _metadata(site, "5.1.0")
        code = _package(tmp_path / "copy")
        _metadata(tmp_path / "copy", "5.0.0")
        refusal = _refusal(code, site, tmp_path / "copy")
        assert refusal == msg.STALE_METADATA(
            code=code,
            code_release="pprl-kit 5.0.0",
            metadata=info,
            release="5.1.0",
            described=site / PACKAGE,
        )

    def test_editable_of_other_checkout(self, tmp_path: Path) -> None:
        """Running one checkout with another's editable install runs the first."""
        code = _checkout(tmp_path / "running", "5.1.0")
        _checkout(tmp_path / "installed", "5.1.0")
        info = _metadata(tmp_path / "site", "5.1.0", editable=tmp_path / "installed")
        refusal = _refusal(code, tmp_path / "site")
        assert refusal == msg.OTHER_METADATA_CHECKOUT(
            code=code,
            code_release="pprl-kit 5.1.0",
            metadata=info,
            release="5.1.0",
            described=tmp_path / "installed",
            checkout=tmp_path / "running",
        )

    def test_editable_of_older_release(self, tmp_path: Path) -> None:
        """An editable install whose checkout has moved to another release is stale."""
        code = _checkout(tmp_path / "checkout", "5.1.0")
        info = _metadata(tmp_path / "site", "5.0.0", editable=tmp_path / "checkout")
        refusal = _refusal(code, tmp_path / "site")
        assert refusal == msg.OTHER_METADATA_CHECKOUT(
            code=code,
            code_release="pprl-kit 5.1.0",
            metadata=info,
            release="5.0.0",
            described=tmp_path / "checkout",
            checkout=tmp_path / "checkout",
        )

    @pytest.mark.parametrize("checkout", [False, True])
    def test_no_metadata(self, tmp_path: Path, *, checkout: bool) -> None:
        """Code with no metadata at all is refused, with a way to install it."""
        if checkout:
            code = _checkout(tmp_path / "checkout", "5.1.0")
            expected = msg.NO_METADATA_CHECKOUT(
                code=code,
                code_release="pprl-kit 5.1.0",
                checkout=tmp_path / "checkout",
            )
        else:
            code = _package(tmp_path / "copy")
            expected = msg.NO_METADATA(code=code, code_release=msg.RELEASE_UNKNOWN)
        (tmp_path / "site").mkdir()
        assert _refusal(code, tmp_path / "site") == expected


def test_pprl_refuses_before_any_command(tmp_path: Path) -> None:
    """A copy of pprl's code run ahead of the installed one stops, even for --version.

    The copy goes ahead of the installed pprl-kit on Python's path, so its
    code runs with the installed metadata, which is not its own.
    """
    copy = tmp_path / "copy"
    shutil.copytree(
        SOURCE_ROOT / "src" / PACKAGE,
        copy / PACKAGE,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    environment = os.environ | {"PYTHONPATH": str(copy)}
    run = run_text(
        [
            sys.executable,
            "-c",
            "import sys; from pprl_kit import cli; sys.exit(cli.main())",
            "--version",
        ],
        capture_output=True,
        env=environment,
        cwd=tmp_path,
        check=False,
    )
    assert run.returncode == 1
    assert RELEASE not in run.stdout, "The version is not shown"
    assert str(copy / PACKAGE) in run.stderr
    assert run.stderr.startswith("[STOP]")
