"""Test the workspace.

Every command except check runs in a workspace, which is the current folder
holding the marker pprl-workspace.yml. The marker is read and checked
before every command. So a command never runs in a folder that is not a
workspace, or with another build of pprl.
"""

from importlib.metadata import version
from typing import TYPE_CHECKING

import pytest
import yaml

from pprl_kit import _messages as msg
from pprl_kit import _workspace
from pprl_kit._installation import CODE
from pprl_kit._io import read_text, write_text
from pprl_kit._shared import DISTRIBUTION, Role, running_build
from pprl_kit.cli import _COMMANDS
from tests.helpers.logs import has_log, log_sections
from tests.helpers.output import shows
from tests.helpers.project import (
    OTHER_BUILD_SHOWN,
    OTHER_CODE,
    OTHER_INSTALL,
    OTHER_PACKAGES,
    TEST_PROJECT,
)
from tests.helpers.workspaces import files_in, make_workspace, rewrite_marker, run_in
from tests.test_usability import style_problems

if TYPE_CHECKING:
    from pathlib import Path

# Each command, with the arguments it needs on the command line to run.
_ARGVS = [
    [command, "hashes.csv"] if command == "inspect" else [command]
    for command in _COMMANDS
    if command not in ("init", "invite", "destroy")  # These run outside one.
]


class TestMarker:
    """A workspace's marker."""

    def test_round_trip(self, tmp_path: Path) -> None:
        """For every role, a marker reads back as written and passes its check."""
        for role in Role:
            folder = tmp_path / role
            written = make_workspace(folder, role=role)
            text = read_text(folder / _workspace.MARKER_NAME)
            assert text.startswith(msg.MARKER_HEADER), text
            assert _workspace.read(folder) == written
            _workspace.verify(_workspace.read(folder))
            assert written.project == TEST_PROJECT
            assert written.build == running_build()
            assert written.release == version(DISTRIBUTION)
            assert (written.site is not None) == (role == "site"), role

    def test_several_roles(self, tmp_path: Path) -> None:
        """A marker of several roles reads back with every role, in Role's order.

        The workspace's own files are named for one of them, and it is said to
        be the workspace of each.
        """
        for roles, site, name, owner in (
            (
                ("merge", "recipient"),
                None,
                "merge",
                "the merge agent and the recipient",
            ),
            (("link", "merge"), None, "merge", "the link agent and the merge agent"),
            (
                ("coordinator", "site"),
                "site_a",
                "site_a",
                "the coordinator and the site_a participant",
            ),
        ):
            folder = tmp_path / name / "_".join(roles)
            folder.mkdir(parents=True)
            settings = "0" * 64 if "coordinator" in roles else None
            written = _workspace.create(
                folder, project=TEST_PROJECT, roles=roles, site=site, settings=settings
            )
            read = _workspace.read(folder)
            assert read == written
            assert read.roles == roles
            assert read.log_name == f"{name}.log"
            assert read.owner == owner

    def test_roles_refused(self, tmp_path: Path) -> None:
        """A marker is never written for roles that are not each once, in order."""
        for roles in ([], ["recipient", "merge"], ["merge", "merge"], ["host"]):
            with pytest.raises(ValueError, match="roles"):
                _workspace.create(tmp_path, project=TEST_PROJECT, roles=roles)
        assert not _workspace.is_workspace(tmp_path)

    def test_one_marker(self, tmp_path: Path) -> None:
        """A workspace is made only once. A second marker is refused."""
        make_workspace(tmp_path)
        before = read_text(tmp_path / _workspace.MARKER_NAME)
        with pytest.raises(FileExistsError):
            make_workspace(tmp_path)
        assert read_text(tmp_path / _workspace.MARKER_NAME) == before

    def test_damaged(self, tmp_path: Path) -> None:
        """A marker that differs from what pprl writes counts as damaged.

        This holds whatever is wrong with it.
        """
        make_workspace(tmp_path / "valid")
        valid = yaml.safe_load(read_text(tmp_path / "valid" / _workspace.MARKER_NAME))
        without_roles = {k: v for k, v in valid.items() if k != "roles"}
        damaged = {
            "not YAML": "workspace: [\n",
            "empty": "",
            "a list": "- site\n",
            "a missing setting": yaml.safe_dump(without_roles),
            "an extra setting": yaml.safe_dump(valid | {"extra": "x"}),
            "a setting given twice": yaml.safe_dump(valid) + "roles: [merge]\n",
            "an unknown role": yaml.safe_dump(valid | {"roles": ["site", "host"]}),
            "one role, not a list": yaml.safe_dump(valid | {"roles": "site"}),
            "no role": yaml.safe_dump(valid | {"roles": []}),
            "a role given twice": yaml.safe_dump(valid | {"roles": ["site", "site"]}),
            "roles out of order": yaml.safe_dump(valid | {"roles": ["merge", "site"]}),
            "a site without a site": yaml.safe_dump(valid | {"site": None}),
            "a site that is not a name": yaml.safe_dump(valid | {"site": "a b"}),
            "a value that is not text": yaml.safe_dump(valid | {"release": 3}),
            "no code": yaml.safe_dump({k: v for k, v in valid.items() if k != "code"}),
            "no packages": yaml.safe_dump(valid | {"packages": {}}),
            "a package version that is not text": yaml.safe_dump(
                valid | {"packages": {"numpy": 2.5}}
            ),
            "no location": yaml.safe_dump(valid | {"location": None}),
            "an install that is not a method": yaml.safe_dump(
                valid | {"install": "uv"}
            ),
            "an install with no source": yaml.safe_dump(
                valid | {"install": {"kind": "uv"}}
            ),
            "an empty value": yaml.safe_dump(valid | {"created": ""}),
            "not UTF-8": b"role: \xff\n",
        }
        for what, text in damaged.items():
            folder = tmp_path / what.replace(" ", "_")
            folder.mkdir()
            path = folder / _workspace.MARKER_NAME
            path.write_bytes(text if isinstance(text, bytes) else text.encode())
            with pytest.raises(_workspace.WorkspaceError) as problem:
                _workspace.read(folder)
            assert str(problem.value) == msg.MARKER_DAMAGED(), what

        for role in ("coordinator", "link", "merge", "recipient"):
            folder = tmp_path / f"{role}_with_site"
            make_workspace(folder, role=role)
            rewrite_marker(folder, site="site_a")
            with pytest.raises(_workspace.WorkspaceError, match="damaged"):
                _workspace.read(folder)


class TestWorkspaceChecks:
    """The checks every command makes of its workspace."""

    def test_commands_need_a_workspace(self, tmp_path: Path) -> None:
        """Every command but init, invite and destroy is refused outside a workspace.

        It is refused before it reads or writes anything.
        """
        write_text(tmp_path / "hashes.csv", "study_id,site,hash\n")
        before = files_in(tmp_path)
        for argv in _ARGVS:
            rc, output = run_in(tmp_path, argv)
            assert rc == 1, f"{argv} ran outside a workspace:\n{output}"
            assert shows(msg.NOT_A_WORKSPACE, output), output
            assert not style_problems(output, rejected=True), output
        assert files_in(tmp_path) == before, (
            "Nothing is written outside a workspace, not even a log"
        )

    def test_unknown_command_outside(self, tmp_path: Path) -> None:
        """A command pprl does not have is refused as unknown.

        This holds outside a workspace too, and nothing is written. The
        refusal points to pprl on its own, and lists no command.
        """
        rc, output = run_in(tmp_path, ["nonexistent"])
        assert rc == 1, output
        assert shows(msg.UNKNOWN_COMMAND, output), output
        assert "select, clean" not in output, output
        assert not shows(msg.NOT_A_WORKSPACE, output), output
        assert files_in(tmp_path) == [], "Nothing is written, not even a log"

    def test_no_bundle(self, tmp_path: Path) -> None:
        """A data command in the coordinator's workspace stops and names the setting.

        That workspace has no bundle. The command writes nothing but the log.
        """
        make_workspace(tmp_path, role="coordinator")
        before = files_in(tmp_path)
        rc, output = run_in(tmp_path, ["link"])
        assert rc == 1, output
        assert shows(
            msg.SETTING_NO_BUNDLE(command="pprl link", setting="sites"), output
        ), output
        assert not style_problems(output, rejected=True), output
        assert files_in(tmp_path) == sorted({*before, "coordinator.log"})

    def test_parents_not_searched(self, tmp_path: Path) -> None:
        """A folder inside a workspace is not a workspace."""
        make_workspace(tmp_path)
        (tmp_path / "inside").mkdir()
        rc, output = run_in(tmp_path / "inside", ["inspect", "hashes.csv"])
        assert rc == 1, output
        assert shows(msg.NOT_A_WORKSPACE, output), output
        assert files_in(tmp_path / "inside") == [], "Nothing is logged there"

    @pytest.mark.parametrize("release", ["0.0.1", version(DISTRIBUTION)])
    def test_other_build(self, tmp_path: Path, release: str) -> None:
        """A workspace made by another build is refused, even one of this release.

        The message names both builds, with how each was installed and where.
        It says so if only the code differs. The refusal is logged, but the
        log is sent to others, so it doesn't say where either is installed.
        """
        make_workspace(tmp_path)
        places = "/home/example/pprl_kit", str(CODE)
        rewrite_marker(
            tmp_path,
            release=release,
            code=OTHER_CODE,
            install=OTHER_INSTALL,
            location=places[0],
        )
        rc, output = run_in(tmp_path, ["inspect", "hashes.csv"])
        assert rc == 1, output
        same_release = release == version(DISTRIBUTION)
        assert shows(
            msg.WORKSPACE_SAME_RELEASE if same_release else msg.WORKSPACE_OTHER_RELEASE,
            output,
        ), output
        assert ("same release with different code" in output) == same_release, output
        for text in (
            f"pprl-kit {release} {OTHER_BUILD_SHOWN}",
            f"pprl-kit {version(DISTRIBUTION)} (code {running_build().short_code}",
            *places,
        ):
            assert text in output, output
        assert not style_problems(output, rejected=True), output
        [(_, _, body, _)] = log_sections(tmp_path)
        assert body == output, body
        for place in places:
            assert place not in read_text(tmp_path / "site_a.log"), place

    def test_other_packages(self, tmp_path: Path) -> None:
        """A workspace is refused once a package that affects results changes.

        The message names that package, with both versions.
        """
        make_workspace(tmp_path)
        rewrite_marker(tmp_path, packages=OTHER_PACKAGES)
        rc, output = run_in(tmp_path, ["inspect", "hashes.csv"])
        assert rc == 1, output
        assert shows(msg.WORKSPACE_SAME_RELEASE, output), output
        assert "the same release with different packages" in output, output
        for found in ("0.0.1", running_build().packages["numpy"]):
            assert f"with numpy {found})" in output, output
        assert not style_problems(output, rejected=True), output

    def test_same_build_elsewhere(self, tmp_path: Path) -> None:
        """The build that made a workspace works there however it is installed."""
        make_workspace(tmp_path)
        rewrite_marker(
            tmp_path,
            install=OTHER_INSTALL,
            location="/home/example/pprl_kit",
        )
        _workspace.verify(_workspace.read(tmp_path))

    def test_damaged_marker(self, tmp_path: Path) -> None:
        """A command in a workspace whose marker is damaged is refused.

        It is refused before a log is opened.
        """
        write_text(tmp_path / _workspace.MARKER_NAME, "workspace: [\n")
        rc, output = run_in(tmp_path, ["inspect", "hashes.csv"])
        assert rc == 1, output
        assert shows(msg.MARKER_DAMAGED, output), output
        assert not style_problems(output, rejected=True), output
        assert not has_log(tmp_path), "Nothing is logged"
