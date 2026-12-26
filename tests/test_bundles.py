"""Test bundles, and the commands on the project that write them.

The coordinator starts a project with pprl invite, which checks every
setting, and then writes every bundle with pprl bundles, in their workspace.
Each bundle holds only its role's settings, and none holds the secret. A
bundle is a pprl file without a checksum. pprl reads a bundle only once it
is sure the bundle is complete and meant for its release.
"""

import copy
import json
import zlib
from datetime import date
from importlib.metadata import version
from typing import TYPE_CHECKING, ClassVar

import pandas as pd
import pytest
import yaml

from pprl_kit import _coordinator_files, _locking, _pprl_file, _wording, _workspace
from pprl_kit import _messages as msg
from pprl_kit._checks import ValidationContext
from pprl_kit._config import fingerprint
from pprl_kit._io import YamlParseError, load_yaml, read_text, write_text
from pprl_kit._merge_checks import MOST_COLUMNS, MOST_TABLES
from pprl_kit._names import LONGEST
from pprl_kit._people import MOST_SITES
from pprl_kit._pprl_file import MAX_JSON, PprlFileError
from pprl_kit._project import check_project, site_tables
from pprl_kit._rules import MOST_ONE_OF
from pprl_kit._settings import LONGEST_VALUE
from pprl_kit._shared import (
    DISTRIBUTION,
    LONGEST_COLUMN,
    OWN_COLUMNS,
    PERSON_KEY,
    STUDY_ID,
    WORKING_COLUMNS,
    Member,
    Role,
)
from tests.commands import for_running_release
from tests.helpers.bundles import (
    open_test_bundle,
    owner_role,
    read_test_bundle,
    write_bundle_file,
)
from tests.helpers.files import rewrite_header
from tests.helpers.keys import coordinator_key_file, owner_key_files
from tests.helpers.logs import log_facts, log_sections
from tests.helpers.output import shows
from tests.helpers.paths import EXAMPLES
from tests.helpers.project import (
    HASHING,
    LINKAGE,
    MERGE_TABLES,
    OTHER_CODE,
    OTHER_PACKAGES,
    PROJECT_SETTINGS,
    SITE_TABLES,
    SYNTH_FIELDS,
    people,
    project_sites,
    provenance,
    salt_fields,
    with_sites,
    write_yaml,
    yaml_text,
)
from tests.helpers.workspaces import (
    coordinator_workspace,
    files_in,
    make_workspace,
    run_in,
    save_public_keys,
)
from tests.test_usability import style_problems

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pprl_kit._wording import Message
    from pprl_kit._workspace import Marker

SITES = ["site_a", "site_b", "site_c"]
PROJECT = PROJECT_SETTINGS | with_sites(SITES)
# Names that pprl keeps for columns of its own: each that it names, and any
# that starts and ends with two underscores.
OWN_NAMES = ["__x__", "__", *sorted(OWN_COLUMNS), *sorted(WORKING_COLUMNS)]


# A table's settings, which a test changes
_SCORES = {"primary_key": ["person_id", "day"], "keep": [], "columns": {}}


def _block(project: dict, path: tuple) -> dict:
    """Return the block of ``project``'s settings at ``path``."""
    for key in path:
        project = project[key]
    return project


def _coordinator(folder: Path, **project: object) -> Marker:
    """Make the coordinator's workspace at ``folder``, for a project of three sites.

    The workspace holds project.yml and the bundles written from it.
    """
    return coordinator_workspace(folder, **PROJECT | project)


def _invite(folder: Path, project: dict | str) -> tuple[int, str]:
    """Run pprl invite in a new folder ``folder``, with ``project`` as project.yml.

    ``project`` is the settings, or the file's text. Return (exit code,
    everything shown).
    """
    folder.mkdir(parents=True, exist_ok=True)
    text = project if isinstance(project, str) else yaml_text(project)
    write_text(folder / "project.yml", text)
    return run_in(folder, ["invite"])


def _outbox(folder: Path) -> Path:
    return folder / "outbox"


def _read(path: Path) -> dict:
    """Read the bundle at ``path``, opened with its owner's test private key."""
    return read_test_bundle(path, path.name.partition(".")[0])


def _bundle_path(folder: Path, name: str) -> Path:
    """Return where pprl bundles writes the bundle ``name``: outbox/<role>/."""
    return _outbox(folder) / name.partition(".")[0] / name


class TestBundleContents:
    """What each role's bundle holds."""

    def test_each_role_its_own(self, tmp_path: Path) -> None:
        """Each bundle holds only its role's settings.

        None holds the secret, and no site's holds another site's name.
        """
        marker = _coordinator(tmp_path)
        bundles = {
            path.name: _read(path)
            for path in sorted(_outbox(tmp_path).glob("*/*.pprl"))
        }
        assert set(bundles) == {
            "site_a.bundle.pprl",
            "site_b.bundle.pprl",
            "site_c.bundle.pprl",
            "link.bundle.pprl",
            "merge.bundle.pprl",
            "recipient.bundle.pprl",
        }
        assert not list(tmp_path.glob("*.bundle.pprl")), "Every bundle is in the outbox"
        common = {"project", "bundle_set", "release", "role"}
        assert len({b["bundle_set"] for b in bundles.values()}) == 1, "One bundle set"
        for name, bundle in bundles.items():
            assert bundle["project"] == {
                "id": marker.project,
                "name": PROJECT["name"],
                "output": PROJECT["output"],
            }, name
            assert bundle["release"] == version(DISTRIBUTION), name
            assert set(bundle) - common == set(
                _coordinator_files.ROLE_KEYS[bundle["role"]]
            ), name
        site_bundles = [b for b in bundles.values() if b["role"] == "site"]
        assert [b["site"] for b in site_bundles] == ["site_a", "site_b", "site_c"]
        for name in bundles:
            opened = open_test_bundle(_bundle_path(tmp_path, name), name.split(".")[0])
            data = opened.members["settings"]
            assert "secret" not in data, f"{name} has no secret"
        link = bundles["link.bundle.pprl"]
        assert link["linkage"] == LINKAGE
        assert link["sites"] == ["site_a", "site_b", "site_c"]
        assert "tables" not in link, "The link agent sees no table"
        assert "patient_id" not in link, (
            "The link agent never learns the sites' id column"
        )
        merge = bundles["merge.bundle.pprl"]
        assert merge["sites"] == ["site_a", "site_b", "site_c"]
        assert merge["tables"] == MERGE_TABLES
        assert all(b["patient_id"] == "person_id" for b in site_bundles)
        assert merge["patient_id"] == "person_id"
        assert "linkage" not in merge, "The merge agent does not link"
        assert bundles["recipient.bundle.pprl"]["tables"] == list(MERGE_TABLES), (
            "The recipient's bundle names the tables it receives, without their rules"
        )
        assert all(b["tables"] == SITE_TABLES for b in site_bundles), (
            "Each site's bundle gives the columns, primary key and "
            "selection rules of each table it sends"
        )
        assert all(b["fields"] == SYNTH_FIELDS for b in site_bundles), (
            "The fields, as project.yml gives them"
        )

    def test_hashing_settings_to_sites_only(self, tmp_path: Path) -> None:
        """project.yml's hashing settings reach each site, since only sites hash.

        They are there as project.yml writes them.
        """
        given = {
            "bits": 4096,
            "fill": 0.75,
            "xor_folds": 3,
            "record_salt": {"field": "zip", "length": 3},
        }
        _coordinator(tmp_path, fields=salt_fields("zip"), hashing=given)
        for path in _outbox(tmp_path).glob("*/*.pprl"):
            bundle = _read(path)
            site = bundle["role"] == "site"
            assert bundle.get("hashing") == (given if site else None), path
            assert not set(bundle) & set(given), "In no other place"

    def test_linkage_to_link_agent_only(self, tmp_path: Path) -> None:
        """project.yml's linkage settings reach only the link agent.

        Neither agent's bundle says anything about how the sites hash.
        """
        linkage = LINKAGE | {"threshold": 0.85}
        _coordinator(tmp_path, linkage=linkage)
        for path in _outbox(tmp_path).glob("*/*.pprl"):
            bundle = _read(path)
            agent = bundle["role"] == "link"
            assert bundle.get("linkage") == (linkage if agent else None), path
            if bundle["role"] != "site":
                assert set(bundle) & set(_coordinator_files.HASHING_KEYS) == set(), (
                    "Neither agent learns anything about hashing"
                )

    def test_selection_rules_to_sites_only(self, tmp_path: Path) -> None:
        """Every site gets the same rules for pprl hash to apply.

        The merge agent never gets them. Its bundle holds only how to merge.
        """
        rules = {
            "keep": [{"not_empty": "score"}, {"one_of": {"score": ["5", "7"]}}],
        }
        _coordinator(tmp_path, tables={"scores": MERGE_TABLES["scores"] | rules})
        sites = [_read(_bundle_path(tmp_path, f"{site}.bundle.pprl")) for site in SITES]
        expected = SITE_TABLES["scores"] | rules
        assert all(b["tables"] == {"scores": expected} for b in sites)
        agent = _read(_bundle_path(tmp_path, "merge.bundle.pprl"))
        assert agent["tables"] == MERGE_TABLES, "No selection rule"

    def test_nothing_derived_from_the_secret(self, tmp_path: Path) -> None:
        """No bundle, and no workspace made from one, holds anything from the secret.

        Neither holds a checksum or any other value computed from the secret:
        a site's bundle holds the secret only locked to its key. The
        bundle's header has no checksum, and the marker names no bundle set,
        since a workspace is made before its bundle.
        """
        _coordinator(tmp_path)
        path = _bundle_path(tmp_path, "site_a.bundle.pprl")
        header = _pprl_file.read_header(path)
        assert not [key for key in header if "sum" in key or "hash" in key], header
        on_disk = _pprl_file.read(path).members
        assert set(on_disk) == {"key"}
        assert set(on_disk["key"]) == {"locked", "signature"}
        opened = open_test_bundle(path, "site_a").members
        assert set(opened["key"]) == {"secret", "link", "merge"}
        study = tmp_path / "study"
        make_workspace(study)
        marker_text = read_text(study / "pprl-workspace.yml")
        assert "bundle_set" not in marker_text, marker_text

    def test_locked_to_owner(self, tmp_path: Path) -> None:
        """Each bundle is locked, whole, to its owner's public key.

        Its file shows no setting and no key, and no other role's private key
        opens it: a bundle sent to the wrong person is of no use to them.
        """
        _coordinator(tmp_path)
        owners = ("site_a", "site_b", "site_c", "link", "merge", "recipient")
        for owner in owners:
            path = _bundle_path(tmp_path, f"{owner}.bundle.pprl")
            data = zlib.decompress(path.read_bytes().partition(b"\n")[2])
            for shown in (str(PROJECT["name"]).encode(), b"person_id", b"threshold"):
                assert shown not in data, (owner, shown)
            for other in owners:
                if other == owner:
                    continue
                with pytest.raises(PprlFileError) as problem:
                    _coordinator_files.read(
                        path, owner_key_files(other)[0], owner_role(owner)
                    )
                assert shows(msg.BUNDLE_OTHER_KEY, str(problem.value)), (owner, other)

    def test_new_set_each_run(self, tmp_path: Path) -> None:
        """Each run of pprl bundles writes a new bundle set, even for the same project.

        This lets pprl tell a stale bundle from a current one.
        """
        _coordinator(tmp_path)
        first = _read(_bundle_path(tmp_path, "site_a.bundle.pprl"))
        for path in _outbox(tmp_path).glob("*/*.pprl"):
            path.unlink()
        rc, output = run_in(tmp_path, ["bundles"])
        assert rc == 0, output
        second = _read(_bundle_path(tmp_path, "site_a.bundle.pprl"))
        assert first["project"] == second["project"], "The same project"
        assert first["bundle_set"] != second["bundle_set"], "A new set"

    def test_sites_in_order(self, tmp_path: Path) -> None:
        """Both agents' bundles list the sites in the order of `sites`.

        The order of `people` does not change it.
        """
        order = ["site_c", "site_a", "site_b"]
        _coordinator(
            tmp_path, people=people(["site_b", "site_c", "site_a"]), sites=order
        )
        assert _read(_bundle_path(tmp_path, "link.bundle.pprl"))["sites"] == order
        assert _read(_bundle_path(tmp_path, "merge.bundle.pprl"))["sites"] == order

    def test_people_only_in_guides(self, tmp_path: Path) -> None:
        """No file but a guide holds a participant's name or email address.

        The coordinator writes the invitations and guides, then the bundles.
        The invitations, the bundles, opened as their owners open them, the
        marker and the log hold neither.
        """
        invited = tmp_path / "invited"
        rc, output = _invite(invited, PROJECT)
        assert rc == 0, output
        bundled = tmp_path / "bundled"
        _coordinator(bundled)
        private = [
            text.lower()
            for person in people(SITES)
            for text in (person["name"], person["email"])
        ]
        contents = {}
        for folder in (invited, bundled):
            for name in files_in(folder):
                path = folder / name
                if name == "project.yml" or name.endswith(".guide.pdf"):
                    continue
                if name.endswith(".bundle.pprl"):
                    opened = open_test_bundle(path, path.name.partition(".")[0])
                    contents[name] = repr(opened.members)
                elif name.endswith(".invitation.pprl"):
                    contents[name] = repr(_pprl_file.read(path).members)
                elif path.is_file():
                    contents[name] = path.read_bytes().decode(errors="replace")
        assert any(n.endswith(".invitation.pprl") for n in contents), contents
        assert any(n.endswith(".bundle.pprl") for n in contents), contents
        assert "coordinator.log" in contents, contents
        for name, text in contents.items():
            for shown in private:
                assert shown not in text.lower(), (name, shown)


class TestReadingBundles:
    """Reading a bundle, either as it was written or after a change."""

    def test_saved_again(self, tmp_path: Path) -> None:
        """A bundle re-saved in an editor never turns into different settings.

        If it is saved as text with other line endings, it is refused as
        damaged. If the editor changed only its readable first line, it is
        read as it was.
        """
        _coordinator(tmp_path)
        for name in ("site_a", "site_b", "site_c", "link", "merge", "recipient"):
            path = _bundle_path(tmp_path, f"{name}.bundle.pprl")
            expected = _read(path)
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            try:
                read = _read(path)
            except _coordinator_files.BundleError as problem:
                read = str(problem)
            assert read in (expected, msg.BUNDLE_REASONS["not a bundle"]()), name
        path = _bundle_path(tmp_path, "site_a.bundle.pprl")
        path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
        with pytest.raises(_coordinator_files.BundleError) as problem:
            _read(path)
        assert str(problem.value) == msg.BUNDLE_REASONS["not a bundle"](), (
            "A changed byte"
        )

    @pytest.mark.parametrize(
        ("changes", "says"),
        [
            ({"release": "0.0.1"}, msg.FILE_OTHER_RELEASE),
            ({"code": OTHER_CODE}, msg.FILE_SAME_RELEASE),
            ({"packages": OTHER_PACKAGES}, msg.FILE_SAME_RELEASE),
        ],
    )
    def test_other_build(self, tmp_path: Path, changes: dict, says: Message) -> None:
        """A bundle from another build is refused, since it may hash differently."""
        _coordinator(tmp_path)
        path = _bundle_path(tmp_path, "site_a.bundle.pprl")
        rewrite_header(path, **changes)
        with pytest.raises(PprlFileError) as problem:
            _read(path)
        assert shows(says, str(problem.value))

    def test_unusable_never_written(self, tmp_path: Path) -> None:
        """No bundle is written that its roles could not open.

        That would be a bundle with two parts for one role, or with a part
        whose key member is not the one its role needs.
        """
        _coordinator(tmp_path)
        valid_path = _bundle_path(tmp_path, "site_a.bundle.pprl")
        contents = _read(valid_path)
        key = open_test_bundle(valid_path, "site_a").members["key"]
        owner = owner_key_files("site_a")[1]
        part = _coordinator_files.Part(contents, key, owner)
        path = tmp_path / "unusable.pprl"
        for parts in ([part, part], [_coordinator_files.Part(contents, {}, owner)]):
            with pytest.raises(ValueError):  # noqa: PT011 (an internal error, with no message)
                _coordinator_files.write(
                    path, parts, signing_file=coordinator_key_file()
                )
            assert not path.exists()

    def test_not_a_bundle(self, tmp_path: Path) -> None:
        """A file that is not a bundle is refused, however it differs from one."""
        _coordinator(tmp_path)
        valid_path = _bundle_path(tmp_path, "site_a.bundle.pprl")
        valid = _read(valid_path)
        key = open_test_bundle(valid_path, "site_a").members["key"]
        link_path = _bundle_path(tmp_path, "link.bundle.pprl")
        link_part = open_test_bundle(link_path, "link").members
        link_settings, link_key = link_part["settings"], link_part.get("key", {})
        path = tmp_path / "other.pprl"
        site_a_key = owner_key_files("site_a")[1]

        def written(contents: dict) -> bytes:
            path.unlink(missing_ok=True)
            _coordinator_files.write(
                path,
                [_coordinator_files.Part(contents, key, site_a_key)],
                signing_file=coordinator_key_file(),
            )
            return path.read_bytes()

        of_site_a = {
            "project": valid["project"]["id"],
            "bundle_set": valid["bundle_set"],
            "site": "site_a",
        }
        stored = {
            "name": "x",
            "output": valid["project"]["output"],
            "role": "site",
            **{
                k: v
                for k, v in valid.items()
                if k in _coordinator_files.ROLE_KEYS[Role.SITE] and k != "site"
            },
        }

        def raw(
            settings: dict,
            site: str | None = "site_a",
            own_key: object = key,
            owner: str = "site_a",
        ) -> Callable[[], object]:
            """Write a bundle with ``settings``, for ``site``, as pprl never would.

            Its ``key`` member is ``own_key``, if any. It is locked to the test
            key of ``owner``, as a bundle pprl wrote would be.
            """
            keyed = {} if own_key is None else {"key": own_key}
            of = of_site_a | {"site": site}
            sealed = _locking.lock_bundle(
                {
                    owner_role(owner): (
                        {"settings": settings, **keyed},
                        owner_key_files(owner)[1],
                    )
                },
                of,
                coordinator_key_file(),
            )
            return lambda: _pprl_file.write(
                path, "bundle", {"key": sealed}, provenance=of
            )

        cases = {
            "a missing setting": raw(
                {k: v for k, v in stored.items() if k != "fields"}
            ),
            "an unknown setting": raw(stored | {"other": "x"}),
            "a name that is not text": raw(stored | {"name": 5}),
            "a key that is not text": raw(stored, own_key=dict.fromkeys(key, 5)),
            "the link agent's sites not in a list": raw(
                link_settings | {"sites": "site_a"},
                site=None,
                own_key=link_key,
                owner="link",
            ),
            "no role": raw({k: v for k, v in stored.items() if k != "role"}),
            "the coordinator's role": raw(stored | {"role": "coordinator"}),
            "the site among the settings": raw(stored | {"site": "site_a"}),
            "a site's bundle for no site": raw(stored, site=None),
            "an agent's bundle for a site": raw({"name": "x", "role": "recipient"}),
            "a site's bundle without its key": raw(stored, own_key=None),
            "the link agent's bundle with a key": raw(link_settings, site=None),
            "settings in the clear": lambda: _pprl_file.write(
                path,
                "bundle",
                {"key": {"locked": "00", **key}},
                provenance=of_site_a,
            ),
            "a hash file": lambda: _pprl_file.write(
                path,
                "hashes",
                {"hashes": pd.DataFrame({"study_id": ["1"], "hash": ["AA=="]})},
                provenance=of_site_a,
            ),
        }
        for owner, valid_part in (
            ("site_a", raw(stored)),
            ("link", raw(link_settings, site=None, own_key=link_key, owner="link")),
        ):
            path.unlink(missing_ok=True)
            valid_part()
            assert read_test_bundle(path, owner), "Each case changes a valid bundle"
        for what, make in cases.items():
            path.unlink(missing_ok=True)
            make()
            owner = "link" if what.startswith("the link agent's sites") else "site_a"
            with pytest.raises(_coordinator_files.BundleError) as problem:
                read_test_bundle(path, owner)
            assert str(problem.value) == msg.BUNDLE_REASONS["not a bundle"](), what
        for what, data in {
            "a YAML bundle, as earlier releases wrote": b"role: site\n",
            "empty": b"",
            "cut short": written(valid)[:-10],
        }.items():
            path.write_bytes(data)
            with pytest.raises(_coordinator_files.BundleError) as problem:
                read_test_bundle(path, "site_a")
            assert str(problem.value) == msg.BUNDLE_REASONS["not a bundle"](), what
        with pytest.raises(FileNotFoundError):
            read_test_bundle(tmp_path / "missing.pprl", "site_a")


class TestProjectCommands:
    """The commands on the project: init, bundles and the others."""

    def test_invite(self, tmp_path: Path) -> None:
        """Pprl invite next to project.yml makes the coordinator's workspace.

        The workspace is for a new project, holds every invitation and guide,
        records project.yml's fingerprint, and logs the run. Invite notes what
        the hashing settings give once hashes are folded.
        """
        for name in ("one", "two"):
            folder = tmp_path / name
            rc, output = _invite(folder, PROJECT)
            assert rc == 0, output
            assert shows(msg.INVITE_STARTED, output), output
            assert shows(msg.INVITE_HASHES, output), output
            marker = _workspace.read(folder)
            assert marker.roles == ("coordinator",)
            assert marker.site is None
            assert marker.settings == fingerprint(folder / "project.yml")
            [(header, _, body, footer)] = log_sections(folder)
            assert header.endswith(" · coordinator · pprl invite =====")
            assert body == output
            assert footer == "----- exit code 0 -----"
            for owner in (*SITES, "link", "merge", "recipient"):
                for kind in ("invitation.pprl", "guide.pdf"):
                    assert (_outbox(folder) / owner / f"{owner}.{kind}").is_file()
            assert (folder / "coordinator.guide.pdf").is_file()
            invitation = _coordinator_files.read_invitation(
                _outbox(folder) / "link" / "link.invitation.pprl"
            )
            assert invitation["project"]["id"] == marker.project
        projects = {_workspace.read(tmp_path / f).project for f in ("one", "two")}
        assert len(projects) == 2, "Each coordinator's workspace is a new project"

    def test_invite_makes_nothing_on_a_problem(self, tmp_path: Path) -> None:
        """Pprl invite reports every problem together, and then makes nothing.

        A setting is checked, though no invitation or guide needs it, and a
        file that pprl invite would make is never replaced.
        """
        project = PROJECT | {"linkage": {"threshold": 2}}
        folder = tmp_path / "study"
        folder.mkdir()
        write_text(folder / "coordinator.guide.pdf", "an earlier guide\n")
        rc, output = _invite(folder, project)
        assert rc == 1, output
        assert shows(msg.THRESHOLD_INVALID, output), output
        assert shows(msg.OUTPUT_EXISTS, output), output
        assert files_in(folder) == ["coordinator.guide.pdf", "project.yml"]

    @pytest.mark.parametrize("answers", ["no\n", "", "yes\n"])
    def test_invite_asks_to_accept_a_risk(self, tmp_path: Path, answers: str) -> None:
        """Pprl invite explains a risk, and goes on only if the coordinator accepts it.

        The coordinator who is also a site's participant types "yes", and the
        log records the prompt, the answer and the combination accepted.
        With any other answer, or none, pprl invite makes nothing.
        """
        coordinator = {**people()[0], "site": "site_a"}
        others = [p for p in people(SITES)[1:] if p.get("site") != "site_a"]
        project = PROJECT | {
            "people": [coordinator, *others],
            "waive_role_separation": True,
        }
        write_yaml(tmp_path / "project.yml", project)
        rc, output = run_in(tmp_path, ["invite"], answers)
        assert shows(msg.RISK_COORDINATOR_SITE, output), output
        if answers != "yes\n":
            assert rc == 1, output
            assert shows(msg.INVITE_RISK_DECLINED, output), output
            assert files_in(tmp_path) == ["project.yml"]
            return
        assert rc == 0, output
        logged = read_text(tmp_path / "site_a.log")
        assert f"{msg.INVITE_RISK_PROMPT}yes" in logged, logged
        assert shows(msg.RISK_COORDINATOR_SITE, logged), logged
        [facts] = log_facts(tmp_path)
        assert facts is not None, logged
        assert facts["accepted"] == [["coordinator", "site"]], facts

    @pytest.mark.parametrize("answers", ["yes\nno\n", "yes\nyes\n"])
    def test_invite_asks_for_each_risk(self, tmp_path: Path, answers: str) -> None:
        """Pprl invite asks the coordinator to accept each risk at a prompt of its own.

        The coordinator is also a site's participant, and one person is the
        link and merge agent. The coordinator must accept both, and pprl
        invite makes nothing unless they do.
        """
        coordinator = {**people()[0], "site": "site_a"}
        others = [
            {**p, "role": ["link", "merge"]} if p.get("role") == "link" else p
            for p in people(SITES)[1:]
            if p.get("site") != "site_a" and p.get("role") != "merge"
        ]
        project = PROJECT | {
            "people": [coordinator, *others],
            "waive_role_separation": True,
        }
        write_yaml(tmp_path / "project.yml", project)
        rc, output = run_in(tmp_path, ["invite"], answers)
        assert shows(msg.RISK_COORDINATOR_SITE, output), output
        assert shows(msg.RISK_LINK_MERGE, output), output
        assert output.count(msg.INVITE_RISK_PROMPT) == 2, output
        if answers != "yes\nyes\n":
            assert rc == 1, output
            assert shows(msg.INVITE_RISK_DECLINED, output), output
            assert files_in(tmp_path) == ["project.yml"]
            return
        assert rc == 0, output
        [facts] = log_facts(tmp_path)
        assert facts is not None
        assert facts["accepted"] == [["coordinator", "site"], ["link", "merge"]], facts

    def test_invite_in_a_workspace(self, tmp_path: Path) -> None:
        """Pprl invite refuses to start a project where one has begun."""
        _coordinator(tmp_path)
        before = files_in(tmp_path)
        rc, output = run_in(tmp_path, ["invite"])
        assert rc == 1, output
        assert shows(msg.INVITE_IN_WORKSPACE, output), output
        assert files_in(tmp_path) == before

    @pytest.mark.parametrize("command", ["bundles", "report"])
    def test_settings_fixed(self, tmp_path: Path, command: str) -> None:
        """Pprl bundles and pprl report refuse project.yml once it has changed.

        Even a new comment changes it. The same file again is accepted.
        """
        make_workspace(tmp_path, role="coordinator", project=PROJECT)
        save_public_keys(tmp_path, SITES)
        path = tmp_path / "project.yml"
        text = read_text(path)
        write_text(path, text + "# a note\n", replace=True)
        rc, output = run_in(tmp_path, [command])
        assert rc == 1, output
        assert shows(msg.SETTINGS_CHANGED, output), output
        path.unlink()
        rc, output = run_in(tmp_path, [command])
        assert rc == 1, output
        assert shows(msg.CONFIG_NOT_FOUND, output), output
        write_text(path, text)
        rc, output = run_in(tmp_path, ["bundles"])
        assert rc == 0, output

    def test_init_beside_project_file(self, tmp_path: Path) -> None:
        """Pprl init next to project.yml, with no invitation, points to pprl invite."""
        write_yaml(tmp_path / "project.yml", PROJECT)
        rc, output = run_in(tmp_path, ["init"])
        assert rc == 1, output
        assert shows(msg.INIT_PROJECT_FILE, output), output
        assert files_in(tmp_path) == ["project.yml"]

    def test_init_with_neither(self, tmp_path: Path) -> None:
        """Pprl init with no invitation and no project.yml creates nothing."""
        rc, output = run_in(tmp_path, ["init"])
        assert rc == 1, output
        assert shows(msg.INIT_NO_INVITATION, output), output
        assert not style_problems(output, rejected=True), output
        assert files_in(tmp_path) == []

    def test_no_file_argument(self, tmp_path: Path) -> None:
        """The commands on the project take no file: each reads its own."""
        make_workspace(tmp_path, role="coordinator")
        for command in ("invite", "bundles", "report"):
            rc, output = run_in(tmp_path, [command, "project.yml"])
            assert rc == 1, output
            assert shows(msg.EXTRA_ARGUMENTS, output), output

    def test_outside_workspace(self, tmp_path: Path) -> None:
        """The commands on the project but invite are refused outside a workspace."""
        for command in ("bundles", "report"):
            rc, output = run_in(tmp_path, [command])
            assert rc == 1, output
            assert shows(msg.NOT_A_WORKSPACE, output), output

    def test_help(self, tmp_path: Path) -> None:
        """Pprl on its own lists the commands on the project, on one line."""
        rc, output = run_in(tmp_path, [])
        assert rc == 1, output
        role, commands = msg.HELP_GROUPS[1]
        line = next(line for line in output.splitlines() if line.startswith(role))
        assert line.split()[1:] == list(commands), output
        for command in ("invite", "bundles", "report"):
            assert command in commands, commands
        assert "review" not in output, output

    def test_example_project(self, tmp_path: Path) -> None:
        """Pprl invite and pprl bundles accept the example project.yml.

        CI makes its test bundles from it.
        """
        example = for_running_release(read_text(EXAMPLES / "project.yml"))
        rc, output = _invite(tmp_path / "invited", example)
        assert rc == 0, output
        write_text(tmp_path / "project.yml", example)
        make_workspace(tmp_path, role="coordinator")
        save_public_keys(tmp_path, project_sites(yaml.safe_load(example)))
        rc, output = run_in(tmp_path, ["bundles"])
        assert rc == 0, output
        assert (_bundle_path(tmp_path, "link.bundle.pprl")).exists()
        assert (_bundle_path(tmp_path, "merge.bundle.pprl")).exists()
        assert (_bundle_path(tmp_path, "recipient.bundle.pprl")).exists()
        for site in ("site_a", "site_b", "site_c"):
            assert (_bundle_path(tmp_path, f"{site}.bundle.pprl")).exists()

    def test_rules_as_written(self, tmp_path: Path) -> None:
        """Rules written unquoted, as the reference doc shows them, are read correctly.

        `on` (found_in's key) and `no` (a one_of value) are never read as
        booleans.
        """
        tables = """
tables:
  visits:
    primary_key: [person_id]
    keep:
      - one_of: {smoker: [yes, no]}
    columns:
      smoker: {prefer: []}
  scores:
    primary_key: [person_id]
    keep:
      - found_in: {table: visits, on: [person_id]}
    columns:
      score: {prefer: [{highest: score}]}
"""
        project = yaml_text({k: v for k, v in PROJECT.items() if k != "tables"})
        write_text(tmp_path / "project.yml", project + tables)
        make_workspace(tmp_path, role="coordinator")
        save_public_keys(tmp_path, SITES)
        rc, output = run_in(tmp_path, ["bundles"])
        assert rc == 0, output
        site = _read(_bundle_path(tmp_path, "site_a.bundle.pprl"))
        assert site["tables"]["visits"]["keep"] == [
            {"one_of": {"smoker": ["yes", "no"]}}
        ]
        assert site["tables"]["scores"]["keep"] == [
            {"found_in": {"table": "visits", "on": ["person_id"]}}
        ]

    # Each setting that lists values a column may have, with the values to fill in
    LISTED_VALUES: ClassVar = {
        "one_of": """
    keep: [{one_of: {kind: [VALUES]}}]
    columns: {score: {prefer: []}}
""",
        "scale": """
    keep: []
    columns: {score: {prefer: [{top_ordinal: {column: score, scale: [VALUES]}}]}}
""",
        "partitions": """
    keep: []
    partition_by: kind
    partitions: {VALUES}
""",
    }

    def _listing(self, setting: str, values: list[str]) -> str:
        """Write a project.yml whose ``setting`` lists ``values``, as YAML text."""
        rules = "{columns: {score: {prefer: []}}}"
        if setting == "partitions":
            values = [f"{value}: {rules}" for value in values]
        listed = self.LISTED_VALUES[setting].replace("VALUES", ", ".join(values))
        project = yaml_text({k: v for k, v in PROJECT.items() if k != "tables"})
        table = f"  scores:\n    primary_key: [person_id, kind]{listed}"
        return f"{project}tables:\n{table}"

    @pytest.mark.parametrize("setting", LISTED_VALUES)
    def test_listed_values_as_text(self, tmp_path: Path, setting: str) -> None:
        """Text, whole numbers and dates are listed as they are written.

        Every bundle that has the values holds them as text.
        """
        text = self._listing(setting, ["low", "1", "-2", "2024-01-01", "'1.50'"])
        expected = ["low", "1", "-2", "2024-01-01", "1.50"]
        rc, output = _invite(tmp_path / "invited", text)
        assert rc == 0, output
        write_text(tmp_path / "project.yml", text)
        make_workspace(tmp_path, role="coordinator")
        save_public_keys(tmp_path, SITES)
        rc, output = run_in(tmp_path, ["bundles"])
        assert rc == 0, output
        site = _read(_bundle_path(tmp_path, "site_a.bundle.pprl"))["tables"]["scores"]
        merge = _read(_bundle_path(tmp_path, "merge.bundle.pprl"))["tables"]["scores"]
        if setting == "one_of":
            assert site["keep"] == [{"one_of": {"kind": expected}}]
        elif setting == "scale":
            item = {"top_ordinal": {"column": "score", "scale": expected}}
            assert site["compared"] == [{"partition": None, "compare": item}]
            assert merge["columns"] == {"score": {"prefer": [item]}}
        else:
            assert site["partitions"] == {"kind": expected}
            assert list(merge["partitions"]) == expected

    @pytest.mark.parametrize("setting", LISTED_VALUES)
    @pytest.mark.parametrize(
        ("values", "problem"),
        [
            (["null"], "form"),
            (["true"], "form"),
            (["1.50"], "form"),
            (["2024-01-01 10:00:00"], "form"),
            (["1", "'1'"], "repeated"),
        ],
        ids=["null", "true", "decimal", "time", "repeated"],
    )
    def test_listed_values_refused(
        self, tmp_path: Path, setting: str, values: list[str], problem: str
    ) -> None:
        """A value whose form would change as text is refused, and so is a repeat."""
        rc, output = _invite(tmp_path, self._listing(setting, values))
        assert rc == 1, output
        assert shows(msg.VALUE_PROBLEMS[problem], output), output

    @pytest.mark.parametrize("setting", ["one_of", "scale"])
    @pytest.mark.parametrize("value", ["[1]", "{a: 1}"])
    def test_listed_blocks_refused(
        self, tmp_path: Path, setting: str, value: str
    ) -> None:
        """A list or a block is not a value that a column may have."""
        rc, output = _invite(tmp_path, self._listing(setting, [value]))
        assert rc == 1, output
        assert shows(msg.VALUE_PROBLEMS["form"], output), output

    @pytest.mark.parametrize(
        ("written", "value"),
        [
            ("0", 0),
            ("-12", -12),
            ("0.50", 0.5),
            ("true", True),
            ("no", "no"),
            ("007", "007"),
            ("010", "010"),
            ("+5", "+5"),
            ("-0", "-0"),
            ("1_024", "1_024"),
            ("0x10", "0x10"),
            ("11:00", "11:00"),
            ("11:00.5", "11:00.5"),
            ("2026-02-30", "2026-02-30"),
        ],
    )
    def test_values_as_written(
        self, tmp_path: Path, written: str, value: object
    ) -> None:
        """Only plain numbers are read as numbers, and only true and false as such.

        Anything else stays text, exactly as written. A code such as 010 is
        never read as 8, nor a time as a number of seconds. A date that does
        not exist stays text, for the setting's own check to report.
        """
        path = tmp_path / "values.yml"
        write_text(path, f"value: {written}\n")
        contents = load_yaml(path)
        assert contents == {"value": value}
        assert isinstance(contents, dict)
        assert type(contents["value"]) is type(value)

    @pytest.mark.parametrize(
        "tagged",
        [
            "!!int 010",
            "!!int 0x400",
            "!!binary aGk=",
            "!!set {a: null}",
            "!!omap [a: 1]",
            "!!str 5",
            "! 5",
            "!local 5",
            "!<tag:yaml.org,2002:int> 8",
        ],
    )
    def test_tag_refused(self, tmp_path: Path, tagged: str) -> None:
        """An explicit tag is refused at its place, so only the plain form counts."""
        path = tmp_path / "values.yml"
        write_text(path, f"name: Example\nvalue: {tagged}\n")
        with pytest.raises(YamlParseError) as problem:
            load_yaml(path)
        assert (problem.value.line, problem.value.column) == (2, 8)

    @pytest.mark.parametrize(
        ("text", "line", "column"),
        [
            ("value: &rules {share: 1}\n", 2, 8),
            ("value: *rules\n", 2, 8),
            ("value:\n  share: 1\n  <<: {type: text}\n", 4, 3),
        ],
        ids=["anchor", "alias", "merge"],
    )
    def test_anchor_refused(
        self, tmp_path: Path, text: str, line: int, column: int
    ) -> None:
        """An anchor, an alias or a merge key is refused at its place.

        Each setting is written out where it applies, so that a small file
        can never stand for far more settings than it holds.
        """
        path = tmp_path / "values.yml"
        write_text(path, "name: Example\n" + text)
        with pytest.raises(YamlParseError) as problem:
            load_yaml(path)
        assert (problem.value.line, problem.value.column) == (line, column)

    def test_equals_key(self, tmp_path: Path) -> None:
        """A key written `=`, which YAML gives a tag of its own, is read as text."""
        path = tmp_path / "values.yml"
        write_text(path, "=: 1\nname: Example\n")
        assert load_yaml(path) == {"=": 1, "name": "Example"}

    @pytest.mark.parametrize("quoted", ["'010'", '"!!int 010"', "'&rules'", "'<<'"])
    def test_quoted_value_is_text(self, tmp_path: Path, quoted: str) -> None:
        """A quoted value is read as text, exactly as written inside the quotes."""
        path = tmp_path / "values.yml"
        write_text(path, f"value: {quoted}\n")
        assert load_yaml(path) == {"value": quoted[1:-1]}

    @pytest.mark.parametrize(
        "value",
        [
            "!!int hidden",
            "!!int ''",
            "!!float hidden",
            "!!bool hidden",
            "!!timestamp hidden",
            "9" * 5000,
            "[" * 3000 + "]" * 3000,
        ],
        ids=["int", "empty", "float", "bool", "date", "long", "nested"],
    )
    def test_unreadable_value(self, tmp_path: Path, value: str) -> None:
        """A value that cannot be read is refused like any other bad layout.

        The message never quotes it, and gives its place, unless it is nested
        too deeply to have one.
        """
        text = f"name: Example\npatient_id: {value}\n"
        path = tmp_path / "values.yml"
        write_text(path, text)
        with pytest.raises(YamlParseError) as problem:
            load_yaml(path)
        place = ("?", "?") if value.startswith("[") else (2, 13)
        assert (problem.value.line, problem.value.column) == place
        rc, output = _invite(tmp_path / "project", text)
        assert rc == 1, output
        assert shows(msg.CONFIG_NOT_YAML, output), output
        assert "hidden" not in output, output

    @pytest.mark.parametrize(
        ("written", "repeated"),
        [
            ("  threshold: 0.95\n", "  threshold: 0.95\n  threshold: 0.95\n"),
            ("  scores:\n", "  scores: {primary_key: [person_id]}\n  scores:\n"),
            ("    keep: []\n", "    keep: [{not_empty: score}]\n    keep: []\n"),
            ("{highest: score}", "{highest: note, highest: score}"),
            ("{share: 1,", "{share: 0.5, 'share': 1,"),
        ],
        ids=["linkage", "tables", "table", "inline", "quoted"],
    )
    def test_repeated_key(self, tmp_path: Path, written: str, repeated: str) -> None:
        """A key given twice in the same settings is refused, at any level.

        Keeping either value would silently ignore the other, which could be
        a rule that leaves rows out.
        """
        own = {k: v for k, v in PROJECT.items() if k not in ("tables", "fields")}
        text = yaml_text(own) + (
            "fields:\n"
            "  name: {share: 1, type: text, required_for_hashing: false}\n"
            "tables:\n"
            "  visits:\n"
            "    primary_key: [person_id]\n"
            "    keep: [{not_empty: person_id}]\n"
            "    columns: {}\n"
            "  scores:\n"
            "    primary_key: [person_id]\n"
            "    keep: []\n"
            "    columns:\n"
            "      score: {prefer: [{highest: score}]}\n"
        )
        assert text.count(written) == 1, text
        for name, contents, code in (
            ("once", text, 0),  # primary_key is in both tables, which is no repeat
            ("twice", text.replace(written, repeated), 1),
        ):
            folder = tmp_path / name
            rc, output = _invite(folder, contents)
            assert rc == code, f"{name}:\n{output}"
            assert _outbox(folder).exists() == (code == 0), name

    def test_every_setting_required(self, tmp_path: Path) -> None:
        """Pprl invite names each setting that project.yml leaves out, at every level.

        All of them are reported at once, with the block that each belongs in.
        Alone, each is enough to refuse the file.
        """
        partitioned = {
            "primary_key": ["person_id", "kind"],
            "keep": [],
            "partition_by": "kind",
            "partitions": {"a": {"columns": {}}},
        }
        scores = MERGE_TABLES["scores"] | {"keep": []}
        salted = HASHING | {"record_salt": {"field": "zip", "length": None}}
        whole = PROJECT | {
            "fields": salt_fields("zip"),
            "hashing": salted,
            "tables": {"scores": scores, "kinds": partitioned},
        }
        blocks = {
            (): "The config file project.yml",
            ("fields", "zip"): "The field zip in `fields`",
            ("hashing",): "`hashing`",
            ("hashing", "record_salt"): "`record_salt`",
            ("linkage",): "`linkage`",
            ("tables", "scores"): "The table scores",
            ("tables", "kinds"): "The table kinds",
            ("tables", "kinds", "partitions", "a"): (
                "The entry for a under `partitions` of the table kinds"
            ),
        }

        def problems(project: dict) -> list[str]:
            ctx = ValidationContext()
            check_project(ctx, project)
            return [_wording.shown_text(detail) for _, detail in ctx.rows]

        assert problems(whole) == []
        for path, place in blocks.items():
            for key in _block(whole, path):
                project = copy.deepcopy(whole)
                del _block(project, path)[key]
                found = "\n".join(problems(project))
                assert f"{place} leaves out the setting {key}." in found

        ends = {
            ("fields", "zip"): "type",
            ("hashing", "record_salt"): "length",
            ("linkage",): "threshold",
            ("tables", "scores"): "keep",
            ("tables", "kinds", "partitions", "a"): "columns",
        }
        project = copy.deepcopy(whole)
        for path, key in ends.items():
            del _block(project, path)[key]
        rc, output = _invite(tmp_path, project)
        assert rc == 1, output
        shown = " ".join(output.split())
        for path, key in ends.items():
            assert f"{blocks[path]} leaves out the setting {key}." in shown, output

    @pytest.mark.parametrize("column", OWN_NAMES)
    @pytest.mark.parametrize("place", ["key", "columns", "partition"])
    def test_own_columns_refused(self, tmp_path: Path, place: str, column: str) -> None:
        """Pprl invite refuses a table's column with a name that pprl keeps."""
        rules = {"columns": {column: {"drop_after_merge": True}}}
        table = {
            "key": {"primary_key": ["person_id", column], "columns": {}},
            "columns": {"primary_key": ["person_id"], **rules},
            "partition": {
                "primary_key": ["person_id", "kind"],
                "partition_by": "kind",
                "partitions": {"a": {"columns": {}}, "b": rules},
            },
        }[place]
        tables = {"scores": table | {"keep": []}}
        rc, output = _invite(tmp_path, PROJECT | {"tables": tables})
        assert rc == 1, output
        assert shows(msg.TABLE_COLUMNS_RESERVED, output), output
        shown = " ".join(output.split())
        assert f"The table scores gives the column {column} a name" in shown, output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"

    @pytest.mark.parametrize("name", OWN_NAMES)
    def test_own_field_refused(self, tmp_path: Path, name: str) -> None:
        """Pprl invite refuses a field with a name that pprl keeps."""
        fields = dict(SYNTH_FIELDS)
        fields[name] = fields.pop("city")
        rc, output = _invite(tmp_path, PROJECT | {"fields": fields})
        assert rc == 1, output
        assert shows(msg.FIELD_RESERVED, output), output
        assert f"a field named {name}, a name" in " ".join(output.split()), output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"

    @pytest.mark.parametrize("name", [n for n in OWN_NAMES if n != PERSON_KEY])
    def test_own_id_column_refused(self, tmp_path: Path, name: str) -> None:
        """Pprl invite refuses an id column with a name that pprl keeps."""
        rc, output = _invite(tmp_path, PROJECT | {"patient_id": name})
        assert rc == 1, output
        assert shows(msg.ID_COLUMN_RESERVED, output), output
        assert f"`patient_id` is {name}, a name" in " ".join(output.split()), output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"

    def test_person_key_as_id(self, tmp_path: Path) -> None:
        """The id column may be named person_key, since pprl's own replaces it."""
        tables = {"scores": {"primary_key": [PERSON_KEY], "keep": [], "columns": {}}}
        project = PROJECT | {"patient_id": PERSON_KEY, "tables": tables}
        rc, output = _invite(tmp_path, project)
        assert rc == 0, output

    @pytest.mark.parametrize(
        ("name", "shown"),
        [
            (2024, "2024"),
            (1.5, "1.5"),
            (True, "true"),
            (None, "null"),
            (date(2024, 1, 1), "2024-01-01"),
        ],
        ids=["number", "decimal", "true", "null", "date"],
    )
    def test_field_name_not_text(
        self, tmp_path: Path, name: object, shown: str
    ) -> None:
        """Pprl invite refuses a field whose name YAML reads as other than text.

        Each such name is named in the message as it was written, and nothing
        is made.
        """
        fields: dict[object, dict] = dict(SYNTH_FIELDS)
        fields[name] = fields.pop("city")
        rc, output = _invite(tmp_path, PROJECT | {"fields": fields})
        assert rc == 1, output
        assert shows(msg.FIELD_NAMES_INVALID, output), output
        assert f"do not: {shown}." in " ".join(output.split()), output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"

    # Each setting that names a column, and the message that refuses a name
    # that is not one there
    COLUMN_PLACES: ClassVar[dict[str, Message]] = {
        "field": msg.FIELD_NAMES_INVALID,
        "patient_id": msg.ID_COLUMN_INVALID,
        "columns": msg.TABLE_COLUMN_NAMES_INVALID,
        "primary_key": msg.TABLE_COLUMN_NAMES_INVALID,
        "partition_by": msg.TABLE_COLUMN_NAMES_INVALID,
        "partition": msg.TABLE_COLUMN_NAMES_INVALID,
    }

    @staticmethod
    def _column_named(place: str, name: object) -> dict:
        """Return the project's settings, with a column named ``name`` at ``place``."""
        id_column = "patient_id" if place == "patient_id" else PROJECT["patient_id"]
        key = [name] if place == "patient_id" else [PROJECT["patient_id"]]
        table: dict[str, object] = {"primary_key": key, "keep": [], "columns": {}}
        if place == "field":
            fields: dict[object, dict] = dict(SYNTH_FIELDS)
            fields[name] = fields.pop("city")
            return PROJECT | {"fields": fields}
        if place == "columns":
            table["columns"] = {name: {"drop_after_merge": True}}
        if place in {"primary_key", "partition_by"}:
            table["primary_key"] = [*key, name]
        if place in {"partition_by", "partition"}:
            del table["columns"]
            rules = {
                "columns": {name: {"drop_after_merge": True}}
                if place == "partition"
                else {}
            }
            by = name if place == "partition_by" else "kind"
            if place == "partition":
                table["primary_key"] = [*key, "kind"]
            table |= {"partition_by": by, "partitions": {"a": rules}}
        project = PROJECT | {"tables": {"scores": table}}
        return project | ({id_column: name} if place == "patient_id" else {})

    @staticmethod
    def _problems(project: dict) -> list[str]:
        ctx = ValidationContext()
        check_project(ctx, project)
        return [_wording.shown_text(detail) for _, detail in ctx.rows]

    def test_longest_column_names(self) -> None:
        """A column may have a name as long as pprl allows, in any setting.

        It may hold spaces and letters from outside ASCII.
        """
        name = ("Prénom de l'exemple " * LONGEST_COLUMN)[: LONGEST_COLUMN - 1] + "x"
        for place in self.COLUMN_PLACES:
            problems = self._problems(self._column_named(place, name))
            assert problems == [], f"{place}: {problems}"

    @pytest.mark.parametrize("place", list(COLUMN_PLACES))
    @pytest.mark.parametrize(
        ("name", "shown"),
        [
            ("x" * (LONGEST_COLUMN + 1), f'"{"x" * LONGEST_COLUMN}"...'),
            ("", '""'),
            (" name", '" name"'),
            ("name ", '"name "'),
            ("a\nb", r'"a\nb"'),
            ("a\x1b[31mb", r'"a\x1b[31mb"'),
            ("a\u202eb", r'"a\u202eb"'),
            (2024, "2024"),
        ],
        ids=[
            "too-long",
            "empty",
            "space-before",
            "space-after",
            "newline",
            "escape",
            "right-to-left",
            "number",
        ],
    )
    def test_bad_column_names(self, place: str, name: object, shown: str) -> None:
        """Every setting that names a column refuses a name that cannot be one.

        The name is shown as it is written, with its control characters
        escaped, and cut short if it is too long.
        """
        problems = "\n".join(self._problems(self._column_named(place, name)))
        message = self.COLUMN_PLACES[place]
        assert shows(message, problems), problems
        assert f"{LONGEST_COLUMN} or fewer characters" in problems, problems
        assert shown in problems, problems
        assert "\x1b" not in problems, "Control characters are escaped"

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"name": 2026}, msg.PROJECT_NAME_INVALID),
            ({"tables": ["scores"]}, msg.TABLES_NOT_SETTINGS),
            (
                {"tables": {"scores": _SCORES | {"columns": ["score"]}}},
                msg.COLUMNS_NOT_SETTINGS,
            ),
            (
                {
                    "tables": {
                        "scores": {
                            "primary_key": ["person_id"],
                            "keep": [],
                            "partition_by": "kind",
                            "partitions": {"a": {"columns": {}}},
                        }
                    }
                },
                msg.PARTITION_BY_NOT_IN_KEY,
            ),
        ],
        ids=["name", "tables", "columns", "partition_by"],
    )
    def test_settings_of_another_form(
        self, tmp_path: Path, changes: dict, message: Message
    ) -> None:
        """Pprl invite refuses a setting written in another form, and says which."""
        rc, output = _invite(tmp_path, PROJECT | changes)
        assert rc == 1, output
        assert shows(message, output), output
        assert not style_problems(output, rejected=True), output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"

    @staticmethod
    def _contact(place: str, text: str) -> dict:
        """Return the project's settings, with ``text`` in a name or an email.

        ``place`` is project for the project's name, or name or email for the
        first person's.

        The text goes in the middle of what the setting holds, so that it is
        still a name, or an email address, once the text is left out.
        """
        if place == "project":
            return PROJECT | {"name": f"Study {text}2026"}
        first, *others = people(SITES)
        value = {"name": f"Ana {text}Example", "email": f"ana{text}@example.org"}
        return PROJECT | {"people": [first | {place: value[place]}, *others]}

    @pytest.mark.parametrize("place", ["project", "name", "email"])
    @pytest.mark.parametrize(
        ("character", "shown"),
        [("\x1b", r'"\x1b"'), ("\n", r'"\n"'), ("\u202e", r'"\u202e"')],
        ids=["escape", "newline", "right-to-left"],
    )
    def test_names_with_control_characters(
        self, place: str, character: str, shown: str
    ) -> None:
        """A name or an email address may not hold a character that isn't shown.

        The character is named, escaped, and only once.
        """
        problems = self._problems(self._contact(place, character))
        assert len(problems) == 1, problems
        text, _fix = problems[0].split("\n")
        assert shown in text, problems
        assert character not in text, "The character is escaped"
        if place == "project":
            assert shows(msg.PROJECT_NAME_CONTROL(character=shown), problems[0])
        else:
            assert f"the {place} of the person" in text, problems

    @pytest.mark.parametrize("place", ["project", "name", "email"])
    def test_names_from_any_script(self, place: str) -> None:
        """A name or an email address may hold letters from outside ASCII."""
        assert self._problems(self._contact(place, "Zoë-Ελένη-李-")) == []

    @pytest.mark.parametrize(
        ("table", "place"),
        [
            ({"columns": {"kind": {"drop_after_merge": True}}}, "scores"),
            (
                {
                    "partition_by": "kind",
                    "partitions": {
                        "a": {"columns": {"score": {"drop_after_merge": True}}},
                        "b": {"columns": {"kind": {"prefer": []}}},
                    },
                },
                "scores[b]",
            ),
        ],
    )
    def test_key_rules_refused(self, tmp_path: Path, table: dict, place: str) -> None:
        """Pprl invite refuses a merge rule for a column of the primary key."""
        settings = {"primary_key": ["person_id", "kind"], "keep": [], **table}
        rc, output = _invite(tmp_path, PROJECT | {"tables": {"scores": settings}})
        assert rc == 1, output
        assert shows(msg.PRIMARY_KEY_RULES, output), output
        shown = " ".join(output.split())
        assert f"{place} has rules for the column kind, " in shown, output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"

    @pytest.mark.parametrize(
        ("rules", "message"),
        [
            (
                {"columns": {"score": {"prefer": [{"newest": {}}]}}},
                msg.STRATEGY_UNKNOWN,
            ),
            (
                {
                    "columns": {
                        "score": {
                            "prefer": [],
                            "drop_after_merge": False,
                        }
                    }
                },
                msg.COLUMN_BAD_DROP,
            ),
            (
                {
                    "columns": {
                        "score": {"same_row_as": "note"},
                        "note": {"same_row_as": "score"},
                    }
                },
                msg.SAME_ROW_NO_PREFER,
            ),
            (
                {"partition_by": "person_id", "partitions": ["a"]},
                msg.PARTITIONS_NOT_SETTINGS,
            ),
            (
                {
                    "columns": {"score": {"drop_after_merge": True}},
                    "partition_by": "person_id",
                    "partitions": {
                        "a": {"columns": {"score": {"drop_after_merge": True}}}
                    },
                },
                msg.COLUMNS_AND_PARTITIONS,
            ),
        ],
    )
    def test_merge_rules_checked(
        self, tmp_path: Path, rules: dict, message: Message
    ) -> None:
        """Pprl invite refuses merge rules that are wrong without any data."""
        tables = {
            "scores": {
                "primary_key": ["person_id"],
                "keep": [],
                **rules,
            }
        }
        rc, output = _invite(tmp_path, PROJECT | {"tables": tables})
        assert rc == 1, output
        assert shows(message, output), output
        assert files_in(tmp_path) == ["project.yml"], "Nothing is made"


class TestLongestSettings:
    """The longest settings that a project can have."""

    def _settings(self, count: int) -> dict:
        """Return a project's settings, whose rules list ``count`` values.

        Each value is of the longest length, and each rule lists the most
        values that it may.
        """
        values = [f"{n:0{LONGEST_VALUE}}" for n in range(count)]
        keep = [
            {"one_of": {"score": values[start : start + MOST_ONE_OF]}}
            for start in range(0, count, MOST_ONE_OF)
        ]
        return PROJECT | {"tables": {"scores": MERGE_TABLES["scores"] | {"keep": keep}}}

    def _problems(self, project: dict) -> list[str]:
        """List the problems that pprl invite finds in ``project``."""
        ctx = ValidationContext()
        check_project(ctx, project)
        return [detail for _label, detail in ctx.rows]

    def test_accepted_ones_are_written(self, tmp_path: Path) -> None:
        """Settings nearly as long as pprl invite accepts make a readable bundle."""
        # Each value takes its length in a bundle, and four characters more
        # with its quotes and the comma and space after it.
        room = (MAX_JSON - _coordinator_files._ROOM_FOR_KEYS) // 2
        most = room // (LONGEST_VALUE + 4)
        [problem] = self._problems(self._settings(most + 1))
        assert shows(msg.SETTINGS_TOO_LONG, problem)
        accepted = self._settings(most - 50)
        assert self._problems(accepted) == []
        tables = site_tables(accepted["tables"])
        path = tmp_path / "site_a.bundle.pprl"
        write_bundle_file(path, "site", site="site_a", tables=tables)
        assert _read(path)["tables"] == tables

    def test_prepared_file_is_readable(self, tmp_path: Path) -> None:
        """The largest tables that pprl invite accepts make a readable prepared file.

        They are the most tables, with the most columns, each with the
        longest name allowed.
        """
        names = [f"{n:0{LONGEST_COLUMN}}" for n in range(MOST_COLUMNS - 1)]
        table = {
            "primary_key": [PROJECT["patient_id"]],
            "keep": [],
            "columns": {name: {"drop_after_merge": True} for name in names},
        }
        tables = {f"{n:0{LONGEST}}": table for n in range(MOST_TABLES)}
        accepted = PROJECT | {"tables": tables}
        assert self._problems(accepted) == []
        sent = site_tables(tables)
        # The tables have the same columns, so they share one empty frame.
        empty = {
            columns: pd.DataFrame(columns=list(columns))
            for columns in {tuple(table["columns"]) for table in sent.values()}
        }
        members = {name: empty[tuple(table["columns"])] for name, table in sent.items()}
        for name in (Member.STUDY_IDS, Member.NOT_HASHED):
            members[name] = pd.DataFrame(columns=[STUDY_ID])
        path = tmp_path / "site_a.prepared.pprl"
        _pprl_file.write(path, "prepared", members, provenance=provenance("site_a"))
        header = _pprl_file.read(path, "prepared", lazy=True).header
        assert len(header["members"]) == len(members)

    def test_room_for_every_key(self, tmp_path: Path) -> None:
        """The room kept for keys holds the most that a project can have.

        They are the link agent's, with the most sites, of the longest names.
        """
        sites = [f"{n:0{LONGEST}}" for n in range(MOST_SITES)]
        coordinator_workspace(tmp_path, **with_sites(sites))
        path = _bundle_path(tmp_path, "link.bundle.pprl")
        member = _pprl_file.read(path).members["key"]
        size = _coordinator_files.settings_size(read_test_bundle(path, "link"))
        assert len(json.dumps(member)) - size < _coordinator_files._ROOM_FOR_KEYS
