"""Run the usability cases: one input given to one command, through the command line.

Each case runs in a new workspace, with a copy of the same valid inputs.
"""

import contextlib
import io
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, overload
from unittest import mock

from pprl_kit import _coordinator_files, _merge, _pprl_file
from pprl_kit._encoding import hash_from_text, hash_text
from pprl_kit._io import read_csv_frame, write_csv_frame, write_text
from pprl_kit._pprl_file import file_name
from pprl_kit._workspace import read as read_workspace
from pprl_kit.cli import main
from tests.helpers.bundles import write_bundle, write_bundle_file
from tests.helpers.data import (
    as_records,
    hash_records,
    link_sites,
    records_name,
    run_scenario,
    two_site_scenario,
    write_records,
)
from tests.helpers.files import (
    hash_rows,
    linkage_rows,
    packed_tables,
    read_hashes,
    reheader,
    write_again,
    write_locked_hashes,
    write_locked_linkage,
    write_locked_tables,
    write_packed,
    write_prepared,
)
from tests.helpers.keys import merge_key, recipient_key_pair, write_owner_key_pair
from tests.helpers.output import strip_ansi
from tests.helpers.project import (
    HASHING,
    MERGE_TABLES,
    PROJECT_SETTINGS,
    SYNTH_FIELDS,
    SYNTH_ID,
    SYNTH_SECRET,
    linkage_names,
    provenance,
    write_yaml,
)
from tests.helpers.workspaces import cli_in, make_workspace, save_public_keys

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from pprl_kit._wording import Message
    from tests.helpers.output import Said

# The commands that the cases run: pprl on its own, and each one that takes input.
COMMANDS = (
    "pprl",
    "invite",
    "bundles",
    "hash",
    "pack",
    "unpack",
    "link",
    "merge",
    "inspect",
)
# The commands whose settings come from the workspace's bundle.
BUNDLED = ("hash", "pack", "unpack", "link", "merge", "inspect")

# The private key that the merged dataset file in the inputs is locked to. For unpack,
# it replaces the one in the recipient's workspace.
RECIPIENT_KEY = "recipient_key.pprl"

# The role whose workspace a command runs in, if not a site's.
ROLES = {
    "link": "link",
    "merge": "merge",
    "unpack": "recipient",
    "invite": "coordinator",
    "bundles": "coordinator",
}
# The files that a command reads by a fixed name, and the input that each is a copy of.
FIXED_INPUTS = {
    "hash": {"patients.csv": "patients_a.csv"},
    # The hash file that the site sent, which its linkage file was linked from.
    "pack": {"outbox/link/site_a.hashes.pprl": file_name("hashes", "site_a")},
    "unpack": {file_name("private_key", "recipient"): RECIPIENT_KEY},
}

# The commands that make the workspace themselves, so their cases run in a new folder.
STARTING = ("invite",)


def role_of(command: str) -> str:
    """Return the role whose workspace ``command`` runs in."""
    return ROLES.get(command, "site")


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


class _Drop:
    def __repr__(self) -> str:
        return "DROP"


DROP = _Drop()  # Removes a setting or a file.


@dataclass(frozen=True)
class Case:
    """One input given to one command, and what pprl does with it.

    The workspace has the valid inputs, and either the role's bundle or a project.yml.
    A case changes these:

    - ``bundle`` replaces some of the bundle's settings, and ``bundle_text`` the whole
      file.
    - ``config`` replaces some of project.yml's settings, and ``config_text`` the whole
      file.
    - ``files`` writes other files.

    DROP removes a file, or a setting of ``config``. The contents of ``bundle_text`` and
    ``files`` can also be a function, of the bundle's path or of the workspace.
    "{workspace}" in ``argv`` or ``config`` stands for the workspace's path.

    ``answers`` is what the user types, if the command asks. After it, there is no more
    input.

    The command is ``accepted`` (exit code 0), or rejected (exit code 1), or ``crashes``
    with an uncaught exception of that type. Its output, or the exception's message, or
    else the [INFO] lines in the log, must show all of ``says``.
    """

    command: str
    did: str  # What the user did, in a few words.
    says: str | Message | Said | tuple
    config: dict = field(default_factory=dict)
    config_text: str | _Drop | None = None
    bundle: dict = field(default_factory=dict)
    bundle_text: str | bytes | Callable[[Path], str | bytes] | _Drop | None = None
    role: str | None = None  # The workspace's role, if not the command's.
    files: dict = field(default_factory=dict)
    argv: tuple | None = None
    answers: str = ""
    accepted: bool = False
    crashes: str | None = None
    creates: str | None = None  # A file that must exist afterward.

    @property
    def outcome(self) -> str:
        """Return the outcome in words."""
        if self.crashes:
            return f"crashes ({self.crashes})"
        return "accepted" if self.accepted else "rejected"

    @property
    def says_all(self) -> tuple:
        """Return each message or text that must be shown."""
        return self.says if isinstance(self.says, tuple) else (self.says,)


# The config file that each command reads by default, and its valid contents.
CONFIG_NAMES = dict.fromkeys(("invite", "bundles"), "project.yml")

DEFAULT_CONFIGS = dict.fromkeys(("invite", "bundles"), PROJECT_SETTINGS)


def build_inputs(folder: Path) -> None:
    """Write in ``folder`` the valid files that every case starts from.

    patients_a.csv, patients_b.csv  two sites' patients, 8 of them at both
    tables/scores.csv               site_a's table
    site_a.prepared.pprl, site_b... each site's table, as pprl hash writes it, but
                                    with person_ids as study_ids
    site_a.records.csv, site_b...   each site's records, with those study_ids
    site_a.hashes.pprl, site_b...   their hashes
    512.hashes.pprl                 site_b's hashes with 512 bits, not 1024
    other_secret.hashes.pprl        site_b's hashes, made with another secret
    site_a.linkage.pprl, site_b...  the linkage files of the two sites
    site_a.tables.pprl, site_b...   each site's table, as pprl pack writes it
    merged.pprl                     the merged dataset, as pprl merge writes it
    recipient_key.pprl              the recipient's private key, which unlocks it
    """
    folder = Path(folder)
    staging = folder.parent / f"{folder.name}_staging"
    rc = run_scenario(staging, two_site_scenario(shared=8, only_a=2, only_b=2))
    assert rc == 0, "Could not build the usability inputs"
    folder.mkdir(parents=True, exist_ok=True)
    scored, prepared = {}, {}
    for site, suffix in (("site_a", "a"), ("site_b", "b")):
        patients = read_csv_frame(staging / "scenario" / site / "patients.csv")
        write_csv_frame(patients, folder / f"patients_{suffix}.csv")
        scores = patients[[SYNTH_ID]].copy()
        scores["score"] = [str(len(name)) for name in patients["name"]]
        prepared[site] = write_prepared(
            folder / file_name("prepared", site), site, {"scores": scores}
        )
        write_records(patients, folder / records_name(site))
        scored[site] = as_records(scores)
        if site == "site_a":
            (folder / "tables").mkdir()
            write_csv_frame(scores, folder / "tables" / "scores.csv")
    for site, output, secret in (
        ("site_a", file_name("hashes", "site_a"), SYNTH_SECRET),
        ("site_b", file_name("hashes", "site_b"), SYNTH_SECRET),
        ("site_b", "other_secret.hashes.pprl", "9" * 64),
    ):
        rc = hash_records(
            patients=records_name(site),
            secret=secret,
            fields=SYNTH_FIELDS,
            output=output,
            hashing=HASHING,
            provenance=provenance(site),
            inputs=[prepared[site]],
            folder=folder,
        )
        assert rc == 0, f"Could not hash {output}"
    # pprl itself does not write hashes of this length.
    hashes = read_hashes(folder / file_name("hashes", "site_b"))
    write_locked_hashes(
        folder / "512.hashes.pprl",
        hashes.assign(
            hash=[hash_text(hash_from_text(clk)[:512]) for clk in hashes["hash"]]
        ),
        provenance=provenance("site_b"),
    )
    rc = link_sites(folder, 0.95, copied_to="linked")
    assert rc == 0, "Could not link the inputs"
    for name in linkage_names():
        (folder / "linked" / name).rename(folder / name)
    shutil.rmtree(folder / "linked")
    for site, rows in scored.items():
        write_packed(
            folder / file_name("tables", site),
            {"scores": rows},
            _pprl_file.read(folder / file_name("linkage", site)),
        )
    merge_bundle = _coordinator_files.bundle_name("merge")
    write_bundle_file(
        folder / merge_bundle, "merge", merge_key(recipient_key_pair(staging / "keys"))
    )
    # This private key is only for the merge here. A merge workspace has its own copy.
    merge_private = file_name("private_key", "merge")
    write_owner_key_pair(staging / "merge", "merge")
    shutil.copy(staging / "merge" / merge_private, folder / merge_private)
    rc = _merge.merge(
        sites=["site_a", "site_b"],
        id_column=SYNTH_ID,
        tables=MERGE_TABLES,
        bundle=merge_bundle,
        output=file_name("merged"),
        private_key=merge_private,
        provenance=provenance(),
        folder=folder,
    )
    (folder / merge_private).unlink()
    (folder / merge_bundle).unlink()
    assert rc == 0, "Could not merge the inputs"
    shutil.copy(
        staging / "keys" / file_name("private_key", "recipient"),
        folder / RECIPIENT_KEY,
    )
    shutil.rmtree(staging)


def edited(
    name: str, change: Callable[[pd.DataFrame], pd.DataFrame]
) -> Callable[[Path], str]:
    """Make file text: the workspace's CSV file ``name``, with ``change`` applied."""

    def text(folder: Path) -> str:
        df = change(read_csv_frame(Path(folder) / name))
        return df.to_csv(index=False, lineterminator="\n")

    return text


def repacked(
    name: str,
    change: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    member: str | None = None,
    **header: object,
) -> Callable[[Path], bytes]:
    """Make file bytes: the workspace's pprl file ``name``, with ``change`` applied.

    The change is to ``member``, or else to the only CSV member. A file that is locked
    is locked again in the same way. ``header`` replaces settings in the header. Only a
    deliberate edit could make such a file.
    """

    def data(folder: Path) -> bytes:
        path = Path(folder) / name
        original = _pprl_file.read(path, check_build=False)
        staged = Path(folder) / ".repacked.pprl"
        kept = ("kind", "project", "bundle_set", "site", "inputs")
        written = {k: original.header[k] for k in kept} | header
        inputs = original.header["inputs"]
        if change is not None and original.header["kind"] == "tables":
            tables = packed_tables(path)
            key = member or next(iter(tables))
            tables[key] = change(tables[key])
            write_locked_tables(staged, tables, provenance=written, inputs=inputs)
        elif original.header["kind"] == "linkage":
            rows = linkage_rows(original)
            write_locked_linkage(
                staged,
                rows if change is None else change(rows),
                provenance=written,
                inputs=inputs,
            )
        elif original.locked and written["kind"] == "hashes":
            rows = hash_rows(original)
            write_locked_hashes(
                staged,
                rows if change is None else change(rows),
                provenance=written,
                inputs=inputs,
            )
            reheader(staged, _pprl_file.read_header(staged) | header)
        else:
            members = dict(original.members)
            if change is not None:
                key = member or next(
                    n for n, m in members.items() if not isinstance(m, dict)
                )
                members[key] = change(members[key])
            write_again(staged, members, written)
        result = staged.read_bytes()
        staged.unlink()
        return result

    return data


@overload
def _fill(value: str, folder: Path) -> str: ...
@overload
def _fill(value: list, folder: Path) -> list: ...
@overload
def _fill(value: dict, folder: Path) -> dict: ...
@overload
def _fill(value: object, folder: Path) -> object: ...
def _fill(value: object, folder: Path) -> object:
    """Replace "{workspace}" with the path in every string in ``value``."""
    if isinstance(value, str):
        return value.replace("{workspace}", str(folder))
    if isinstance(value, list):
        return [_fill(v, folder) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, folder) for k, v in value.items()}
    return value


def prepare_case(case: Case, inputs: Path, folder: Path) -> list[str]:
    """Make the workspace for ``case``, and return the command line to run.

    The command line leaves out the program's name.
    """
    folder = Path(folder)
    if case.command in STARTING:
        folder.mkdir(parents=True)
    else:
        make_workspace(folder, role=case.role or role_of(case.command))
    _copy_inputs(case, inputs, folder)
    if case.command in BUNDLED:
        _write_case_bundle(case, folder)
    if case.command == "bundles":
        save_public_keys(folder)
    _write_case_files(case, folder)
    _write_case_config(case, folder)
    if case.argv is None:
        return [case.command]
    return _fill(list(case.argv), folder)


def _copy_inputs(case: Case, inputs: Path, folder: Path) -> None:
    """Copy ``inputs`` to ``folder``, and add the command's fixed names."""
    shutil.copytree(inputs, folder, dirs_exist_ok=True)
    for name, source in FIXED_INPUTS.get(case.command, {}).items():
        if name != source:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(folder / source, folder / name)


def _write_case_bundle(case: Case, folder: Path) -> None:
    """Write the bundle for ``case``, or drop it."""
    write_bundle(folder, **case.bundle)
    marker = read_workspace(folder)
    assert marker.bundle_name is not None  # The case's role has a bundle.
    path = folder / marker.bundle_name
    text = case.bundle_text
    if text is DROP:
        path.unlink()
    elif text is not None:
        content = text(path) if callable(text) else text
        path.write_bytes(
            content if isinstance(content, bytes) else str(content).encode()
        )


def _write_case_files(case: Case, folder: Path) -> None:
    """Write or drop each of the case's files."""
    for name, text in case.files.items():
        path = folder / name
        if text is DROP:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        content = text(folder) if callable(text) else text
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            write_text(path, content, replace=True)


def _write_case_config(case: Case, folder: Path) -> None:
    """Write the config file for ``case``, or drop it."""
    config_name = CONFIG_NAMES.get(case.command)
    if case.config_text is DROP:
        if config_name:
            (folder / config_name).unlink(missing_ok=True)
        return
    if isinstance(case.config_text, str):
        assert config_name is not None  # Only commands that read a config get here.
        write_text(folder / config_name, case.config_text, replace=True)
    elif config_name:
        config = {**DEFAULT_CONFIGS[case.command], **case.config}
        config = {k: _fill(v, folder) for k, v in config.items() if v is not DROP}
        write_yaml(folder / config_name, config, replace=True)


def run_case(case: Case, inputs: Path, folder: Path) -> tuple[object, str]:
    """Run ``case`` in ``folder``/workspace.

    Return the exit code or the exception, and everything shown.
    """
    workspace = Path(folder) / "workspace"
    argv = prepare_case(case, inputs, workspace)
    out = io.StringIO()
    with (
        contextlib.chdir(workspace) if case.command in STARTING else cli_in(workspace),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(out),
        mock.patch("sys.stdin", io.StringIO(case.answers)),
    ):
        try:
            result = main(argv)
        except SystemExit as e:
            result = e.code
        except Exception as e:  # noqa: BLE001 (the case may expect a crash)
            result = e
    return result, strip_ansi(out.getvalue())
