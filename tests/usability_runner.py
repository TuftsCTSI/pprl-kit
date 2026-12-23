"""Run the usability cases: one input given to one command, through the CLI.

A Case says what the user did, and what pprl does with it: whether it
accepts the input, and what it shows. ``run_case`` runs one in a fresh
workspace for its command's role, with a copy of the inputs that
``build_inputs`` makes. ``uv run python -m tests.playground try`` runs a case
by hand in the playground, and ``errors`` runs every rejected one.
"""

import contextlib
import io
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, overload
from unittest import mock

from pprl_kit import _bundle, _link, _merge, _pprl_file
from pprl_kit._encoding import hash_from_text, hash_text
from pprl_kit._io import read_csv_frame, write_csv_frame, write_text
from pprl_kit._pprl_file import file_name
from pprl_kit._shared import Member
from pprl_kit._workspace import read as read_workspace
from pprl_kit.cli import main
from tests.helpers import (
    HASHING,
    MERGE_TABLES,
    PROJECT_SETTINGS,
    SYNTH_FIELDS,
    SYNTH_ID,
    SYNTH_SECRET,
    as_records,
    call_kwargs,
    cli_in,
    hash_records,
    hash_rows,
    linkage_names,
    linkage_rows,
    locked_copy,
    make_workspace,
    merge_key,
    packed_tables,
    provenance,
    recipient_key_pair,
    records_name,
    reheader,
    run_scenario,
    save_public_keys,
    strip_ansi,
    two_site_scenario,
    write_again,
    write_agent_key_pair,
    write_bundle,
    write_bundle_file,
    write_locked_hashes,
    write_locked_linkage,
    write_locked_tables,
    write_packed,
    write_prepared,
    write_records,
    write_yaml,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from pprl_kit._wording import Message
    from tests.helpers import Said

# The commands that the cases run: pprl on its own, and each command that
# takes input from its user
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
# The commands whose settings come from the workspace's bundle
BUNDLED = ("hash", "pack", "unpack", "link", "merge", "inspect")

# The recipient's private key, which unlocks the merged dataset file in the
# inputs (see build_inputs). The recipient's workspace has a key pair of its
# own, which this replaces for unpack.
RECIPIENT_KEY = "recipient_key.pprl"
# What the name of each hash file in the inputs starts with once it is locked
# to the link agent's public key, as pprl hash locks it (see build_inputs).
LOCKED = "locked_"

# The role whose workspace each pprl command runs in. Also the inputs it reads
# there, by their fixed names, copied from the inputs (see build_inputs), and
# the inputs left out because the command would write them.
ROLES = {
    "link": "link",
    "merge": "merge",
    "unpack": "recipient",
    "invite": "coordinator",
    "bundles": "coordinator",
}
FIXED_INPUTS = {
    "hash": {"patients.csv": "patients_a.csv"},
    # The hash file as the site keeps it once sent, which its linkage file
    # was linked from.
    "pack": {"outbox/link/site_a.hashes.pprl": file_name("hashes", "site_a")},
    # The private key that the merged dataset file is locked to.
    "unpack": {file_name("private_key", "recipient"): RECIPIENT_KEY},
    # The hash files as pprl hash writes them, locked to the link agent.
    "link": {
        file_name("hashes", site): f"{LOCKED}{file_name('hashes', site)}"
        for site in ("site_a", "site_b")
    },
}
LEFT_OUT: dict[str, tuple[str, ...]] = {}


# The commands whose cases run in a folder that is not yet a workspace, as
# the command needs it.
STARTING = ("invite",)


def role_of(command: str) -> str:
    """Return the role of the workspace a command's cases run in."""
    return ROLES.get(command, "site")


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


class _Drop:
    def __repr__(self) -> str:
        return "DROP"


DROP = _Drop()  # In Case.config or Case.files: remove this key or file


@dataclass(frozen=True)
class Case:
    """One input given to one command, and what pprl does with it.

    The command runs through pprl's command line, in a fresh workspace for
    its role (see ``role_of``), or in a fresh folder for a command that
    makes the workspace (see STARTING). The workspace holds a copy of the inputs
    (see ``build_inputs``), with the ones the command reads under their
    fixed names (see FIXED_INPUTS).

    A pprl command's settings come from the workspace's bundle. The bundle
    holds the role's test settings, updated with
    ``bundle``, unless ``bundle_text`` gives the whole file (DROP means no
    bundle). A command on the project reads a config instead. The config is
    DEFAULT_CONFIGS[command] updated with ``config``, written to the name
    the command reads when given none (see CONFIG_NAMES), unless
    ``config_text`` gives the whole file (DROP means no file).

    ``files`` first writes files in the workspace, or removes them with
    DROP. A file's text can also be bytes, or a function of the workspace's
    path (see ``edited``). "{workspace}" in ``argv`` or in a config value
    stands for the absolute path of the workspace.

    ``answers`` is what the user types, if the command asks; with none, the
    command finds no more input.

    The outcome is ``accepted`` (exit code 0), rejected (exit code 1), or
    ``crashes`` (an uncaught exception of that type). In every case, the
    output (or the exception's message), or else the [INFO] lines that the
    run logged, must contain ``says``. That is a
    text, a Message from the catalog (with any details in its
    placeholders), a Message with the details that ``said`` gives, or a
    tuple of these, which must all be shown.
    """

    command: str
    did: str  # What the user did, in a few words
    says: str | Message | Said | tuple
    config: dict = field(default_factory=dict)
    config_text: str | _Drop | None = None
    bundle: dict = field(default_factory=dict)
    bundle_text: str | bytes | Callable[[Path], str | bytes] | _Drop | None = None
    role: str | None = None  # The workspace's role, if not the command's
    files: dict = field(default_factory=dict)
    argv: tuple | None = None
    answers: str = ""
    accepted: bool = False
    crashes: str | None = None
    creates: str | None = None  # A file that must exist afterward

    @property
    def outcome(self) -> str:
        """Return the case's outcome, as the grid marks it."""
        if self.crashes:
            return f"crashes ({self.crashes})"
        return "accepted" if self.accepted else "rejected"

    @property
    def says_all(self) -> tuple:
        """Return the messages and texts that the output must show."""
        return self.says if isinstance(self.says, tuple) else (self.says,)


# The config file each command reads by default, and its valid contents.
CONFIG_NAMES = dict.fromkeys(("invite", "bundles"), "project.yml")

DEFAULT_CONFIGS = dict.fromkeys(("invite", "bundles"), PROJECT_SETTINGS)


def build_inputs(folder: Path) -> None:
    """Fill ``folder`` with the valid files every case starts from.

    patients_a.csv, patients_b.csv  two sites sharing 8 individuals, as
                                    synth writes them, keyed by person_id
    tables/scores.csv               site_a's table, by person_id
    site_a.prepared.pprl, site_b... each site's table, every row kept, with
                                    person_ids as study_ids, as pprl hash
                                    writes it
    site_a.records.csv, site_b...   each site's patients to hash, keyed by
                                    those study_ids (see write_records)
    site_a.hashes.pprl, site_b...   their hashes, made from the prepared
                                    file
    512.hashes.pprl                 site_b's hashes with 512 bits, not 1024
    other_secret.hashes.pprl        site_b's hashes, made with another secret
    locked_site_a.hashes.pprl, ...  each hash file above, locked to the link
                                    agent's public key, as pprl hash locks it
    site_a.linkage.pprl, site_b...  each site's linkage file, the two sites
                                    linked
    site_a.tables.pprl, site_b...   each site's table as pack writes it,
                                    locked to the merge agent's public key
    merged.pprl                     the merged dataset, as merge writes it
    recipient_key.pprl              the recipient's private key, which
                                    unlocks it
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
            **call_kwargs(folder),
        )
        assert rc == 0, f"Could not hash {output}"
    # Hashes of another length, which pprl itself no longer writes.
    hashes = _pprl_file.read(folder / file_name("hashes", "site_b")).members["hashes"]
    _pprl_file.write(
        folder / "512.hashes.pprl",
        "hashes",
        {
            "hashes": hashes.assign(
                hash=[hash_text(hash_from_text(clk)[:512]) for clk in hashes["hash"]]
            )
        },
        provenance=provenance("site_b"),
    )
    for name in (
        *(file_name("hashes", site) for site in ("site_a", "site_b")),
        "512.hashes.pprl",
        "other_secret.hashes.pprl",
    ):
        locked_copy(folder / name, folder / f"{LOCKED}{name}")
    rc = _link.link(
        hashes=[file_name("hashes", site) for site in ("site_a", "site_b")],
        threshold=0.95,
        outputs=linkage_names(),
        sites=["site_a", "site_b"],
        provenance=provenance(),
        **call_kwargs(folder),
        summary=False,
        delete_hashes=False,
        delete_key=False,
        linkage_files=True,
    )
    assert rc == 0, "Could not link the inputs"
    for site in ("site_a", "site_b"):
        # Each site's linkage file is locked to its site, as pprl link locks it.
        path = folder / file_name("linkage", site)
        plain = _pprl_file.read(path)
        path.unlink()
        write_locked_linkage(
            path,
            plain.members[Member.LINKAGE],
            provenance=provenance(site),
            inputs=plain.header["inputs"],
        )
    for site, rows in scored.items():
        write_packed(
            folder / file_name("tables", site),
            {"scores": rows},
            _pprl_file.read(folder / file_name("linkage", site)),
        )
    merge_bundle = _bundle.bundle_name("merge")
    write_bundle_file(
        folder / merge_bundle, "merge", merge_key(recipient_key_pair(staging / "keys"))
    )
    # The merge agent's private key unlocks the tables files for this merge
    # only. The merge workspace has the same key pair of its own.
    merge_private = file_name("private_key", "merge")
    write_agent_key_pair(staging / "merge", "merge")
    shutil.copy(staging / "merge" / merge_private, folder / merge_private)
    rc = _merge.merge(
        sites=["site_a", "site_b"],
        id_column=SYNTH_ID,
        tables=MERGE_TABLES,
        bundle=merge_bundle,
        output=file_name("merged"),
        private_key=merge_private,
        provenance=provenance(),
        **call_kwargs(folder),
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
    """Make file text from the workspace's CSV file ``name``, changed.

    The file is read as a DataFrame and passed through ``change``.
    """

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
    """Make file bytes by rewriting the workspace's pprl file ``name`` with changes.

    Its ``member`` (by default its only CSV member) is passed through
    ``change``. A tables file's tables, a linkage file's rows and a hash
    file's hashes are locked, so they are unlocked, changed and locked
    again, as pprl pack, pprl link and pprl hash lock them. ``header`` replaces
    any of the header's project, set, site, kind or build. Only a
    deliberate edit could produce such a file.
    """

    def data(folder: Path) -> bytes:
        path = Path(folder) / name
        original = _pprl_file.read(path, check_build=False)
        staged = Path(folder) / ".repacked.pprl"
        kept = ("kind", "project", "bundle_set", "site", "inputs")
        written = {k: original.header[k] for k in kept} | header
        if change is not None and original.header["kind"] == "tables":
            tables = packed_tables(path)
            key = member or next(iter(tables))
            tables[key] = change(tables[key])
            write_locked_tables(
                staged, tables, provenance=written, inputs=original.header["inputs"]
            )
            result = staged.read_bytes()
            staged.unlink()
            return result
        if original.header["kind"] == "linkage":
            rows = linkage_rows(original)
            write_locked_linkage(
                staged,
                rows if change is None else change(rows),
                provenance=written,
                inputs=original.header["inputs"],
            )
            result = staged.read_bytes()
            staged.unlink()
            return result
        if original.locked and written["kind"] == "hashes":
            rows = hash_rows(original)
            write_locked_hashes(
                staged,
                rows if change is None else change(rows),
                provenance=written,
                inputs=original.header["inputs"],
            )
            reheader(staged, _pprl_file.read_header(staged) | header)
            result = staged.read_bytes()
            staged.unlink()
            return result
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
    """Return ``value`` with "{workspace}" in its strings replaced by the path."""
    if isinstance(value, str):
        return value.replace("{workspace}", str(folder))
    if isinstance(value, list):
        return [_fill(v, folder) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, folder) for k, v in value.items()}
    return value


def prepare_case(case: Case, inputs: Path, folder: Path) -> list[str]:
    """Make the workspace ``folder`` for ``case``, and return the command line to run.

    For a command that makes the workspace itself (see STARTING), the folder
    is not yet one. It gets a copy of ``inputs``, with the command's inputs
    under their fixed names, its bundle or config, and the case's files. The
    command line leaves out the program's name.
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
        return [case.command]  # The command reads its default config file.
    return _fill(list(case.argv), folder)


def _copy_inputs(case: Case, inputs: Path, folder: Path) -> None:
    """Copy ``inputs`` to ``folder``, with the command's inputs under fixed names.

    Inputs that the case leaves out are not copied.
    """
    shutil.copytree(inputs, folder, dirs_exist_ok=True)
    for name, source in FIXED_INPUTS.get(case.command, {}).items():
        if name != source:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(folder / source, folder / name)
    for name in LEFT_OUT.get(case.command, ()):
        path = folder / name
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def _write_case_bundle(case: Case, folder: Path) -> None:
    """Write the bundle for ``case``, then replace or drop it as the case says."""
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
    """Write or drop each of the case's own files."""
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
    """Write the config file that the command reads, as the case gives it."""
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
    """Run ``case`` in a workspace at ``folder``/workspace holding a copy of ``inputs``.

    Return (exit code or exception, everything printed).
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
