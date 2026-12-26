"""Try pprl by hand, in a workspace, as a user would (see --help).

    uv run python -m tests.playground list                every usability case
    uv run python -m tests.playground try hash/12         set up one case, then run it
    uv run python -m tests.playground errors              every error message, in turn
    uv run python -m tests.playground errors hash         ... of one command
    uv run python -m tests.playground demo --size medium  every step, start to finish
    uv run python -m tests.playground demo --messy        ... correcting messy exports
    uv run python -m tests.playground reset               empty the playground

Each command really runs pprl, in your terminal, so you see what a user sees:
progress bars, colors, and the messages for every problem.

The playground lives in build/playground/. It holds one workspace for each
participant (coordinator, site_a, site_b, link, merge and recipient), all in
one project.
The playground deletes that folder only if it made the folder itself, so it
never deletes anything else.
"""

import argparse
import os
import random
import shutil
import signal
import sys
from pathlib import Path

from pprl_kit import _workspace
from pprl_kit._io import read_csv_frame, write_text
from pprl_kit._log import silenced
from pprl_kit._shared import OUTBOX
from tests import project_flow as steps
from tests.commands import run_text
from tests.helpers.paths import SOURCE_ROOT
from tests.helpers.project import PROJECT_SETTINGS
from tests.helpers.workspaces import TOOLS
from tests.project_flow import Flow
from tests.usability_cases import CASES
from tests.usability_runner import COMMANDS, Case, build_inputs, prepare_case, role_of

PLAYGROUND = SOURCE_ROOT / "build" / "playground"
OURS = PLAYGROUND / ".playground"  # Marks the folder as made by the playground
# The project that the playground's workspaces belong to.
PROJECT = "00000000-0000-4000-8000-00000000abcd"
INPUTS = SOURCE_ROOT / "tests" / "tmp" / "playground-inputs"
# pprl's exit codes
DONE = 0
REFUSED = 1
INTERRUPTED = 130  # Stopped with Ctrl+C

# Individuals per demo size: (at both sites, at only one site, for each site).
SIZES = {
    "small": (800, 200),  # 1,000 records per site: every step is instant
    "medium": (20_000, 5_000),  # 25,000: synth takes about 30 seconds
    "large": (100_000, 25_000),  # 125,000: synth a few minutes, link about a minute
}


# ---------------------------------------------------------------------------
# The playground's workspaces
# ---------------------------------------------------------------------------


def _shown(folder: Path) -> str:
    return folder.relative_to(SOURCE_ROOT).as_posix()


def _ours(folder: Path) -> bool:
    """Tell whether the playground made this workspace."""
    try:
        return _workspace.read(folder).project == PROJECT
    except _workspace.WorkspaceError:
        return False


def reset() -> None:
    """Empty the playground.

    The demo creates each role's workspace with pprl init, as people will. A
    usability case creates the workspace it runs in (see _run_case).
    """
    if PLAYGROUND.exists() and not (OURS.exists() or _ours(PLAYGROUND)):
        sys.exit(
            f"{_shown(PLAYGROUND)}/ was not made by the playground. Move it "
            "somewhere else first: the playground deletes that folder."
        )
    shutil.rmtree(PLAYGROUND, ignore_errors=True)
    PLAYGROUND.mkdir(parents=True)
    write_text(OURS, "This folder is the playground's: see tests/playground.py\n")


def _run(
    folder: Path, *argv: str, answers: str | None = None, expected: int | None = None
) -> str:
    """Run pprl with ``argv`` in ``folder``, as a user would.

    Type ``answers`` if pprl asks. If pprl's exit code isn't the ``expected``
    one, stop the playground, once pprl has said why; None allows any. Return
    the command as shown.
    """
    if argv and argv[0] in TOOLS:
        return _run_tool(folder, *argv, expected=expected)
    pprl = shutil.which("pprl", path=str(Path(sys.executable).parent))
    if pprl is None:  # Never: it is installed next to this Python, with the project.
        raise AssertionError
    shown = (str(a).replace(str(folder), ".") for a in argv)
    typed = " ".join(["uv run pprl", *shown])
    _start([pprl, *map(str, argv)], folder, typed, answers=answers, expected=expected)
    return typed


def _run_tool(folder: Path, tool: str, *argv: str, expected: int | None) -> str:
    """Run a developer tool on a file in ``folder``, from the clone (see _run)."""
    files = [Path(os.path.relpath(folder / a, SOURCE_ROOT)).as_posix() for a in argv]
    typed = " ".join(["make", tool, *(f"FILE={file}" for file in files)])
    command = [sys.executable, "-m", f"tools.{tool}", *files]
    _start(command, SOURCE_ROOT, typed, expected=expected)
    return typed


def _start(
    command: list[str],
    folder: Path,
    typed: str,
    *,
    answers: str | None = None,
    expected: int | None,
) -> None:
    """Run ``command`` in ``folder``, shown as ``typed`` (see _run)."""
    print(f"\n\033[1m{_shown(folder)}$ {typed}\033[0m", flush=True)
    # Leave Ctrl+C to pprl while it runs, as a shell does: pprl reports it, and
    # then the playground stops. Install a handler that does nothing, rather
    # than ignoring the signal, because pprl would inherit an ignored signal.
    previous = signal.signal(signal.SIGINT, lambda _signum, _frame: None)
    try:
        result = run_text(
            command,
            cwd=folder,
            input=answers,
        )
    finally:
        signal.signal(signal.SIGINT, previous)
    if result.returncode in (INTERRUPTED, -signal.SIGINT):  # Stopped either way
        sys.exit(INTERRUPTED)
    if expected is not None and result.returncode != expected:
        sys.exit(
            f"\nThe playground stopped: {typed} ended with exit code "
            f"{result.returncode}, not {expected}."
        )


# ---------------------------------------------------------------------------
# Usability cases
# ---------------------------------------------------------------------------


def _case_ids() -> dict[str, Case]:
    """Map each case id to its command and its position among that command's cases."""
    ids, counts = {}, {}
    for case in CASES:
        counts[case.command] = counts.get(case.command, 0) + 1
        ids[f"{case.command}/{counts[case.command]}"] = case
    return ids


def list_cases(command: str | None = None) -> None:
    """List the usability cases, only for ``command`` if given."""
    for case_id, case in _case_ids().items():
        if command in (None, case.command):
            print(f"{case_id:<14} {case.outcome:<10} {case.did}")


def _build_inputs() -> None:
    """Build the files that the cases start from.

    They are built for each run of the playground, because pprl refuses files
    that another build made.
    """
    shutil.rmtree(INPUTS, ignore_errors=True)
    with silenced():
        build_inputs(INPUTS)


def _run_case(case: Case, answers: str | None = None) -> tuple[Path, str]:
    """Empty the playground, set it up for ``case``, and run the case.

    Type ``answers`` if pprl asks, or leave that to the user if None. Return
    the case's folder, and the command as shown.
    """
    reset()
    role = case.role or role_of(case.command)
    folder = PLAYGROUND / ("site_a" if role == "site" else role)
    outside_before = {*PLAYGROUND.iterdir(), folder}
    argv = prepare_case(case, INPUTS, folder)
    try:
        shown = _run(folder, *argv, answers=answers)
    finally:
        # Cases about paths outside the workspace put a file next to it.
        for path in set(PLAYGROUND.iterdir()) - outside_before:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    return folder, shown


def try_case(case_id: str) -> None:
    """Set up the playground for one usability case, then run it."""
    cases = _case_ids()
    if case_id not in cases:
        sys.exit(
            f"No case {case_id}. Run `uv run python -m tests.playground list` "
            "to list them."
        )
    case = cases[case_id]
    _build_inputs()
    print(f"\n{case_id}: the user {case.did}.")
    print(f"pprl should say this is {case.outcome}.")
    folder, shown = _run_case(case)
    print(
        f"\n{_shown(folder)}/ holds this case's files: open a terminal there, "
        f"change one, and run {shown} again."
    )


def show_errors(command: str | None = None) -> None:
    """Run every rejected usability case in turn, only for ``command`` if given.

    Each shows its message as the terminal does, under the case's id and what
    the user did. Any question is answered as the case says, so the run never
    waits for the user.
    """
    rejected = {
        case_id: case
        for case_id, case in _case_ids().items()
        if case.outcome == "rejected" and command in (None, case.command)
    }
    _build_inputs()
    for case_id, case in rejected.items():
        print(f"\n== {case_id}: the user {case.did}.")
        _run_case(case, answers=case.answers)
    print(f"\nThat was every rejected case ({len(rejected)}).")


# ---------------------------------------------------------------------------
# The demo: every role, start to finish
# ---------------------------------------------------------------------------


def _messy(path: Path, seed: int, *, windows_text: bool) -> None:
    """Rewrite a patient file to look like a raw export.

    Add values that raw exports often have (spaces, ZIP+4 codes, lowercase
    states, times after dates, US dates, 4-digit ZIP codes, states in full,
    repeated person_ids, rows with no identifying value), which pprl hash
    refuses. With ``windows_text``, save the file as Windows text.
    """
    rng = random.Random(seed)
    df = read_csv_frame(path)
    changes = (
        ("zip", lambda v: f"{v}-{rng.randint(1000, 9999)}"),
        ("zip", lambda v: f" {v} "),
        ("zip", lambda v: v.removeprefix("0")),
        ("state", str.lower),
        ("state", lambda v: "Massachusetts" if v == "MA" else v),
        ("dob", lambda v: f"{v} 00:00:00"),
        ("dob", lambda v: f"{v[5:7]}/{v[8:10]}/{v[:4]}" if v else v),
        ("name", lambda v: v.replace("e", "é", 1)),
    )
    for index in df.index:
        if rng.random() < 0.15:
            column, change = rng.choice(changes)
            df.at[index, column] = change(df.at[index, column])
    for index in rng.sample(list(df.index), max(1, len(df) // 200)):
        df.loc[index, ["name", "city", "state", "zip", "dob"]] = ""
    repeated = rng.sample(list(df.index), max(2, len(df) // 500))
    df.loc[repeated[1:], "person_id"] = df.at[repeated[0], "person_id"]
    text = df.to_csv(index=False, lineterminator="\r\n")
    path.write_bytes(
        text.encode("cp1252", errors="replace") if windows_text else text.encode()
    )


def _scenario(size: str, sites: list[str]) -> dict:
    """Return the test data to make for the demo, of ``size``."""
    shared, only_one = SIZES[size]
    return {
        "seed": f"playground-{size}",
        "sites": sites,
        "outputs": ["patients"],
        "generated_individuals": [
            {"sites": sites, "count": shared},
            *({"sites": [site], "count": only_one} for site in sites),
        ],
        "pii": {
            "name": {"typos": {"rate": 0.05, "max_edits": 1}},
            "address": {"typos": {"rate": 0.05, "max_edits": 1}},
        },
    }


def _demo_run(folder: Path, argv: list[str], answers: str) -> str:
    """Run one step of the demo, and stop the demo if it fails."""
    return _run(folder, *argv, answers=answers or None, expected=DONE)


def _copy(_sender: str, path: Path, receiver: str, save: bool) -> None:  # noqa: FBT001 (as Flow calls it)
    """Send a file to ``receiver``, by copying it to their workspace if they save it."""
    if save:
        shutil.copy(path, PLAYGROUND / receiver)


def _say(text: str) -> None:
    """Show the heading of a step of the demo."""
    print(f"\n== {text}")


def demo(size: str, *, messy: bool, keep: bool = False) -> None:
    """Run a project, with each participant in their own workspace.

    Every step of the project's protocol runs in turn, from pprl invite to
    the coordinator's pprl destroy, with two sites and every role held by a
    different person. With ``keep``, the demo stops before the first
    workspace is destroyed. With ``messy``, each site first hashes a messy
    raw export, which pprl refuses, and then corrects it.

    If a step fails, or pprl accepts a messy export, the demo stops there.
    """
    reset()
    settings = PROJECT_SETTINGS | {"name": f"Playground ({size})"}
    flow = Flow(
        folder=PLAYGROUND,
        settings=settings,
        run=_demo_run,
        transfer=_copy,
        say=_say,
    )
    for step in steps.walk(flow, _scenario(size, flow.sites)):
        if step.name == "export_patients" and messy:
            _demo_messy(flow)
        elif step.name == "link":
            flow.pprl("link", "inspect", f"{OUTBOX}/site_a/site_a.linkage.pprl")
        elif step.name == "end" and keep:
            print(
                f"\nEvery workspace is in {_shown(PLAYGROUND)}/; "
                "`uv run python -m tests.playground reset` empties it."
            )
            return
    print(f"\nThe report and every receipt are in {_shown(PLAYGROUND)}/coordinator/.")


def _demo_messy(flow: Flow) -> None:
    """Have each site hash a messy raw export, which pprl refuses, then correct it."""
    _say("Each site's export is messy at first, so pprl hash refuses it")
    for i, site in enumerate(flow.sites):
        workspace = flow.workspace(flow.site_participant(site))
        patients = workspace / "patients.csv"
        corrected = patients.read_bytes()
        _messy(patients, seed=i, windows_text=site == "site_b")
        _run(workspace, "hash", expected=REFUSED)
        patients.write_bytes(corrected)
        print(f"\n({site} corrects its export, to hash it again.)")


def main(argv: list[str] | None = None) -> None:
    """Run the playground's command line."""
    parser = argparse.ArgumentParser(prog="python -m tests.playground")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list the usability cases")
    showing = commands.add_parser("errors", help="run every rejected usability case")
    for command in (listing, showing):
        command.add_argument(
            "pprl_command",
            nargs="?",
            choices=COMMANDS,
            help="only this command's cases",
        )
    trying = commands.add_parser("try", help="set up one usability case and run it")
    trying.add_argument("case", help="a case id from list, such as hash/12")
    demoing = commands.add_parser("demo", help="run every role on demo data")
    demoing.add_argument("--size", choices=SIZES, default="small")
    demoing.add_argument(
        "--messy", action="store_true", help="have each site correct a messy export"
    )
    demoing.add_argument("--keep", action="store_true", help="keep the workspaces")
    commands.add_parser("reset", help="empty the playground's workspaces")
    args = parser.parse_args(argv)
    if args.command == "list":
        list_cases(args.pprl_command)
    elif args.command == "errors":
        show_errors(args.pprl_command)
    elif args.command == "try":
        try_case(args.case)
    elif args.command == "demo":
        demo(args.size, messy=args.messy, keep=args.keep)
    else:
        reset()


if __name__ == "__main__":
    # Importing pprl installs a handler that stops pprl quietly on Ctrl+C
    # while it starts. The playground handles Ctrl+C itself instead.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:  # Pressed between pprl's runs
        print("\nThe playground was stopped (Ctrl+C).", file=sys.stderr)
        sys.exit(INTERRUPTED)
