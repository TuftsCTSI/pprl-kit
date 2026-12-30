"""Run a whole project, step by step, as its protocol gives the steps.

Each participant works in their own workspace, in one project folder. The caller decides
how pprl runs and how files move between participants, and can check anything between
the steps.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from pprl_kit._files import FILES, SITE
from pprl_kit._io import read_csv_frame, write_csv_frame
from pprl_kit._people import project_roles, read_people, risks
from pprl_kit._pprl_file import file_name
from pprl_kit._process import MERGED_DATASET, Protocol, Step, protocol
from pprl_kit._shared import OUTBOX, PROJECT_FILE
from tests.commands import DESTROY_YES, RISK_YES
from tests.helpers.project import write_yaml

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import pandas as pd

# A prefix that a caller can give to the sites' own person_ids. It makes them easy to
# find where they must not be: a study_id is a number, and a hyphen never appears in a
# hash (base64), a name or a setting.
SITE_ID = "local-"
# These folders are beside the workspaces. synth writes the test data in the first. The
# second stands for the recipient's approved storage.
TEST_DATA = "test_data"
STORAGE = "storage"


def _say_nothing(_text: str) -> None:
    """Show no headings."""


@dataclass
class Flow:
    """A project in progress, and how its participants run pprl and move files.

    - ``settings`` are what the coordinator writes in project.yml.
    - ``run(folder, argv, answers)`` runs pprl, or a developer tool, in ``folder``. It
      types ``answers`` if it is asked, and returns the output.
    - ``transfer(sender, path, receiver, save)`` sends the file at ``path``. With
      ``save``, the receiver saves it in their workspace. Otherwise they only read it,
      as with a guide.
    - ``say(text)`` shows the heading of each step.
    - ``id_prefix`` starts each of the sites' own person_ids.
    """

    folder: Path
    settings: dict
    run: Callable[[Path, list[str], str], str]
    transfer: Callable[[str, Path, str, bool], None]
    say: Callable[[str], None] = _say_nothing
    id_prefix: str = ""

    @cached_property
    def protocol(self) -> Protocol:
        """Return the project's protocol."""
        roles = project_roles(read_people(self.settings))
        return protocol(self.settings["output"], roles)

    @property
    def merging(self) -> bool:
        """Tell whether the project merges the sites' tables."""
        return self.settings["output"] == MERGED_DATASET

    @property
    def sites(self) -> list[str]:
        """Return the sites, in order."""
        return [p.site for p in self.protocol.participants.values() if p.site]

    @property
    def coordinator(self) -> str:
        """Return the coordinator's name in the protocol."""
        return self.protocol.holder("coordinator")

    def site_participant(self, site: str) -> str:
        """Return the name in the protocol of the participant for ``site``."""
        [found] = [
            p for p, held in self.protocol.participants.items() if held.site == site
        ]
        return found

    def workspace(self, participant: str) -> Path:
        """Return the workspace of ``participant``."""
        return self.folder / participant

    def pprl(self, participant: str, *argv: str, answers: str = "") -> str:
        """Run pprl with ``argv`` in the workspace of ``participant``."""
        return self.run(self.workspace(participant), list(argv), answers)

    def send(self, sender: str, receiver: str, path: str, *, save: bool = True) -> None:
        """Send the file at ``path`` in the sender's outbox to ``receiver``."""
        self.workspace(receiver).mkdir(exist_ok=True)
        self.transfer(sender, self.workspace(sender) / OUTBOX / path, receiver, save)


def synth_patients(flow: Flow, site: str) -> Path:
    """Return the patient file that synth made for ``site``."""
    return flow.folder / TEST_DATA / "synth" / site / "patients.csv"


def _patients(flow: Flow, site: str) -> pd.DataFrame:
    """Return the site's patients, with the site's own person_ids."""
    patients = read_csv_frame(synth_patients(flow, site))
    patients["person_id"] = flow.id_prefix + patients["person_id"]
    return patients


def export_tables(flow: Flow, site: str) -> None:
    """Write the site's scores table, with one score for each patient."""
    patients = _patients(flow, site)
    scores = patients[["person_id"]].copy()
    scores["score"] = [str(len(name)) for name in patients["name"]]
    tables = flow.workspace(flow.site_participant(site)) / "tables"
    tables.mkdir()
    write_csv_frame(scores, tables / "scores.csv")


def export_patients(flow: Flow, site: str) -> None:
    """Write the site's patient file."""
    workspace = flow.workspace(flow.site_participant(site))
    write_csv_frame(_patients(flow, site), workspace / "patients.csv")


def _invite(flow: Flow, scenario: dict) -> None:
    """Have the coordinator start the project, and then make the test data.

    The coordinator accepts each risk that pprl asks about.
    """
    workspace = flow.workspace(flow.coordinator)
    workspace.mkdir()
    people = read_people(flow.settings)
    write_yaml(workspace / PROJECT_FILE, flow.settings)
    flow.pprl(flow.coordinator, "invite", answers=RISK_YES * len(risks(people)))
    flow.say("Synthetic test data is made for the sites")
    data = flow.folder / TEST_DATA
    data.mkdir()
    write_yaml(data / "synth.yml", scenario)
    flow.run(data, ["synth", "synth.yml"], "")


def _command(flow: Flow, step: Step, scenario: dict) -> None:
    """Have each participant in ``step`` run its command."""
    if step.name == "invite":
        _invite(flow, scenario)
        return
    argv = step.text.split()[1:]
    answers = DESTROY_YES if argv == ["destroy"] else ""
    for participant in step.people:
        flow.pprl(participant, *argv, answers=answers)


def _action(flow: Flow, step: Step) -> None:
    """Have each participant in ``step`` do what it says, where a test can."""
    for participant in step.people:
        site = flow.protocol.participants[participant].site
        if step.name == "export_tables" and site is not None:
            export_tables(flow, site)
        elif step.name == "export_patients" and site is not None:
            export_patients(flow, site)
        elif step.name == "store":
            storage = flow.folder / STORAGE / participant
            storage.mkdir(parents=True)
            (flow.workspace(participant) / "merged").rename(storage / "merged")


def _sent_file(flow: Flow, step: Step, sender: str, receiver: str) -> str:
    """Return the path in the sender's outbox of the file that ``step`` sends.

    A file for a site is in the site's folder, and has its name. Any other file is in
    the folder of the role it is for, whoever has that role, and has the sender's name
    if it has one.
    """
    if step.file is None:  # Never: this is only for a step that sends a file.
        raise AssertionError(step.name)
    file = FILES[step.file]
    if file.sent_to == SITE:
        site = flow.protocol.participants[receiver].site
        return f"{site}/{file.named(site)}"
    return f"{file.sent_to}/{file.named(sender)}"


def _transfer(flow: Flow, step: Step) -> None:
    """Send what ``step`` carries, from each sender to each receiver."""
    for sender, receiver in step.sends:
        if step.file is not None:
            flow.send(sender, receiver, _sent_file(flow, step, sender, receiver))
        elif step.name == "send_invitations":
            flow.send(
                sender, receiver, f"{receiver}/{file_name('invitation', receiver)}"
            )
            flow.send(sender, receiver, f"{receiver}/{receiver}.guide.pdf", save=False)
        elif step.name == "send_bundles":
            flow.send(sender, receiver, f"{receiver}/{file_name('bundle', receiver)}")
        elif step.name == "send_receipts":
            outbox = flow.workspace(sender) / OUTBOX
            [receipt] = outbox.glob(f"coordinator/{sender}.receipt*.txt")
            flow.send(sender, receiver, receipt.relative_to(outbox).as_posix())
        # Any other transfer is only a message.


def walk(flow: Flow, scenario: dict) -> Iterator[Step]:
    """Run the project's protocol, and yield each step once it is done.

    ``scenario`` is for the test data. The caller may check and change the workspaces
    before the next step.
    """
    for step in flow.protocol.steps:
        flow.say(f"{step.number}. {step.text}: {', '.join(step.people)}")
        if step.kind == "command":
            _command(flow, step, scenario)
        elif step.kind == "action":
            _action(flow, step)
        else:
            _transfer(flow, step)
        yield step
