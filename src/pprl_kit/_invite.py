"""Run ``pprl invite``: start a project from project.yml.

pprl invite makes the coordinator's workspace, with an invitation and a guide
for each participant. Either every file is made, or none.

- It refuses a folder that is already a workspace, because a project's settings
  are fixed once it begins.
- If a combination of roles adds a risk, the coordinator must accept the risk
  by typing "yes". No setting turns this prompt off.
- If the coordinator is also a site's participant, it makes the site's keys in
  the coordinator's workspace. That site gets no invitation.
"""

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from . import _coordinator_files, _encoding, _locking, _wording, _workspace
from . import _messages as msg
from ._checks import ValidationContext
from ._coordinator_files import invitation_name
from ._files import FILES
from ._guides import guide_path, guides
from ._io import (
    OutsideWorkspaceError,
    display_name,
    for_writing,
    for_writing_together,
    workspace,
)
from ._log import fact, held, log_held
from ._messages import Label
from ._people import Person, holder, invited, risks
from ._pprl_file import file_name
from ._progress import add_work, advance, finish_progress
from ._project import check_project, export_checks, load_project
from ._runs import in_workspace
from ._shared import (
    OUTBOX,
    RELEASE,
    Role,
    now,
    outbox,
    present,
)
from ._typst import pdf
from ._ui import ask, fail, info_block, note_user, ok_user, warn_user

if TYPE_CHECKING:
    from pathlib import Path

    from ._workspace import Marker

# The coordinator's signing key, whose public half is in each invitation.
_KEY = file_name("private_key", Role.COORDINATOR)


@dataclass(frozen=True)
class _Accepted:
    """The risks that the coordinator accepted.

    ``shown`` is what the prompts showed, to put in the log. ``roles`` gives the
    roles of each combination.
    """

    shown: tuple[str, ...]
    roles: tuple[tuple[str, ...], ...]


def start(command_line: str) -> int:
    """Run ``pprl invite`` in the current folder, and return the exit code."""
    folder = workspace()
    if _workspace.is_workspace(folder):
        return fail(msg.INVITE_IN_WORKSPACE())
    loaded = load_project()
    if isinstance(loaded, int):
        return loaded
    project, settings = loaded
    people = _checked(project, folder)
    if people is None:
        return 1
    accepted = _accept_risks(people)
    if accepted is None:
        return fail(msg.INVITE_RISK_DECLINED())
    try:
        _write(project, settings, people, folder)
    except (FileExistsError, OutsideWorkspaceError) as e:
        # A file appeared after the check, or the outbox leads out of the folder.
        return fail(str(e))

    def started(_marker: Marker, _: dict | None) -> int:
        log_held(accepted.shown)
        if accepted.roles:
            fact("accepted", [list(roles) for roles in accepted.roles])
        finish_progress()
        ok_user(msg.INVITE_STARTED(project=project["name"]))
        info_block(_made(people))
        length, share = _encoding.after_folding(project["hashing"])
        note_user(
            msg.INVITE_HASHES(
                length=_wording.supplied(f"{length:,}"),
                share=_wording.supplied(f"{share:.0%}"),
            )
        )
        return 0

    return in_workspace(command_line, started, "invite", needs_bundle=False)


def _accept_risks(people: list[Person]) -> _Accepted | None:
    """Explain each risk of ``people``'s combinations, and ask to accept it.

    Return None as soon as one is not accepted, or if nobody can answer.
    """
    found = risks(people)
    with held() as shown:
        for _person, risk in found:
            warn_user(risk)
            answer = ask(msg.INVITE_RISK_PROMPT, answers=(msg.INVITE_RISK_YES,))
            if answer is None or answer.lower() != msg.INVITE_RISK_YES:
                return None
    return _Accepted(
        tuple(shown), tuple(tuple(str(r) for r in p.held) for p, _ in found)
    )


class _SiteKeys(NamedTuple):
    """The names of the key files of the coordinator's own site."""

    private: str
    public: str


def _site_keys(coordinator: Person) -> _SiteKeys | None:
    """Name the key files of the coordinator's site, or return None without one.

    >>> jo = Person("Jo Example", "jo@example.org", (Role.COORDINATOR,), "site_a")
    >>> _site_keys(jo)
    _SiteKeys(private='site_a.private_key.pprl', public='site_a.public_key.pprl')
    """
    site = coordinator.site
    if site is None:
        return None
    return _SiteKeys(
        private=FILES["private_key"].named(site),
        public=FILES["public_key"].written(site, coordinator.held),
    )


def _log(coordinator: Person) -> str:
    """Return the name of the log in the coordinator's workspace."""
    return f"{coordinator.owner}.log"


def _invitation_path(person: Person) -> str:
    """Return where ``person``'s invitation goes."""
    return outbox(person.owner, invitation_name(person.owner))


def _checked(project: dict, folder: Path) -> list[Person] | None:
    """Check every setting, and that no file to make exists in ``folder``.

    Return the project's people. If a check fails, show every problem, then
    return None.
    """
    ctx = ValidationContext()
    people = check_project(ctx, project)
    paths = [folder / _KEY]
    if people is not None:
        coordinator = holder(people, Role.COORDINATOR)
        paths += [folder / name for name in _site_keys(coordinator) or ()]
        paths.append(folder / _log(coordinator))
        paths += [folder / _invitation_path(person) for person in invited(people)]
        paths += [folder / guide_path(person) for person in people]
    for path in paths:
        if path.exists():
            ctx.fail(Label.OUTPUT_FILE, msg.OUTPUT_EXISTS(name=display_name(path)))
    if ctx.conclude():
        return None
    return present(people)


def _write(project: dict, settings: str, people: list[Person], folder: Path) -> None:
    """Make the coordinator's workspace in ``folder``, for a new project.

    ``settings`` is the fingerprint of project.yml. Raise FileExistsError if a
    file appeared after the check, or OutsideWorkspaceError if the outbox leads
    out of the folder.
    """
    project_id = str(uuid.uuid4())
    generated = now()
    pages = {
        folder / name: source
        for name, source in guides(project, RELEASE, generated).items()
    }
    invitations = {
        folder / _invitation_path(person): person for person in invited(people)
    }
    checks = export_checks(project)
    coordinator = holder(people, Role.COORDINATOR)
    site_keys = _site_keys(coordinator)
    made = [
        folder / _KEY,
        *(folder / name for name in site_keys or ()),
        *invitations,
        *pages,
        folder / _workspace.MARKER_NAME,
    ]
    add_work(len(made))
    with for_writing_together(*made):
        signing = _locking.write_signing_key(
            folder / _KEY,
            {"project": project_id, "bundle_set": None, "site": None},
        )
        advance()
        if site_keys:
            _locking.write_key_pairs(
                {Role.SITE: folder / site_keys.private},
                folder / site_keys.public,
                {
                    "project": project_id,
                    "bundle_set": None,
                    "site": coordinator.site,
                },
                coordinator=signing,
            )
            advance(len(site_keys))
        for path, person in invitations.items():
            _coordinator_files.write_invitation(
                path,
                {
                    "project": {
                        "id": project_id,
                        "name": project["name"],
                        "output": project["output"],
                    },
                    "roles": person.held,
                    "site": person.site,
                    "signing": signing,
                    **(checks if person.site else {}),
                },
            )
            advance()
        for path, source in pages.items():
            with for_writing(path, binary=True) as handle:
                handle.write(pdf(source, generated))
            advance()
        _workspace.create(
            folder,
            project=project_id,
            roles=coordinator.held,
            site=coordinator.site,
            settings=settings,
        )
        advance()


def _made(people: list[Person]) -> list[tuple[str, str]]:
    """Return the name of each file that was made, with a line that describes it."""
    created = msg.INIT_STATUS["created"]()
    coordinator = holder(people, Role.COORDINATOR)

    def line(what: str) -> str:
        return msg.INIT_FILE(status=created, what=what)

    made = [(_KEY, line(msg.INVITE_WHAT["key"]))]
    if site_keys := _site_keys(coordinator):
        private = msg.INIT_ROLE_KEY(who=msg.owner(Role.SITE, coordinator.site))
        made += [
            (site_keys.private, line(private)),
            (site_keys.public, line(msg.INVITE_SITE_PUBLIC_KEY)),
        ]
    return [
        *made,
        (guide_path(coordinator), line(msg.INVITE_WHAT["guide"])),
        *(
            (
                f"{OUTBOX}/{person.owner}/",
                line(msg.INVITE_SENT(who=msg.holder(person.held, person.site))),
            )
            for person in invited(people)
        ),
        (_workspace.MARKER_NAME, line(msg.INIT_WHAT["marker"])),
        (_log(coordinator), line(msg.INIT_WHAT["log"])),
    ]
