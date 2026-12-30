"""Run ``pprl bundles``: write a bundle for each participant.

A bundle has a part for each role of its participant. The part holds the
settings and the keys that the role needs.

- Each run makes a new secret, puts it in the part of each site, and keeps no
  copy.
- Each part is locked to the public key of its role. So a bundle that is sent
  to the wrong person cannot be opened.
- Each bundle is signed with the coordinator's signing key. So nobody else can
  make a bundle.

Each run also makes a new bundle set. The participants' keys do not belong to
a set, so the coordinator can write bundles again without new keys.

If the coordinator is also a site's participant, their own bundle stays in
their workspace.
"""

import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _coordinator_files, _locking, _wording
from . import _messages as msg
from ._checks import ValidationContext
from ._coordinator_files import bundle_name
from ._inputs import check_pprl_input, checked_key_file
from ._io import display_name, for_writing_together
from ._log import fact
from ._messages import Label
from ._people import Person, bundled, bundled_roles, read_people
from ._pprl_file import PprlFileError, file_name
from ._process import MERGED_DATASET, output_roles
from ._progress import add_work, advance, finish_progress
from ._project import bundle_contents, fixed_project
from ._shared import AGENTS, Role, outbox, owner_name, present
from ._ui import ok_user

if TYPE_CHECKING:
    from pathlib import Path

    from ._pprl_file import PprlFile
    from ._workspace import Marker

# The number of hexadecimal digits in the secret, which is 32 random bytes. If
# hashes leak, only the secret stops someone from hashing guessed values and
# comparing them.
SECRET_LENGTH = 64


def new_secret() -> str:
    """Make a new random secret.

    >>> len(new_secret()) == SECRET_LENGTH
    True
    """
    return secrets.token_hex(SECRET_LENGTH // 2)  # pragma: no mutate, 32 by default


def _refuse_existing(
    ctx: ValidationContext, folder: Path, bundle_paths: dict[str, str]
) -> None:
    """Report each owner's bundle that already exists in ``folder``."""
    for owner, path in bundle_paths.items():
        if (folder / path).exists():
            ctx.fail(Label.BUNDLE(who=owner), msg.BUNDLE_EXISTS(name=path))


def _signing_file(
    ctx: ValidationContext, folder: Path, project: str
) -> PprlFile | None:
    """Read the coordinator's private key file, which signs the bundles.

    It must belong to the project with id ``project``.
    """
    return checked_key_file(
        ctx,
        Label.PRIVATE_KEY,
        file_name("private_key", Role.COORDINATOR),
        folder,
        "private_key",
        check=_locking.check_signer,
        provenance={"project": project},
    )


def _public_keys(
    ctx: ValidationContext, people: list[Person], folder: Path, project: str
) -> dict[str, PprlFile]:
    """Read the public key of each role that has a part in a bundle.

    The participants' public key files are in the coordinator's workspace,
    ``folder``. Each file must belong to the project with id ``project``, and
    to its participant's site, if they have one.

    Return each usable key by its owner, which is the site or else the role.
    """
    found = {}
    for person in bundled(people):
        label = Label.OWNER_KEY(owner=person.owner)
        key_file = check_pprl_input(
            ctx,
            label,
            file_name("public_key", person.owner),
            folder,
            "public_key",
            provenance={"project": project},
            site=person.site,
        )
        if key_file is None:
            continue
        for role in bundled_roles(person):
            with ctx.attempt(label, PprlFileError) as attempt:
                key = _locking.role_key(key_file, role)
                _locking.check_public_key(key)
                if role == Role.MERGE:
                    _locking.signing_key(key)
            if not attempt.failed:
                found[owner_name(role, person.site)] = key
    return found


@dataclass(frozen=True)
class _PartKeys:
    """The keys in one part of a bundle, and the public key files they are from.

    ``made_from`` leaves out the public key file of the part's owner.
    """

    keys: dict
    made_from: list[PprlFile]


def _part_keys(
    output: str, sites: list[str], found: dict[str, PprlFile]
) -> dict[str, _PartKeys]:
    """Return the keys for each part of the bundles, by the part's owner.

    ``found`` holds the public key of each role, by owner. One new secret goes
    to every site.
    """
    held = [role for role in AGENTS if role in output_roles(output)]
    agents = {str(role): _locking.public_key(found[role]) for role in held}
    of_agents = [found[role] for role in held]
    secret = new_secret()
    parts = {site: _PartKeys({"secret": secret, **agents}, of_agents) for site in sites}
    if output != MERGED_DATASET:  # Nothing is locked for a site.
        parts[Role.LINK] = _PartKeys({}, [])
        return parts
    parts[Role.LINK] = _PartKeys(
        {site: _locking.public_key(found[site]) for site in sites},
        [found[site] for site in sites],
    )
    recipient, merge = found[Role.RECIPIENT], found[Role.MERGE]
    parts[Role.MERGE] = _PartKeys(
        {"public": _locking.public_key(recipient)}, [recipient]
    )
    parts[Role.RECIPIENT] = _PartKeys({"signing": _locking.signing_key(merge)}, [merge])
    return parts


def bundle_path(person: Person) -> str:
    """Return where ``person``'s bundle goes in the coordinator's workspace.

    >>> bundle_path(Person("Ana Example", "ana@example.org", site="site_a"))
    'outbox/site_a/site_a.bundle.pprl'
    >>> jo = Person("Jo Example", "jo@example.org", (Role.COORDINATOR,), "site_a")
    >>> bundle_path(jo)
    'site_a.bundle.pprl'
    """
    name = bundle_name(person.owner)
    return name if Role.COORDINATOR in person.held else outbox(person.owner, name)


def write_bundles(marker: Marker, folder: Path) -> int:
    """Write the bundle of each participant, and return the exit code.

    ``marker`` is the marker of the coordinator's workspace, ``folder``.
    project.yml must be unchanged since pprl invite.
    """
    project = fixed_project(marker)
    if isinstance(project, int):
        return project

    ctx = ValidationContext()
    people = read_people(project)
    sites = project["sites"]
    paths = {person.owner: bundle_path(person) for person in bundled(people)}
    _refuse_existing(ctx, folder, paths)
    found = _public_keys(ctx, people, folder, marker.project)
    signing_file = _signing_file(ctx, folder, marker.project)
    if ctx.conclude():
        return 1

    signing_file = present(signing_file)
    bundles = bundle_contents(project, sites, marker.project)
    parts = _part_keys(project["output"], sites, found)
    add_work(len(paths))
    with for_writing_together(*(folder / path for path in paths.values())):
        for person in bundled(people):
            owners = [owner_name(role, person.site) for role in bundled_roles(person)]
            _coordinator_files.write(
                folder / paths[person.owner],
                [
                    _coordinator_files.Part(bundles[o], parts[o].keys, found[o])
                    for o in owners
                ],
                signing_file=signing_file,
                inputs=[key for o in owners for key in parts[o].made_from],
            )
            advance()
    fact("bundle_set", bundles[sites[0]]["bundle_set"])
    finish_progress()
    ok_user(
        msg.WROTE_BUNDLES(
            names=_wording.listed(display_name(folder / p) for p in paths.values())
        )
    )
    return 0
