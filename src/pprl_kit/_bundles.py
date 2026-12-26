"""Write every participant's bundle, for ``pprl bundles``.

Once every public key is saved, ``pprl bundles`` writes one bundle for each
participant but the coordinator into the outbox, in the folder named for
them: outbox/site_a/site_a.bundle.pprl, outbox/link/link.bundle.pprl,
outbox/merge/merge.bundle.pprl, outbox/recipient/recipient.bundle.pprl and so
on. A coordinator who is also a site's participant gets no invitation:
``pprl invite`` makes the site's key pair in this workspace, where its public
key file stays, and ``pprl bundles`` writes their bundle there too, as
site_a.bundle.pprl.

A bundle has a part for each of its participant's roles, which holds that
role's settings and the keys it needs. ``pprl bundles`` makes one new secret,
and puts it in each site's part, with both agents' public keys; it keeps no
copy. The link agent's part holds each site's public key, the merge agent's
the recipient's public key, and the recipient's the merge agent's public
signing key. In a linkage report project, a site's part holds the link
agent's public key alone beside the secret, and the link agent's holds no
key, since nothing is locked for a site. Each part is locked to its role's
public key, so a bundle sent to the wrong person cannot be opened, and the
bundle is signed with the coordinator's signing key, so nobody else can make
one.

The project's id is the workspace's. The bundle set is a new id on each
run, and each run makes a new secret. The keys belong to no bundle set, so
the coordinator can write a new set of bundles without new keys. The
release is the installed pprl's.
"""

import secrets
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

    from ._messages import Message
    from ._pprl_file import PprlFile
    from ._workspace import Marker

# If hashes leak, the secret is the only thing that stops someone from hashing
# guessed values and comparing. It is 32 random bytes, written in hexadecimal.
SECRET_LENGTH = 64


def new_secret() -> str:
    """Make a new random secret to hash with.

    >>> len(new_secret()) == SECRET_LENGTH
    True
    """
    return secrets.token_hex(SECRET_LENGTH // 2)  # pragma: no mutate, 32 by default


def _refuse_existing(
    ctx: ValidationContext,
    folder: Path,
    paths: dict[str, str],
    messages: tuple[Message, Message],
) -> None:
    """Report each of ``paths``, by owner, that already exists in ``folder``.

    ``messages`` are the problem's label, which names the owner, and its text.
    """
    label, message = messages
    for owner, path in paths.items():
        if (folder / path).exists():
            ctx.fail(label(who=owner), message(name=path))


def _signing_file(
    ctx: ValidationContext, folder: Path, project: str
) -> PprlFile | None:
    """Read the coordinator's private key file, which signs the bundles.

    It is in the coordinator's workspace ``folder``, and must belong to the
    project with id ``project``. Return None if it cannot be used; ``ctx``
    records the problem.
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
    """Read the public key of every role of ``people`` that a bundle has a part for.

    Each participant's public key file is saved in the coordinator's
    workspace ``folder``, named for them, and must belong to the project
    with id ``project``, and to their site if they hold one. Each role's key
    is taken from it (see _locking.role_key). Return each key that can be
    read and locked to, as a file of its own, by its role's owner: the site,
    or else the role. ``ctx`` records each problem.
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


def _key_members(
    output: str, sites: list[str], found: dict[str, PprlFile]
) -> dict[str, tuple[dict, list[PprlFile]]]:
    """Make the ``key`` member of each opened bundle, by owner.

    Each holds what _coordinator_files.key_members says.

    ``found`` holds every role's public key, by owner. Give each of
    ``sites`` one new secret, with the public key of each agent of a
    project with ``output`` beside it. In a merged dataset project, give the
    link agent each site's public key, the merge agent the recipient's
    public key, and the recipient the merge agent's public signing key. In
    a linkage report project, the link agent gets no key, since nothing is
    locked for a site. Return each member with the public key files it is
    made from, besides its owner's.
    """
    held = [role for role in AGENTS if role in output_roles(output)]
    agents = {str(role): _locking.public_key(found[role]) for role in held}
    of_agents = [found[role] for role in held]
    secret = new_secret()
    members = {site: ({"secret": secret, **agents}, of_agents) for site in sites}
    if output != MERGED_DATASET:
        members[Role.LINK] = {}, []
        return members
    members[Role.LINK] = (
        {site: _locking.public_key(found[site]) for site in sites},
        [found[site] for site in sites],
    )
    recipient, merge = found[Role.RECIPIENT], found[Role.MERGE]
    members[Role.MERGE] = {"public": _locking.public_key(recipient)}, [recipient]
    members[Role.RECIPIENT] = {"signing": _locking.signing_key(merge)}, [merge]
    return members


def bundle_path(person: Person) -> str:
    """Return where ``person``'s bundle goes in the coordinator's workspace.

    It goes to the outbox folder for them, or for the coordinator's own, to
    the workspace itself.

    >>> bundle_path(Person("Ana Example", "ana@example.org", site="site_a"))
    'outbox/site_a/site_a.bundle.pprl'
    >>> jo = Person("Jo Example", "jo@example.org", (Role.COORDINATOR,), "site_a")
    >>> bundle_path(jo)
    'site_a.bundle.pprl'
    """
    name = bundle_name(person.owner)
    return name if Role.COORDINATOR in person.held else outbox(person.owner, name)


def write_bundles(marker: Marker, folder: Path) -> int:
    """Run ``pprl bundles``: write every participant's bundle.

    Read project.yml in the workspace ``folder``, whose marker is
    ``marker``, unchanged since pprl invite (see ``fixed_project``). Check
    the coordinator's signing key there, and the public key of every role
    saved there. Then write the bundles for the workspace's project, one for
    each participant who holds a role but the coordinator's, with a part for
    each such role. Each goes to the outbox, but the coordinator's own, if
    they are also a site's participant, which stays in the workspace (see
    ``bundle_path``). Each bundle is signed, and each part locked to its role's public
    key, with one new secret in each site's. The secret is kept nowhere
    else, so each run makes a different secret. Return the exit code.
    """
    project = fixed_project(marker)
    if isinstance(project, int):
        return project

    ctx = ValidationContext()
    people = read_people(project)
    sites = project["sites"]
    paths = {person.owner: bundle_path(person) for person in bundled(people)}
    _refuse_existing(ctx, folder, paths, (Label.BUNDLE, msg.BUNDLE_EXISTS))
    found = _public_keys(ctx, people, folder, marker.project)
    signing_file = _signing_file(ctx, folder, marker.project)
    if ctx.conclude():
        return 1

    # This is None only after a failure, which conclude has reported.
    signing_file = present(signing_file)
    bundles = bundle_contents(project, sites, marker.project)
    keys = _key_members(project["output"], sites, found)
    add_work(len(paths))
    with for_writing_together(*(folder / path for path in paths.values())):
        for person in bundled(people):
            owners = [owner_name(role, person.site) for role in bundled_roles(person)]
            _coordinator_files.write(
                folder / paths[person.owner],
                [
                    _coordinator_files.Part(bundles[o], keys[o][0], found[o])
                    for o in owners
                ],
                signing_file=signing_file,
                inputs=[key for o in owners for key in keys[o][1]],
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
