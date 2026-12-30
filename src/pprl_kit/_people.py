"""Check `people`, project.yml's list of participants, and say who holds what.

Each entry gives a participant's name and email address, with a ``role``, a
``site`` or both. ``role`` may be a list.

A person with more than one role holds a combination. pprl allows only the
combinations in COMBINATIONS, and only with `waive_role_separation: true`. If a
combination adds a risk, the coordinator must also accept it.

People's names and email addresses go into the guides, and nowhere else. A
message names a person by what they hold, or by their place in the list.
"""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _wording
from ._messages import Label
from ._names import SITE, check_names
from ._process import OUTPUTS, output_roles
from ._shared import (
    Role,
    is_text,
    participant_name,
    present,
    repeated,
)
from ._wording import control_character

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._checks import ValidationContext
    from ._wording import Message

# The settings that every entry gives, and those of which it gives at least one.
CONTACT_KEYS = ("name", "email")
HOLDING_KEYS = ("role", "site")
# The roles that `role` can name, in the order that messages list them.
HELD_ROLES = (Role.COORDINATOR, Role.LINK, Role.MERGE, Role.RECIPIENT)
# The roles that one person may hold together, each with the risk that it adds,
# if any.
COMBINATIONS: dict[frozenset[Role], Message | None] = {
    frozenset({Role.MERGE, Role.RECIPIENT}): None,
    frozenset({Role.COORDINATOR, Role.SITE}): msg.RISK_COORDINATOR_SITE,
    frozenset({Role.LINK, Role.MERGE}): msg.RISK_LINK_MERGE,
}
# The merged file's header grows with the square of the number of sites. With the
# most sites and the longest names, it must fit in a pprl file's header.
FEWEST_SITES = 2
MOST_SITES = 50
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
# The most characters in a person's or project's name, and in an email address.
LONGEST_NAME = 100
LONGEST_EMAIL = 200


@dataclass(frozen=True)
class Person:
    """A participant.

    ``roles`` leaves out the site's role, and has the order of HELD_ROLES.
    """

    name: str
    email: str
    roles: tuple[Role, ...] = ()
    site: str | None = None

    @property
    def held(self) -> tuple[Role, ...]:
        """Return every role that the person holds, with the site's, in Role's order."""
        named = {*self.roles, *((Role.SITE,) if self.site else ())}
        return tuple(role for role in Role if role in named)

    @property
    def owner(self) -> str:
        """Return the name that the person's files start with.

        >>> Person("Ana Example", "ana@example.org", site="site_a").owner
        'site_a'
        >>> Person("Max Example", "max@example.org", (Role.MERGE, Role.RECIPIENT)).owner
        'merge'
        """
        return participant_name(self.held, self.site)


def _who(entry: object, number: int) -> str:
    """Name an entry by what it holds, or by its place in the list.

    >>> _who({"role": "link"}, 3), _who({"role": ["merge"], "site": "a"}, 4)
    ('the person with `role: link`', 'the person with `site: a`')
    >>> _who({"name": "Ana Example"}, 2)
    'the person in entry 2'
    """
    if isinstance(entry, dict):
        site, role = entry.get("site"), entry.get("role")
        if is_text(site):
            return msg.PERSON_WITH_SITE(site=site)
        if is_text(role):
            return msg.PERSON_WITH_ROLE(role=role)
    return msg.PERSON_AT(n=number)


def _listed_roles(value: object) -> list:
    """Return an entry's `role` as a list.

    >>> _listed_roles("link"), _listed_roles(["merge", "recipient"])
    (['link'], ['merge', 'recipient'])
    """
    return value if isinstance(value, list) else [value]


def _roles(ctx: ValidationContext, who: str, value: object) -> tuple[Role, ...] | None:
    """Return the roles that an entry's `role` gives."""
    listed = _listed_roles(value)
    roles = [Role(r) for r in listed if isinstance(r, str) and r in HELD_ROLES]
    if not listed or len(roles) < len(listed) or repeated(roles):
        ctx.fail(
            Label.PEOPLE,
            msg.PERSON_ROLE_INVALID(
                who=who,
                allowed=_wording.listed(HELD_ROLES),
                value=_wording.shown(value),
            ),
        )
        return None
    return tuple(role for role in HELD_ROLES if role in roles)


def _check_contact(
    ctx: ValidationContext, who: str, name: object, email: object
) -> None:
    """Check an entry's `name` and `email`.

    Report a control character before any other problem, because it can be the
    reason that an email address is not valid.
    """
    hidden = {
        setting: character
        for setting, value in (("name", name), ("email", email))
        if isinstance(value, str) and (character := control_character(value))
    }
    for setting, character in hidden.items():
        ctx.fail(
            Label.PEOPLE,
            msg.PERSON_CONTACT_CONTROL(
                who=who, setting=setting, character=_wording.written(character, 1)
            ),
        )
    if hidden:
        return
    if not (is_text(name) and isinstance(email, str) and _EMAIL.fullmatch(email)):
        ctx.fail(Label.PEOPLE, msg.PERSON_CONTACT_INVALID(who=who))
    elif len(name) > LONGEST_NAME or len(email) > LONGEST_EMAIL:
        ctx.fail(
            Label.PEOPLE,
            msg.PERSON_CONTACT_TOO_LONG(
                who=who, longest_name=LONGEST_NAME, longest_email=LONGEST_EMAIL
            ),
        )


def _person(ctx: ValidationContext, entry: object, number: int) -> Person | None:
    """Check one entry of `people`, and return the person."""
    who = _who(entry, number)
    if not isinstance(entry, dict):
        value = _wording.supplied(_wording.shown(entry))
        ctx.fail(Label.PEOPLE, msg.PERSON_NOT_BLOCK(who=who, value=value))
        return None
    allowed = (*CONTACT_KEYS, *HOLDING_KEYS)
    found = len(ctx.rows)
    if missing := [key for key in CONTACT_KEYS if key not in entry]:
        ctx.fail(Label.PEOPLE, msg.PERSON_SETTINGS_MISSING(who=who, keys=missing))
    if unknown := sorted(str(key) for key in entry if key not in allowed):
        ctx.fail(
            Label.PEOPLE,
            msg.PERSON_SETTINGS_UNKNOWN(
                who=who,
                keys=[_wording.supplied(key) for key in unknown],
                allowed=_wording.listed(allowed),
            ),
        )
    name, email = entry.get("name"), entry.get("email")
    if not missing:
        _check_contact(ctx, who, name, email)
    if not any(key in entry for key in HOLDING_KEYS):
        ctx.fail(Label.PEOPLE, msg.PERSON_HOLDS_NOTHING(who=who))
    roles = _roles(ctx, who, entry["role"]) if "role" in entry else ()
    if len(ctx.rows) > found or roles is None:
        return None
    return Person(str(name), str(email), roles, entry.get("site"))


def check_sites(ctx: ValidationContext, sites: object) -> list[str] | None:
    """Check `sites`, and return the names of the sites."""
    if not isinstance(sites, list):
        value = _wording.supplied(_wording.shown(sites))
        ctx.fail(Label.SITES, msg.SITES_NOT_LIST(value=value))
        return None
    if not check_names(ctx, Label.SITES, sites, SITE):
        return None
    if len(sites) < FEWEST_SITES:
        ctx.fail(Label.SITES, msg.SITES_TOO_FEW(fewest=FEWEST_SITES, count=len(sites)))
        return None
    if len(sites) > MOST_SITES:
        ctx.fail(Label.SITES, msg.SITES_TOO_MANY(most=MOST_SITES, count=len(sites)))
        return None
    return [str(site) for site in sites]


def _check_holders(
    ctx: ValidationContext, people: list, sites: list[str] | None
) -> bool:
    """Check that each of ``sites`` has one participant, and that no other site has.

    If ``sites`` is None, check only the names of the sites in ``people``. Return
    whether every check passed.
    """
    entries = [
        (n, entry)
        for n, entry in enumerate(people, 1)
        if isinstance(entry, dict) and "site" in entry
    ]
    if not check_names(ctx, Label.PEOPLE, [e["site"] for _, e in entries], SITE):
        return False
    if sites is None:
        return False
    unlisted = [_who(e, n) for n, e in entries if e["site"] not in sites]
    for who in unlisted:
        ctx.fail(Label.PEOPLE, msg.SITE_NOT_LISTED(who=who))
    held = {e["site"] for _, e in entries}
    if missing := [site for site in sites if site not in held]:
        ctx.fail(Label.PEOPLE, msg.SITES_NOT_HELD(sites=_wording.listed(missing)))
    return not (unlisted or missing)


def _check_roles(
    ctx: ValidationContext, people: Sequence[Person], output: object
) -> None:
    """Check that one person holds each role of a project with ``output``.

    If ``output`` is not valid, check only that no role is repeated.
    """
    held = [role for person in people for role in person.roles]
    if output in OUTPUTS:
        roles = output_roles(str(output))
        needed = [role for role in HELD_ROLES if role in roles]
        if missing := [str(role) for role in needed if role not in held]:
            ctx.fail(Label.PEOPLE, msg.ROLE_MISSING(roles=missing))
        if unused := [str(r) for r in HELD_ROLES if r in held and r not in roles]:
            ctx.fail(Label.PEOPLE, msg.ROLE_NOT_IN_OUTPUT(roles=unused, output=output))
    if twice := [str(role) for role in HELD_ROLES if held.count(role) > 1]:
        ctx.fail(Label.PEOPLE, msg.ROLE_REPEATED(roles=twice))


def _who_of(person: Person) -> str:
    """Name a checked person by what they hold."""
    if person.site:
        return msg.PERSON_WITH_SITE(site=person.site)
    return msg.PERSON_WITH_ROLE(role=person.roles[0])


def _roles_of(person: Person) -> str:
    """Name the roles that a checked person holds.

    >>> _roles_of(Person("Ana Example", "ana@example.org", (Role.MERGE,), "site_a"))
    'the roles site and merge'
    """
    return msg.PERSON_ROLES(roles=_wording.listed_and(person.held))


def _check_separation(
    ctx: ValidationContext, people: Sequence[Person], waive: object
) -> None:
    """Check each combination of roles, and `waive_role_separation`.

    ``waive`` must be true if there is a combination, and false if there is none.
    """
    combined = [person for person in people if len(person.held) > 1]
    for person in combined:
        found = {"who": _who_of(person), "roles": _roles_of(person)}
        if frozenset(person.held) not in COMBINATIONS:
            ctx.fail(Label.PEOPLE, msg.ROLES_COMBINED(**found))
        elif waive is False and (risk := _risk(person)) is not None:
            ctx.fail(Label.WAIVE, msg.WAIVE_RISKY(**found, risk=risk))
        elif waive is False:
            ctx.fail(Label.WAIVE, msg.WAIVE_NEEDED(**found))
    if not isinstance(waive, bool):
        ctx.fail(Label.WAIVE, msg.WAIVE_INVALID(value=_wording.shown(waive)))
    elif waive and not combined:
        ctx.fail(Label.WAIVE, msg.WAIVE_UNNEEDED())


def _risk(person: Person) -> str | None:
    """Explain the risk of the combination that ``person`` holds, if any."""
    risk = COMBINATIONS.get(frozenset(person.held))
    return None if risk is None else risk(site=person.site)


def risks(people: Sequence[Person]) -> list[tuple[Person, str]]:
    """List each person whose combination adds a risk, with the risk."""
    return [(person, risk) for person in people if (risk := _risk(person)) is not None]


def check_people(
    ctx: ValidationContext,
    people: object,
    waive: object,
    output: object,
    sites: list[str] | None,
) -> list[Person] | None:
    """Check `people` and `waive_role_separation`, which is ``waive``.

    ``sites`` is None if `sites` is not valid.

    Return the people, in site order, if every entry and the sites are valid.
    The people are returned even if there is a problem with who holds each role.
    """
    if not (isinstance(people, list) and people):
        value = _wording.supplied(_wording.shown(people))
        ctx.fail(Label.PEOPLE, msg.PEOPLE_NOT_LIST(value=value))
        return None
    checked = [_person(ctx, entry, n) for n, entry in enumerate(people, 1)]
    sites_ok = _check_holders(ctx, people, sites)
    if any(person is None for person in checked):
        return None
    found = [person for person in checked if person is not None]
    emails = repeated(person.email.lower() for person in found)
    if emails:
        who = [_who_of(p) for p in found if p.email.lower() in emails]
        ctx.fail(Label.PEOPLE, msg.EMAILS_REPEATED(who=_wording.listed(who)))
    _check_roles(ctx, found, output)
    _check_separation(ctx, found, waive)
    return in_site_order(found, present(sites)) if sites_ok else None


def in_site_order(people: Sequence[Person], sites: Sequence[str]) -> list[Person]:
    """Put the sites' participants in the order of ``sites``.

    Everyone else keeps their place.

    >>> people = [Person("A", "a@b.c", site="y"), Person("B", "b@b.c", site="x")]
    >>> [person.site for person in in_site_order(people, ["x", "y"])]
    ['x', 'y']
    """
    places = {site: place for place, site in enumerate(sites)}
    holders = [person for person in people if person.site]
    ordered = iter(sorted(holders, key=lambda person: places[present(person.site)]))
    return [next(ordered) if person.site else person for person in people]


def sites_of(people: Sequence[Person]) -> list[str]:
    """List the sites of ``people``.

    >>> sites_of([Person("A", "a@b.c", site="site_b"), Person("C", "c@b.c", site="x")])
    ['site_b', 'x']
    """
    return [person.site for person in people if person.site]


def invited(people: Sequence[Person]) -> list[Person]:
    """List everyone but the coordinator, with the sites' participants first."""
    order = list(Role)
    others = [person for person in people if Role.COORDINATOR not in person.held]
    return sorted(others, key=lambda person: order.index(person.held[0]))


def bundled(people: Sequence[Person]) -> list[Person]:
    """List everyone who gets a bundle, with the sites' participants first.

    This is everyone who holds a role other than the coordinator's.
    """
    order = list(Role)
    found = [p for p in people if any(r != Role.COORDINATOR for r in p.held)]
    return sorted(found, key=lambda person: order.index(person.held[0]))


def bundled_roles(person: Person) -> tuple[Role, ...]:
    """Return the roles that ``person``'s bundle has a part for.

    >>> jo = Person("Jo Example", "jo@example.org", (Role.COORDINATOR,), "site_a")
    >>> [str(role) for role in bundled_roles(jo)]
    ['site']
    """
    return tuple(role for role in person.held if role != Role.COORDINATOR)


def holder(people: Sequence[Person], role: str) -> Person:
    """Return the person who holds ``role``, which is not a site's."""
    [found] = [person for person in people if role in person.roles]
    return found


def project_roles(people: Sequence[Person]) -> dict:
    """Return the name of the person who holds each role, and each site.

    The names are those that their files start with.
    """
    roles: dict = {
        str(role): person.owner for person in people for role in person.roles
    }
    return roles | {"sites": {p.site: p.owner for p in people if p.site}}


def read_people(project: dict) -> list[Person]:
    """Return the people of a checked project, in site order."""
    people = [
        Person(
            entry["name"],
            entry["email"],
            tuple(r for r in HELD_ROLES if r in _listed_roles(entry.get("role"))),
            entry.get("site"),
        )
        for entry in project["people"]
    ]
    return in_site_order(people, project["sites"])
