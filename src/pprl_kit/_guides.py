"""Render the guides that ``pprl invite`` writes from project.yml.

Each participant follows one guide, whatever roles they hold. A guide is a checklist.
Each step has a box to tick, and says only what to do and how to tell that it worked.
The rules for every step come first, in the same words for every role. If a step is an
exception to a rule, it says so.

The text of each step is stored once, and the project's protocol decides which guides
have it. A guide holds nothing from another participant's bundle unless one of its
reader's roles needs it.

If a guide says to send a file, it names the person who receives it. Questions and
problems always go to the coordinator.

The guides are the only files that pprl writes with the names and email addresses in
`people`. Each goes in the outbox folder of its reader, next to their invitation. The
coordinator's own guide is never sent, so it goes in the workspace.
"""

import re
import string
from string import Template
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _wording
from ._commands import ROLE_FILES
from ._coordinator_files import bundle_name, invitation_name
from ._diagram import draw, lane_label
from ._files import FILES, RECEIPTS, REPORT, SITE, receipt_name
from ._io import read_text
from ._people import HELD_ROLES, Person, invited, project_roles, read_people, sites_of
from ._process import LINKAGE_REPORT, MERGED_DATASET, Protocol, output_roles, protocol
from ._project import site_tables
from ._rules import rendered, rendered_requirements
from ._schema import field_types, required_fields
from ._shared import (
    DISTRIBUTION,
    OUTBOX,
    PROJECT_FILE,
    Role,
    guide_name,
    outbox,
    owner_name,
    paired,
)
from ._typst import TEMPLATES, literal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from datetime import datetime

# The steps that every guide begins and ends with. They are not in a project's protocol.
FIRST_STEPS = ("install_uv", "install")
LAST_STEPS = ("uninstall", "remove_uv")
# The text that templates place as part_<name>, with (the role that needs it, the role
# that does not). None is every role in the first place, and no role in the second. The
# coordinator does not ask themself questions. A merge agent who is also the recipient
# already has the merged dataset.
PARTS: dict[str, tuple[Role | None, Role | None]] = {
    "workspace": (None, None),
    "destroy": (None, None),
    "questions_heading": (None, Role.COORDINATOR),
    "questions": (None, Role.COORDINATOR),
    "questions_install": (None, Role.COORDINATOR),
    "questions_end": (None, Role.COORDINATOR),
    "save_merged": (Role.RECIPIENT, Role.MERGE),
}
UV_INSTALL_URL = "https://docs.astral.sh/uv/getting-started/installation/"
UV_UNINSTALL_URL = f"{UV_INSTALL_URL}#uninstallation"
# The commands that every guide shows, as uv's documentation gives them. uv names a tool
# by its package, pprl-kit, and not by its command.
UV_VERSION = "uv --version"
UV_UPDATE_SHELL = "uv tool update-shell"
UNINSTALL_PPRL = f"uv tool uninstall {DISTRIBUTION}"
UV_COMMANDS = (UV_VERSION, UV_UPDATE_SHELL, UNINSTALL_PPRL)
# This installs the project's release from PyPI. PyPI holds one wheel for each release,
# and never replaces a file, so the release names one wheel. uv refuses the wheel on a
# computer that its platform tags leave out.
INSTALL = "uv tool install --compile-bytecode {requirement}"
GENERATED_FORMAT = "%Y-%m-%d %H:%M:%S"
# The characters that have a meaning in Typst's markup.
_MARKUP = re.compile(r"""([\\#$*_`<>@\[\]~=+/"'-])""")
# The values of a guide's placeholders that differ by the project's output.
_BY_OUTPUT = {
    MERGED_DATASET: {
        "patients_exported": "your patients, from the same records as your tables,",
        "patients_deleted": "The copy is deleted when you pack your tables "
        "(step {step}).",
        "confirmation": "the recipient confirms that the merged dataset is stored",
    },
    LINKAGE_REPORT: {
        "patients_exported": "the study's patients, and no others,",
        "patients_deleted": "The copy is deleted when you destroy your "
        "workspace (step {step}).",
        "confirmation": "the link agent confirms that the sites' hashes are linked",
    },
}
# What a value of each field type must look like in a site's patient file.
_FIELD_FORMATS = {
    "text": "As your records have it.",
    "date": "yyyy-mm-dd, such as 1990-03-15, without a time.",
    "zip": "5 digits only, with any leading zeros, such as 02111.",
    "state": "2 capital letters, such as MA.",
}


def guide_path(person: Person) -> str:
    """Return where ``pprl invite`` writes a participant's guide.

    >>> guide_path(Person("Ana Example", "ana@example.org", site="site_a"))
    'outbox/site_a/site_a.guide.pdf'
    >>> guide_path(Person("Jo Example", "jo@example.org", (Role.COORDINATOR,)))
    'coordinator.guide.pdf'
    """
    name = guide_name(person.owner)
    return name if Role.COORDINATOR in person.held else outbox(person.owner, name)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _e(value: object) -> str:
    r"""Escape text for Typst's markup, so that it shows as it is.

    >>> print(_e("a_b [c] @d"))
    a\_b \[c\] \@d
    """
    return _MARKUP.sub(r"\\\1", str(value))


def code(text: str, kind: str | None = None) -> str:
    """Format text as code. ``kind`` is "file" for a file or folder, or None.

    The tests check every file that is marked this way. The semicolon ends the call, so
    that a semicolon after it in the text still shows.
    """
    return f"#{kind or 'code'}({literal(text)});"


def _listed(items: Iterable[str]) -> str:
    """Join items that are already formatted into a phrase: a, b and c."""
    listed = list(items)
    if not listed:  # Never: guides are made only from checked projects.
        raise AssertionError
    *rest, last = listed
    if not rest:
        return last
    if len(rest) == 1:
        return f"{rest[0]} and {last}"
    return ", ".join(rest) + " and " + last


def _wrapped(value: str) -> str:
    r"""Escape text from project.yml, and let a long word wrap across lines.

    >>> print(_wrapped("Jo_Example"))
    #wrapping[Jo\_Example]
    """
    return f"#wrapping[{_e(value)}]"


def _person(person: Person) -> str:
    """Format a person as a name with an email link: Jo Example (jo@example.org)."""
    mailto = literal(f"mailto:{person.email}")
    return f"{_wrapped(person.name)} (#link({mailto})[{_wrapped(person.email)}])"


def _cells(*cells: str) -> str:
    """Write one row of a Typst table, from cells that are already formatted."""
    return "  " + " ".join(f"[{c}]," for c in cells)


def _patient_columns(id_column: str, fields: dict) -> str:
    required = required_fields(fields)
    rows = [
        (
            code(id_column),
            (
                "Your own id for the patient, written exactly as in your tables. "
                "Never empty, and on one row only."
            ),
        )
    ]
    rows += [
        (
            code(name),
            _e(_FIELD_FORMATS[kind])
            + (" Needed to link the patient." if name in required else "")
            + " Empty if unknown.",
        )
        for name, kind in field_types(fields).items()
    ]
    return "\n".join(_cells(c, d) for c, d in rows)


def _site_tables(tables: dict) -> str:
    folder = FILES["tables_folder"].named()
    items = []
    for name, settings in site_tables(tables).items():
        listed = _listed(code(c) for c in settings["columns"])
        key = _listed(code(c) for c in settings["primary_key"])
        text = (
            f"- {code(f'{folder}{name}.csv', 'file')}: the columns "
            f"{listed}; one row for each {key}."
        )
        if settings["keep"]:
            kept = _listed(rendered(rule, code, _listed) for rule in settings["keep"])
            text += f" Only rows where {kept} are kept."
        for requirement in rendered_requirements(settings, code, _listed):
            text += f" {requirement}."
        items.append(text)
    return "\n".join(items)


def guide_steps(steps: Protocol, person: str) -> dict[str, tuple[int, ...]]:
    """Return the steps of ``person``'s guide, with the project's steps in each.

    >>> from pprl_kit._process import MERGED_DATASET, separate_roles
    >>> separate = protocol(MERGED_DATASET, separate_roles(["site_a", "site_b"]))
    >>> guide_steps(separate, "coordinator")["bundles"]
    (4, 5, 6)
    """
    return {
        **dict.fromkeys(FIRST_STEPS, ()),
        **steps.guide(person),
        **dict.fromkeys(LAST_STEPS, ()),
    }


def pprl_steps(numbers: Iterable[int]) -> str:
    """Name the project's steps that a guide step covers, as its heading shows them.

    >>> pprl_steps([4]), pprl_steps([4, 5]), pprl_steps([24, 25, 26])
    ('(PPRL step 4)', '(PPRL steps 4 and 5)', '(PPRL steps 24 to 26)')
    >>> pprl_steps([23, 24, 26])
    '(PPRL steps 23, 24 and 26)'
    """
    *rest, last = numbers
    if not rest:
        return f"(PPRL step {last})"
    if len(rest) > 1 and [*rest, last] == list(range(rest[0], last + 1)):
        return f"(PPRL steps {rest[0]} to {last})"
    return f"(PPRL steps {_listed(map(str, [*rest, last]))})"


def step_letters(steps: Protocol, person: str) -> dict[str, str]:
    """Return the letter of each step of ``person``'s guide, from A.

    A template refers to a step only as $step_<name>, which is this letter. A guide has
    at most 26 steps.

    >>> from pprl_kit._process import MERGED_DATASET, separate_roles
    >>> separate = protocol(MERGED_DATASET, separate_roles(["site_a", "site_b"]))
    >>> letters = step_letters(separate, "merge")
    >>> letters["install_uv"], letters["merge"], letters["end"]
    ('A', 'E', 'G')
    """
    names = list(guide_steps(steps, person))
    return dict(paired(names, string.ascii_uppercase[: len(names)]))


def _values(
    project: dict,
    release: str,
    person: Person,
    *,
    steps: Protocol,
    generated: datetime,
) -> dict:
    """Return the value of every placeholder in ``person``'s templates, as Typst."""
    requirement = f"{DISTRIBUTION}=={release}"
    people = read_people(project)
    contacts = {p.owner: p for p in people}
    contact = contacts[steps.holder(Role.COORDINATOR)]
    owner, held = person.owner, person.held
    values = {
        "project": _wrapped(project["name"]),
        "release": _e(release),
        "generated": _e(
            f"{generated:{GENERATED_FORMAT}} {_wording.utc_offset(generated)}"
        ),
        "reader": _wrapped(person.name),
        "contact_name": _wrapped(contact.name),
        "contact": _person(contact),
        **{
            f"contact_{r}": _person(contacts[steps.holder(r)])
            for r in HELD_ROLES
            if r in output_roles(project["output"])
        },
        "install": literal(INSTALL.format(requirement=requirement)),
        "uv_install": f"#link({literal(UV_INSTALL_URL)})",
        "uv_version": literal(UV_VERSION),
        "uv_update_shell": literal(UV_UPDATE_SHELL),
        "uninstall_pprl": literal(UNINSTALL_PPRL),
        "uv_uninstall": f"#link({literal(UV_UNINSTALL_URL)})",
        "init": literal("pprl init"),
        "destroy": literal("pprl destroy"),
        "receipt": code(f"{RECEIPTS}/{receipt_name(owner, 1)}", "file"),
        "log": code(f"{owner}.log", "file"),
        "outbox": code(f"{OUTBOX}/", "file"),
        **{
            f"step_{name}": letter
            for name, letter in step_letters(steps, owner).items()
        },
        "diagram": f"#diagram(```svg\n{draw(steps, owner)}```.text)",
    }
    if Role.COORDINATOR not in held:
        values["bundle"] = code(bundle_name(owner), "file")
        values["invitation"] = code(invitation_name(owner), "file")
        values["key_out"] = code(FILES["public_key"].written(owner), "file")
    for role in held:
        if role in ROLE_FILES:
            values |= _file_values(role, person, sites_of(people))
    merging = project["output"] == MERGED_DATASET
    if Role.SITE in held:
        values["patient_columns"] = _patient_columns(
            project["patient_id"], project["fields"]
        )
        if merging:
            values["site_tables"] = _site_tables(project["tables"])
    if Role.LINK in held and merging:
        values["linkage_sends"] = _sends(
            "linkage", steps.receivers("send_linkage"), contacts
        )
    values |= _output_values(project["output"], held, values)
    if Role.COORDINATOR in held:
        values |= _coordinator_values(steps, contacts)
        values |= {
            command: literal(f"pprl {command}")
            for command in ("invite", "bundles", "report")
        }
        values["report_file"] = code(REPORT, "file")
        values["destroy_command"] = literal("pprl destroy")
    return values


def _output_values(output: str, held: Iterable[Role], values: dict) -> dict:
    """Return the values that differ by ``output``, for a reader who holds ``held``.

    ``values`` has the letters of the guide's steps.
    """
    text = _BY_OUTPUT[output]
    found = {"confirmation": text["confirmation"]}
    if Role.SITE in held:
        deleting = "pack" if output == MERGED_DATASET else "end"
        if Role.COORDINATOR in held and deleting == "end":
            deleting = "coordinator_end"
        found["patients_exported"] = text["patients_exported"]
        found["patients_deleted"] = text["patients_deleted"].format(
            step=values[f"step_{deleting}"]
        )
    return found


def _fragment(name: str, values: dict) -> str:
    """Render the template ``name``, a part of a guide, with ``values``."""
    return Template(read_text(TEMPLATES / name)).substitute(values).rstrip("\n")


def _parts(person: Person, values: dict) -> dict[str, str]:
    """Render each of PARTS for ``person``, by its placeholder's name.

    A part that is not for them is empty.
    """
    held = person.held
    return {
        f"part_{name}": _fragment(f"parts/{name}.typ", values)
        if (needed is None or needed in held) and unless not in held
        else ""
        for name, (needed, unless) in PARTS.items()
    }


def _step_texts(steps: Protocol, person: str, values: dict) -> list[str]:
    """Render each step of ``person``'s guide, in order."""
    letters = step_letters(steps, person)
    return [
        _fragment(
            f"steps/{name}.typ",
            values
            | {
                "letter": letters[name],
                "covers": f" #pprl-step[{pprl_steps(covered)}]" if covered else "",
            },
        )
        for name, covered in guide_steps(steps, person).items()
    ]


def _file_values(role: str, person: Person, sites: list[str]) -> dict:
    """List the files of one of ``person``'s roles, by the name of their placeholder.

    The placeholder is the file's key in FILES. For a file that the role sends, the key
    ends in ``_out``, and the value is where pprl writes the file. For a file that
    arrives from each site, the key ends in ``_received``.
    """
    files = ROLE_FILES[Role(role)]
    site = person.site
    values = {}
    for key in (*files.reads, *files.writes):
        values[key] = code(FILES[key].named(owner_name(role, site)), "file")
    for key in files.uploads:
        file = FILES[key]
        if file.sent_to == SITE and site is None:
            values[f"{key}_out"] = "\n".join(
                f"- {code(file.written(s), 'file')}, for {_e(s)}" for s in sites
            )
        else:
            values[f"{key}_out"] = code(file.written(site, person.held), "file")
    for key in files.downloads:
        file = FILES[key]
        if file.of_site and file.sent_to != SITE:
            values[f"{key}_received"] = "\n".join(
                f"- {code(file.named(s), 'file')}, from {_e(s)}" for s in sites
            )
        else:
            values[key] = code(file.named(site), "file")
    return values


def _sends(key: str, sites: list[str], contacts: dict[str, Person]) -> str:
    """List whom an agent's guide sends each of ``sites``' copies of FILES[key] to.

    The table names each file without its outbox folder.
    """
    return "\n".join(
        _cells(
            _e(msg.owner(Role.SITE, s)),
            _person(contacts[s]),
            code(FILES[key].named(s), "file"),
        )
        for s in sites
    )


def _coordinator_values(steps: Protocol, contacts: dict[str, Person]) -> dict:
    """List whom the coordinator's guide sends each file to, by name alone."""

    def sends(step: str, *names: Callable[[str], str]) -> str:
        """Give each receiver in ``step`` a row, with their files.

        Each of ``names`` turns a receiver's name into a file name.
        """
        rows = []
        for person in steps.receivers(step):
            held = steps.participants[person]
            who = lane_label(held.roles, held.site)
            files = _listed(code(name(person), "file") for name in names)
            rows.append(_cells(_e(who), _person(contacts[person]), files))
        return "\n".join(rows)

    keys = [
        FILES["public_key"].named(p) for p, _ in steps.step("send_public_keys").sends
    ]
    return {
        "project_file": code(PROJECT_FILE, "file"),
        "keys": _listed(code(key, "file") for key in keys),
        "invitation_sends": sends("send_invitations", invitation_name, guide_name),
        "bundle_sends": sends("send_bundles", bundle_name),
    }


def render(project: dict, release: str, person: Person, *, generated: datetime) -> str:
    """Render the guide of ``person``, one of `people`, as a complete Typst document."""
    steps = protocol(project["output"], project_roles(read_people(project)))
    values = _values(project, release, person, steps=steps, generated=generated)
    values |= _parts(person, values)
    body = [
        _fragment("parts/process.typ", values),
        values["part_questions"],
        _fragment("parts/rules.typ", values),
        *_step_texts(steps, person.owner, values),
    ]
    page = Template(read_text(TEMPLATES / "base.typ"))
    return page.substitute(values | {"body": "\n\n".join(filter(None, body)) + "\n"})


def guides(project: dict, release: str, generated: datetime) -> dict:
    """Return each participant's guide as a Typst document, by its path.

    The path is the one in the coordinator's workspace.
    """
    people = read_people(project)
    [coordinator] = [p for p in people if Role.COORDINATOR in p.held]
    return {
        guide_path(person): render(project, release, person, generated=generated)
        for person in [*invited(people), coordinator]
    }
