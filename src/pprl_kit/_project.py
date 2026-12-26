"""Check project.yml, and work out the settings that each participant gets.

The coordinator writes project.yml in a new folder, and runs ``pprl invite``
there to start the project:

    name: Study 2026
    pprl_version: 5.0.1              # the pprl-kit that everyone installs
    output: merged_dataset           # what the project produces
    sites: [site_a, site_b]          # every site, the one merge prefers first
    people:                          # each participant, and what they hold
      - {name: Jo Example, email: jo@example.org, role: coordinator}
      - {name: Ana Example, email: ana@example.org, site: site_a}
      - ...                          # every site, link, merge and recipient
    waive_role_separation: false     # true only for a combination of roles
    patient_id: person_id            # each site's id column
    fields:                          # what is hashed; shares add up to 1
      dob: {type: date, share: 0.25, required_for_hashing: false}
    hashing:
      bits: 1024                     # bits each record is hashed into
      fill: 0.5                      # the share of them a full record sets
      xor_folds: 0                   # folds in half, after hashing
      record_salt: null
    linkage:
      threshold: 0.80
    tables: {...}                    # each table's selection and merge rules

It gives every setting, even one that the project does not use, so nothing
about the project is left to a default. A project with `output:
linkage_report` stops once the sites are linked, and its output is the
report. It has no merge agent, recipient or `tables`, and pprl refuses
them. `pprl_version` is the release of pprl-kit that is running, and that
every guide installs from PyPI. Every list of the sites, in the guides, the
bundles and the report, is in the order of `sites`, which is also the order
in which merge breaks ties.

``pprl invite`` checks every setting, then makes the workspace, with one
invitation for each participant but the coordinator in the outbox, in the
folder named for them: outbox/site_a/site_a.invitation.pprl,
outbox/link/link.invitation.pprl and so on. Each names every role of its
participant, and carries the public half of the coordinator's signing key,
which ``pprl invite`` makes. Each participant's ``pprl init`` makes a
workspace from their invitation, with a key pair for each role, and the
participant sends their public key file to the coordinator, who saves it in
this workspace, as site_a.public_key.pprl, link.public_key.pprl,
merge.public_key.pprl, recipient.public_key.pprl and so on. ``pprl bundles``
takes each role's key from the file (see _locking.role_key).

The settings are fixed once ``pprl invite`` has checked them. The workspace's
marker records project.yml's fingerprint, and ``pprl bundles`` and ``pprl
report`` refuse a file with any other (see ``fixed_project``). They need not
check the settings again: the same file, read by the same release, passes
the same checks.

Each participant but the coordinator gets one bundle, with a part for each of
their roles, which holds only that role's settings. A coordinator who is also
a site's participant gets one for the site alone, since the coordinator needs
none:

- A site's part gives each table's columns, its primary key, the rules that
  ``pprl hash`` applies, and the columns that merge will compare.
- The link agent's part gives the linkage settings, and no tables.
- The merge agent's part gives the merge rules, without the selection
  rules.
- The recipient's part holds no settings of its own.

A linkage report project has no tables, merge agent or recipient, so its
sites' parts give no tables, and nothing of a merge.
"""

import uuid
from typing import TYPE_CHECKING, cast

from . import _coordinator_files, _encoding, _wording
from . import _messages as msg
from ._checks import ValidationContext
from ._config import fingerprint, load_config
from ._io import display_name, resolve_in_workspace
from ._merge_checks import (
    SELECTION_KEYS,
    check_table,
    check_tables,
    site_comparisons,
)
from ._merge_rules import rules_as_text, table_columns
from ._messages import Label
from ._people import (
    LONGEST_NAME,
    Person,
    bundled,
    bundled_roles,
    check_people,
    check_sites,
)
from ._pprl_file import MAX_JSON
from ._process import LINKAGE_REPORT, MERGED_DATASET, OUTPUTS, output_roles
from ._rules import check_site_tables, keep_as_text
from ._schema import check_fields, check_id_column
from ._settings import check_number_in_range, form_problems
from ._shared import (
    AGENTS,
    CHECKED_FIELD_KEYS,
    PROJECT_FILE,
    RELEASE,
    Role,
    control_character,
    is_text,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._workspace import Marker

# The settings of every project, then those of a merged dataset project
# alone, which merge the sites' tables.
COMMON_KEYS = (
    "name",
    "pprl_version",
    "output",
    "sites",
    "people",
    "waive_role_separation",
    "patient_id",
    "fields",
    "hashing",
    "linkage",
)
MERGE_KEYS = ("tables",)
# The settings of a project with each output, every one of them required
OUTPUT_KEYS = {MERGED_DATASET: (*COMMON_KEYS, *MERGE_KEYS), LINKAGE_REPORT: COMMON_KEYS}
PROJECT_KEYS = (*COMMON_KEYS, *MERGE_KEYS)
LINKAGE_KEYS = ("threshold",)
# The roles other than the sites that get a bundle.
BUNDLE_ROLES = (*AGENTS, Role.RECIPIENT)


def _check_name(ctx: ValidationContext, name: object) -> bool:
    """Check `name`, the project's name as people call it."""
    if not is_text(name):
        value = _wording.shown(name)
        ctx.fail(Label.PROJECT_NAME, msg.PROJECT_NAME_INVALID(value=value))
        return False
    if len(name) > LONGEST_NAME:
        ctx.fail(
            Label.PROJECT_NAME,
            msg.PROJECT_NAME_TOO_LONG(longest=LONGEST_NAME, count=len(name)),
        )
        return False
    if character := control_character(name):
        ctx.fail(
            Label.PROJECT_NAME,
            msg.PROJECT_NAME_CONTROL(character=_wording.written(character, 1)),
        )
        return False
    return True


def _check_output(ctx: ValidationContext, output: object) -> bool:
    """Check `output`, what the project produces. Return whether it is valid."""
    if output in OUTPUTS:
        return True
    ctx.fail(
        Label.PROJECT_OUTPUT,
        msg.OUTPUT_INVALID(
            allowed=_wording.listed(OUTPUTS), value=_wording.shown(output)
        ),
    )
    return False


def _check_participants(ctx: ValidationContext, project: dict) -> list[Person] | None:
    """Check `output`, `sites`, `people` and `waive_role_separation`.

    Return the people, or None if they can't be used; ``ctx`` records each
    problem.
    """
    output = project.get("output")
    if "output" in project:
        _check_output(ctx, output)
    sites = check_sites(ctx, project["sites"]) if "sites" in project else None
    if "people" not in project:
        return None
    # A missing waiver is reported with the other missing settings.
    waive = project.get("waive_role_separation", False)
    return check_people(ctx, project["people"], waive, output, sites)


def _check_pprl_version(ctx: ValidationContext, version: object) -> None:
    """Check `pprl_version`: the release of pprl-kit that is running."""
    if version == RELEASE:
        return
    ctx.fail(
        Label.PPRL_VERSION,
        msg.PPRL_VERSION_INVALID(value=_wording.shown(version), release=RELEASE),
    )


def roles_sent_to(sites: list[str], roles: Iterable[str] = BUNDLE_ROLES) -> list:
    """List the roles the coordinator sends files to, as (role, site).

    The list has each site first, then each of ``roles``, which have no site.
    By default, ``roles`` is the agents and the recipient, which get one
    bundle each.

    >>> [(str(role), site) for role, site in roles_sent_to(["site_a"])]
    [('site', 'site_a'), ('link', None), ('merge', None), ('recipient', None)]
    """
    return [(Role.SITE, site) for site in sites] + [(r, None) for r in roles]


def site_tables(tables: dict) -> dict:
    """Return each table's settings for a site's bundle.

    These are the table's columns, its primary key, the rules that pprl
    hash applies to it, and what merge will compare in it (see _rules).
    """
    return {
        name: {
            "columns": table_columns(rules),
            "primary_key": rules["primary_key"],
            "keep": keep_as_text(rules["keep"]),
            **site_comparisons(rules),
        }
        for name, rules in tables.items()
    }


def export_checks(project: dict) -> dict:
    """Return the settings of ``project`` that check a site's exports.

    These are what a site participant's invitation holds: `patient_id`, each
    field's type and whether it is required, and in a merged dataset
    project, each table's settings for a site (see ``site_tables``).
    They say nothing of how the site hashes.
    """
    checks = {
        "patient_id": project["patient_id"],
        "fields": {
            name: {key: field[key] for key in CHECKED_FIELD_KEYS}
            for name, field in project["fields"].items()
        },
    }
    if project["output"] == MERGED_DATASET:
        checks["tables"] = site_tables(project["tables"])
    return checks


def _merge_tables(tables: dict) -> dict:
    """Return each table's merge rules, for the merge agent's bundle.

    They are without the selection rules, which only the sites' bundles hold.
    """
    return {
        name: {
            key: value
            for key, value in rules_as_text(rules).items()
            if key not in SELECTION_KEYS
        }
        for name, rules in tables.items()
    }


def bundle_contents(
    project: dict, sites: list[str], project_id: str
) -> dict[str, dict]:
    """Return each bundle's contents, by its owner.

    Each bundle holds its role's settings from project.yml. A site's bundle
    also holds the site's own name. Each bundle holds only the table rules
    that its role applies, and the recipient's names the tables with no
    rules, as pprl destroy needs. The link agent's and the merge agent's bundles
    list the sites, in the order of `sites`. A linkage report project has no
    tables, merge agent or recipient.
    """
    output = project["output"]
    common = {
        "project": {"id": project_id, "name": project["name"], "output": output},
        "bundle_set": str(uuid.uuid4()),
        "release": RELEASE,
    }
    tables = {}
    if output == MERGED_DATASET:
        tables = {
            Role.SITE: site_tables(project["tables"]),
            Role.MERGE: _merge_tables(project["tables"]),
            Role.RECIPIENT: list(project["tables"]),
        }
    roles = [role for role in BUNDLE_ROLES if role in output_roles(output)]
    bundles = {}
    for role, site in roles_sent_to(sites, roles):
        settings = project | {
            "sites": sites,
            "site": site,
            "tables": tables.get(role),
        }
        bundles[site or role] = common | {
            "role": role,
            **({"site": site} if site else {}),
            **{
                key: settings[key]
                for key in _coordinator_files.stored_keys(role, output)
            },
        }
    return bundles


def _check_linkage(ctx: ValidationContext, linkage: object) -> None:
    """Check `linkage`, the block that holds every one of LINKAGE_KEYS."""
    for problem in form_problems(msg.PLACE_LINKAGE, linkage, LINKAGE_KEYS):
        ctx.fail(Label.LINKAGE, problem)
    if not isinstance(linkage, dict):
        return
    if "threshold" in linkage:
        check_number_in_range(
            ctx, Label.THRESHOLD, msg.THRESHOLD_INVALID, linkage["threshold"]
        )


def _check_project_tables(
    ctx: ValidationContext, tables: object, id_column: str | None
) -> None:
    """Check each table's settings in `tables`: its form, then its rules.

    A selection rule may look in another table, so those rules are checked
    only once every table has the right form.
    """
    if not check_tables(ctx, tables):
        return
    tables = cast("dict[str, dict]", tables)
    formed = [
        check_table(ctx, name, rules, id_column, selection=True)
        for name, rules in tables.items()
    ]
    if all(formed):
        check_site_tables(ctx, site_tables(tables), id_column, Label.SELECTION)


def _check_form(ctx: ValidationContext, project: dict) -> dict:
    """Check that project.yml has every setting of its output, and no other.

    Return the settings that are its output's, which are the only ones
    checked further. If `output` is not valid, which is reported elsewhere,
    only the settings of every project are required, and the others may be
    there.
    """
    place = msg.PLACE_PROJECT(name=PROJECT_FILE)
    output = project.get("output")
    known = is_text(output) and output in OUTPUT_KEYS
    keys = OUTPUT_KEYS[output] if known else COMMON_KEYS
    for problem in form_problems(place, project, keys, PROJECT_KEYS):
        ctx.fail(Label.CONFIG_FILE, problem)
    unused = [key for key in PROJECT_KEYS if key in project and key not in keys]
    if not (known and unused):
        return project
    ctx.fail(
        Label.CONFIG_FILE,
        msg.OUTPUT_SETTINGS_UNUSED(place=place, keys=unused, output=output),
    )
    return {key: value for key, value in project.items() if key not in unused}


def _check_size(ctx: ValidationContext, project: dict, people: list[Person]) -> None:
    """Check that the settings fit in the bundle of each of ``people``.

    ``project`` holds valid settings. A bundle for a person with several
    roles holds the settings of each.
    """
    # Every site's settings are the same size, so one site's stand for all.
    bundles = bundle_contents(project, project["sites"], str(uuid.uuid4()))
    by_role = {contents["role"]: contents for contents in bundles.values()}
    sizes = {role: _coordinator_files.settings_size(c) for role, c in by_role.items()}
    largest = max(sum(sizes[r] for r in bundled_roles(p)) for p in bundled(people))
    if not _coordinator_files.fits(largest):
        ctx.fail(Label.CONFIG_FILE, msg.SETTINGS_TOO_LONG(most=MAX_JSON >> 20))


def check_project(ctx: ValidationContext, project: dict) -> list[Person] | None:
    """Check every setting in project.yml. Return its people, if they are usable.

    Every setting that project.yml leaves out is reported, in every block.
    """
    project = _check_form(ctx, project)
    if "name" in project:
        _check_name(ctx, project["name"])
    if "pprl_version" in project:
        _check_pprl_version(ctx, project["pprl_version"])
    people = _check_participants(ctx, project)
    fields = project.get("fields")
    id_column = None
    if "patient_id" in project and check_id_column(ctx, project["patient_id"], fields):
        id_column = project["patient_id"]
    if "fields" in project:
        check_fields(ctx, fields)
    if "hashing" in project:
        _encoding.check_settings(ctx, project["hashing"], [fields])
    if "linkage" in project:
        _check_linkage(ctx, project["linkage"])
    if "tables" in project:
        _check_project_tables(ctx, project["tables"], id_column)
    if people is not None and not ctx.has_failures:
        _check_size(ctx, project, people)
    return people


def load_project() -> tuple[dict, str] | int:
    """Read project.yml in the workspace, with its fingerprint.

    The fingerprint is taken before the file is read, so a file that changes
    in the meantime has another fingerprint than the settings read. Return
    the settings and the fingerprint. If the file can't be read, report the
    problem and return the exit code.
    """
    path = resolve_in_workspace(PROJECT_FILE)
    try:
        settings = fingerprint(path)
    except FileNotFoundError:
        return ValidationContext().fail_once(
            Label.CONFIG_FILE, msg.CONFIG_NOT_FOUND(name=display_name(path))
        )
    project = load_config(PROJECT_FILE, PROJECT_KEYS)
    if isinstance(project, int):
        return project
    return project, settings


def fixed_project(marker: Marker) -> dict | int:
    """Read project.yml in the coordinator's workspace, whose marker is ``marker``.

    The file must be the one that pprl invite checked, which the marker
    gives the fingerprint of. Return its settings. Otherwise report the
    problem and return the exit code.
    """
    loaded = load_project()
    if isinstance(loaded, int):
        return loaded
    project, settings = loaded
    if settings != marker.settings:
        return ValidationContext().fail_once(
            Label.CONFIG_FILE, msg.SETTINGS_CHANGED(name=PROJECT_FILE)
        )
    return project
