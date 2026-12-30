"""Check project.yml, and work out the settings that each participant gets.

project.yml gives every setting, even one that the project does not use, so
nothing about a project is left to a default. The settings are fixed once
``pprl invite`` has checked them.

Each part of a bundle holds only the settings that its role needs. The linkage
settings go only to the link agent. The hashing settings and the selection rules
go only to the sites.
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
    is_text,
)
from ._wording import control_character

if TYPE_CHECKING:
    from ._workspace import Marker

# The settings of every project, then those of a merged dataset project alone.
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
# The settings that a project with each output must have.
OUTPUT_KEYS = {MERGED_DATASET: (*COMMON_KEYS, *MERGE_KEYS), LINKAGE_REPORT: COMMON_KEYS}
PROJECT_KEYS = (*COMMON_KEYS, *MERGE_KEYS)
LINKAGE_KEYS = ("threshold",)
# The roles that get a bundle, other than the sites.
BUNDLE_ROLES = (*AGENTS, Role.RECIPIENT)


def _check_name(ctx: ValidationContext, name: object) -> None:
    """Check `name`, the project's name."""
    if not is_text(name):
        value = _wording.shown(name)
        ctx.fail(Label.PROJECT_NAME, msg.PROJECT_NAME_INVALID(value=value))
    elif len(name) > LONGEST_NAME:
        ctx.fail(
            Label.PROJECT_NAME,
            msg.PROJECT_NAME_TOO_LONG(longest=LONGEST_NAME, count=len(name)),
        )
    elif character := control_character(name):
        ctx.fail(
            Label.PROJECT_NAME,
            msg.PROJECT_NAME_CONTROL(character=_wording.written(character, 1)),
        )


def _check_output(ctx: ValidationContext, output: object) -> None:
    """Check `output`, what the project produces."""
    if output not in OUTPUTS:
        ctx.fail(
            Label.PROJECT_OUTPUT,
            msg.OUTPUT_INVALID(
                allowed=_wording.listed(OUTPUTS), value=_wording.shown(output)
            ),
        )


def _check_participants(ctx: ValidationContext, project: dict) -> list[Person] | None:
    """Check `output`, `sites`, `people` and `waive_role_separation`.

    Return the people.
    """
    output = project.get("output")
    if "output" in project:
        _check_output(ctx, output)
    sites = check_sites(ctx, project["sites"]) if "sites" in project else None
    if "people" not in project:
        return None
    # A missing waiver is already reported, with the other missing settings.
    waive = project.get("waive_role_separation", False)
    return check_people(ctx, project["people"], waive, output, sites)


def _check_pprl_version(ctx: ValidationContext, version: object) -> None:
    """Check that `pprl_version` is the release that is running."""
    if version == RELEASE:
        return
    ctx.fail(
        Label.PPRL_VERSION,
        msg.PPRL_VERSION_INVALID(value=_wording.shown(version), release=RELEASE),
    )


def site_tables(tables: dict) -> dict:
    """Return each table's settings for a site's bundle.

    These are the table's columns, the rules that pprl hash applies to it, and
    what merge will compare in it.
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
    """Return the settings that check a site's exports, for the site's invitation.

    They do not say how the site hashes.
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
    """Return each table's merge rules, without the selection rules."""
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
    """Return the settings for each role that gets a bundle.

    The result is keyed by the site's name, or by the role for the others. The
    recipient gets the names of the tables, which pprl destroy needs.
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
    owners = [(Role.SITE, site) for site in sites] + [(role, None) for role in roles]
    for role, site in owners:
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
    """Check the `linkage` block."""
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
    """Check each table in `tables`.

    A selection rule may look in another table, so check those rules only if
    every table has the right form.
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

    Return the settings that its output uses, which are the only ones to check
    further. If `output` is not valid, require only the settings that every project
    has, and allow the others.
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
    """Check that each person's settings fit in their bundle.

    The settings in ``project`` are already checked.
    """
    # Any site can stand for every site, because their settings have the same size.
    bundles = bundle_contents(project, project["sites"], str(uuid.uuid4()))
    by_role = {contents["role"]: contents for contents in bundles.values()}
    sizes = {role: _coordinator_files.settings_size(c) for role, c in by_role.items()}
    largest = max(sum(sizes[r] for r in bundled_roles(p)) for p in bundled(people))
    if not _coordinator_files.fits(largest):
        ctx.fail(Label.CONFIG_FILE, msg.SETTINGS_TOO_LONG(most=MAX_JSON >> 20))


def check_project(ctx: ValidationContext, project: dict) -> list[Person] | None:
    """Check every setting in project.yml, and return its people."""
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
    """Read project.yml in the workspace, and take its fingerprint.

    Return the settings and the fingerprint. If the file cannot be read, report the
    problem and return the exit code.
    """
    path = resolve_in_workspace(PROJECT_FILE)
    # Take the fingerprint first. If the file then changes, the fingerprint does not
    # match the settings, and a later command refuses the file.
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
    """Read project.yml, which must be the file that pprl invite checked.

    The settings need no second check, because the same release already accepted
    the same file. Return the settings. If there is a problem, report it and return
    the exit code.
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
