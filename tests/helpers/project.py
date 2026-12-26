"""Make a test project's settings: its sites, people, fields and merge rules."""

from typing import TYPE_CHECKING, Any

import yaml

from pprl_kit._io import write_text
from pprl_kit._pprl_file import file_name
from pprl_kit._shared import RELEASE, running_build

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


# The id column and fields of the patient files synth writes, and example
# hashing settings. (A real project's settings come from the coordinator.)
SYNTH_ID = "person_id"
SYNTH_FIELDS = {
    "name": {"type": "text", "share": 0.36, "required_for_hashing": False},
    "city": {"type": "text", "share": 0.14, "required_for_hashing": False},
    "state": {"type": "state", "share": 0.14, "required_for_hashing": False},
    "zip": {"type": "zip", "share": 0.14, "required_for_hashing": False},
    "dob": {"type": "date", "share": 0.22, "required_for_hashing": False},
}
SYNTH_SECRET = "0123456789abcdef" * 4  # 64 hex characters, like a real secret

# The test project's hashing settings. A real project chooses its own.
HASHING: dict[str, Any] = {
    "bits": 1024,
    "fill": 0.63,
    "xor_folds": 0,
    "record_salt": None,
}


def folded_hashing(folds: int) -> dict[str, Any]:
    """Return the test project's hashing settings, with ``folds`` folds.

    Each record is hashed into 2 ** ``folds`` times the bits, with the fill
    that writes the same number of bit positions, so the folded hashes are
    as long as the unfolded ones, and each field writes as many positions.
    """
    fill = 1 - (1 - HASHING["fill"]) ** (2.0**-folds)
    return HASHING | {
        "bits": HASHING["bits"] << folds,
        "fill": fill,
        "xor_folds": folds,
    }


# The merge agent's merge rules for the scores table that each site has in the
# usability cases' inputs.
MERGE_TABLES: dict[str, dict] = {
    "scores": {
        "primary_key": ["person_id"],
        "columns": {
            "score": {"prefer": [{"highest": "score"}]},
        },
    }
}

# The same table as a site's bundle gives it: its columns and primary key,
# with no rules, so that pprl hash keeps every row.
SITE_TABLES = {
    "scores": {
        "columns": ["person_id", "score"],
        "primary_key": ["person_id"],
        "keep": [],
        "partitions": {},
        "compared": [{"partition": None, "compare": {"highest": "score"}}],
    }
}

# The sites of a test project, and its link agent's threshold and expected
# overlap.
SITES = ("site_a", "site_b")
LINKAGE = {"threshold": 0.95}


def people(sites: Sequence[object] = SITES) -> list[dict]:
    """Return `people` for a test project with ``sites``, every role separate.

    Each site's participant has a name and an address of their own, whatever
    the site is called.
    """
    return [
        {"name": "Jo Example", "email": "jo@example.org", "role": "coordinator"},
        *(
            {"name": f"Site {n} Example", "email": f"site{n}@example.org", "site": s}
            for n, s in enumerate(sites, 1)
        ),
        {"name": "Lee Example", "email": "lee@example.org", "role": "link"},
        {"name": "Max Example", "email": "max@example.org", "role": "merge"},
        {"name": "Rae Example", "email": "rae@example.org", "role": "recipient"},
    ]


def with_sites(sites: Sequence[object]) -> dict:
    """Return the settings that name a test project's sites, in this order.

    They are `sites` and `people`, to update a project.yml with.
    """
    return {"sites": list(sites), "people": people(sites)}


def project_sites(settings: dict) -> list[str]:
    """List the sites in a test project's `people` that are text, in order."""
    entries = settings.get("people")
    return [
        entry["site"]
        for entry in (entries if isinstance(entries, list) else [])
        if isinstance(entry, dict) and isinstance(entry.get("site"), str)
    ]


# A test project's project.yml, as the coordinator writes it for pprl bundles
# (see ``coordinator_workspace``).
PROJECT_SETTINGS = {
    "name": "Test project",
    "pprl_version": RELEASE,
    "output": "merged_dataset",
    **with_sites(SITES),
    "waive_role_separation": False,
    "patient_id": SYNTH_ID,
    "fields": SYNTH_FIELDS,
    "hashing": HASHING,
    "linkage": LINKAGE,
    "tables": {name: rules | {"keep": []} for name, rules in MERGE_TABLES.items()},
}


def as_linkage_report(settings: dict) -> dict:
    """Return a merged dataset project's settings, as a linkage report project's.

    It has the same sites, people and settings, but no merge agent, recipient
    or `tables`.
    """
    people = [
        entry
        for entry in settings["people"]
        if entry.get("role") not in ("merge", "recipient")
    ]
    kept = {k: v for k, v in settings.items() if k != "tables"}
    return kept | {"output": "linkage_report", "people": people}


# A linkage report project's project.yml, with the same sites and settings.
REPORT_SETTINGS = as_linkage_report(PROJECT_SETTINGS)

# The project that every test workspace belongs to, and its bundle set.
TEST_PROJECT = "00000000-0000-4000-8000-000000000000"
TEST_SET = "00000000-0000-4000-8000-000000000001"

# Another build of pprl, as a header or a marker records it: its code, how it was
# installed, and how a message names those.
OTHER_CODE = "0123456789ab" + "0" * 52
OTHER_INSTALL = {"kind": "pip", "installer": "pip", "source": "pypi"}
OTHER_BUILD_SHOWN = "(code 0123456789ab, installed with pip, from PyPI"

# The packages of a build that has another numpy.
OTHER_PACKAGES = running_build().packages | {"numpy": "0.0.1"}


def provenance(site: str | None = None) -> dict:
    """Return the project, bundle set and site of a test's pprl files.

    They have the form the commands take.
    """
    return {"project": TEST_PROJECT, "bundle_set": TEST_SET, "site": site}


def key_provenance(site: str | None = None) -> dict:
    """Return the project, bundle set and site of a test's key pair.

    A key pair belongs to no bundle set, as pprl init writes it.
    """
    return {"project": TEST_PROJECT, "bundle_set": None, "site": site}


def hashed_field(share: float, kind: str = "text", *, required: bool = False) -> dict:
    """Return the settings of one field to hash, as project.yml gives them."""
    return {"type": kind, "share": share, "required_for_hashing": required}


def salt_fields(field: str, fields: dict = SYNTH_FIELDS) -> dict:
    """Return ``fields`` with ``field`` required for hashing, as a record salt needs."""
    return fields | {field: fields[field] | {"required_for_hashing": True}}


def role_settings(role: str, site: str | None = None) -> dict:
    """Return the test settings of ``role``'s bundle, for ``site`` if a site's."""
    return {
        "site": {
            "site": site,
            "patient_id": SYNTH_ID,
            "fields": SYNTH_FIELDS,
            "hashing": HASHING,
            "tables": SITE_TABLES,
        },
        "link": {
            "sites": list(SITES),
            "linkage": LINKAGE,
        },
        "merge": {
            "patient_id": SYNTH_ID,
            "sites": list(SITES),
            "tables": MERGE_TABLES,
        },
        "recipient": {"tables": list(MERGE_TABLES)},
    }[role]


def linkage_names(sites: Sequence[str] = SITES) -> list[str]:
    """Name each of ``sites``' linkage files, as pprl link names them."""
    return [file_name("linkage", site) for site in sites]


class _PlainDumper(yaml.CSafeDumper):
    """YAML's safe dumper, writing out a repeated value in full each time.

    pprl refuses anchors and aliases, which the safe dumper would use for
    a list or mapping that appears more than once.
    """

    def ignore_aliases(self, data: object) -> bool:  # noqa: ARG002 (as SafeDumper has it)
        return True


def yaml_text(contents: object, *, sort_keys: bool = True) -> str:
    """Write ``contents`` as YAML text, without anchors or aliases."""
    return yaml.dump(contents, Dumper=_PlainDumper, sort_keys=sort_keys)


def write_yaml(path: Path, contents: object, *, replace: bool = False) -> None:
    """Write ``contents`` to ``path`` as YAML, as a person would.

    Keys stay in their given order, as a person would write a config file.
    An existing file is never overwritten, unless ``replace`` is true.
    """
    write_text(path, yaml_text(contents, sort_keys=False), replace=replace)
