"""Make up patients and tables for the sites, and hash and link them.

A site's records file, such as site_a.records.csv, is the patient file that synth
writes, with its person_ids as study_ids. pprl hash would draw study_ids at random. But
synth gives an individual the same person_id at every site, so these study_ids keep the
ground truth.
"""

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pprl_kit import _coordinator_files, _encoding, _hash, _link
from pprl_kit._checks import ValidationContext
from pprl_kit._inputs import check_input_csv, check_output
from pprl_kit._io import read_csv_frame, write_csv_frame
from pprl_kit._messages import Kind, Label
from pprl_kit._pprl_file import PprlFile, file_name
from pprl_kit._shared import STUDY_ID, Member
from tests.helpers.bundles import write_link_keys
from tests.helpers.keys import agent_keys
from tests.helpers.project import (
    HASHING,
    SITES,
    SYNTH_FIELDS,
    SYNTH_ID,
    SYNTH_SECRET,
    linkage_names,
    provenance,
    write_yaml,
)
from tools import sweep
from tools.synth import synthesize

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def run_scenario(folder: Path, scenario: dict, name: str = "scenario") -> int:
    """Write a scenario to <folder>/<name>.yml, and its dataset to <folder>/<name>/.

    Return synth's exit code.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_yaml(folder / f"{name}.yml", scenario)
    return synthesize(scenario=f"{name}.yml", folder=folder)


def records_name(site: str) -> str:
    """Return the name of ``site``'s records file."""
    return f"{site}.records.csv"


def synthesize_patients(
    tmp_path: Path,
    extra_columns: dict | None = None,
    *,
    n: int = 100,
    site: str = "site_a",
    seed: int | str = 42,
    output: str | None = None,
    pii: dict | None = None,
    records: bool = True,
) -> int:
    """Write ``n`` synthetic patients of one site to tmp_path/output.

    This is a records file, or with ``records=False``, the patient file as synth writes
    it. Each of ``extra_columns`` repeats its values. Return the exit code.
    """
    if output is None:
        output = records_name(site) if records else "patients.csv"
    scenario = {
        "seed": seed,
        "sites": [site],
        "outputs": ["patients"],
        "generated_individuals": [{"sites": [site], "count": n}],
    }
    if pii:
        scenario["pii"] = pii
    name = f"_synth_{Path(output).name.split('.')[0]}"
    rc = run_scenario(tmp_path, scenario, name)
    if rc != 0:
        return rc
    df = read_csv_frame(tmp_path / name / "patients.csv")
    for col_name, values in (extra_columns or {}).items():
        df[col_name] = [values[i % len(values)] for i in range(len(df))]
    if records:
        write_records(df, tmp_path / output)
    else:
        write_csv_frame(df, tmp_path / output)
    return 0


def synthesize_exports(
    folder: Path, *, n: int = 100, site: str = "site_a", pii: dict | None = None
) -> int:
    """Write the synthetic exports that pprl hash reads, in a site's workspace.

    Each patient has a score of 1 in tables/scores.csv. Return the exit code.
    """
    rc = synthesize_patients(folder, n=n, site=site, pii=pii, records=False)
    if rc != 0:
        return rc
    patients = read_csv_frame(folder / "patients.csv")
    scores = patients[["person_id"]].assign(score="1")
    write_csv_frame(scores, folder / "tables" / "scores.csv")
    return 0


def as_records(df: pd.DataFrame) -> pd.DataFrame:
    """Return a synthetic patient file's rows as records, ready to hash."""
    return df.rename(columns={SYNTH_ID: STUDY_ID})


def write_records(df: pd.DataFrame, path: Path) -> None:
    """Write a synthetic patient file's rows as a records file at ``path``."""
    write_csv_frame(as_records(df), path)


def two_site_scenario(
    shared: int,
    only_a: int = 0,
    only_b: int = 0,
    seed: int | str = 2026,
    pii: dict | None = None,
) -> dict:
    """Make a scenario with ``shared`` individuals at both site_a and site_b.

    ``only_a`` and ``only_b`` more have records at only one site.
    """
    groups = [{"sites": ["site_a", "site_b"], "count": shared}]
    if only_a:
        groups.append({"sites": ["site_a"], "count": only_a})
    if only_b:
        groups.append({"sites": ["site_b"], "count": only_b})
    scenario = {
        "seed": seed,
        "sites": ["site_a", "site_b"],
        "outputs": ["patients"],
        "generated_individuals": groups,
    }
    if pii:
        scenario["pii"] = pii
    return scenario


def synthesize_sites(
    tmp_path: Path,
    scenario: dict,
    sites: Sequence[str] = ("site_a", "site_b"),
    name: str = "sites",
) -> None:
    """Run a scenario, and write each site's records file in tmp_path."""
    rc = run_scenario(tmp_path, scenario, name)
    assert rc == 0, f"synth failed with exit code {rc}"
    for site in sites:
        df = read_csv_frame(tmp_path / name / site / "patients.csv")
        write_records(df, tmp_path / records_name(site))


def hash_records(
    patients: str | None = None,
    secret: str | None = None,
    fields: dict | None = None,
    output: str | None = None,
    *,
    provenance: dict,
    folder: Path | str,
    hashing: dict | None = None,
    inputs: Sequence[PprlFile] = (),
) -> int:
    """Hash the records file ``patients`` as pprl hash hashes a site's patients.

    The hash file ``output`` is locked to the test link agent's public key. Return the
    exit code: 1 if the records or settings are refused.
    """
    ctx = ValidationContext()
    out_path = check_output(ctx, Label.OUTPUT_FILE, "output", output, folder)
    _path, df = check_input_csv(
        ctx,
        (Label.PATIENTS_FILE, Label.PATIENTS_CONTENT),
        "patients",
        Kind.PATIENTS,
        patients,
        folder=folder,
        supplied=False,
    )
    rows = sweep.check_patients(ctx, df, patients, fields)
    _encoding.check_settings(ctx, hashing, [fields])
    if ctx.conclude() or rows is None or out_path is None:
        return 1
    settled = _encoding.settle(cast("dict", fields), cast("dict", hashing))
    hashes = _hash.hashes_of(rows, cast("str", secret), settled)
    site_bundle = PprlFile({}, out_path, {Member.KEY: agent_keys()})
    _hash.write_hashes(
        out_path, hashes, provenance=provenance, link_key=site_bundle, inputs=inputs
    )
    return 0


def hash_both_sites(
    tmp_path: Path, fields: dict | None = None, secret: str | None = None
) -> list[int]:
    """Hash site_a's and site_b's records files, and return the two exit codes."""
    results = []
    for site in ("site_a", "site_b"):
        rc = hash_records(
            patients=records_name(site),
            secret=secret if secret is not None else SYNTH_SECRET,
            fields=fields if fields is not None else SYNTH_FIELDS,
            output=file_name("hashes", site),
            hashing=HASHING,
            provenance=provenance(site),
            folder=tmp_path,
        )
        results.append(rc)
    return results


def link_sites(
    folder: Path,
    threshold: float,
    *,
    sites: Sequence[str] = SITES,
    hashes: list[str] | None = None,
    outputs: list[str] | None = None,
    copied_to: str | None = None,
    workers: int | None = None,
) -> int:
    """Link ``sites``' hash files in ``folder`` as pprl link does.

    Write the link agent's private key and bundle first. Return the exit code.

    Link deletes the hash files. To keep them, name a new folder in ``folder`` as
    ``copied_to``. Link then runs there, on copies of them.
    """
    folder = Path(folder)
    if hashes is None:
        hashes = [file_name("hashes", site) for site in sites]
    if copied_to is not None:
        copies = folder / copied_to
        copies.mkdir()
        for name in hashes:
            shutil.copy(folder / name, copies)
        folder = copies
    write_link_keys(folder, sites)
    return _link.link(
        hashes=hashes,
        threshold=threshold,
        outputs=linkage_names(sites) if outputs is None else outputs,
        sites=list(sites),
        private_key=file_name("private_key", "link"),
        bundle=_coordinator_files.bundle_name("link"),
        provenance=provenance(),
        linkage_files=True,
        delete_key=False,
        folder=folder,
        workers=workers,
    )
