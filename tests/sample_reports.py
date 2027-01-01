"""Write a set of sample final reports, to review what pprl report shows.

    uv run python -m tests.sample_reports                every sample
    uv run python -m tests.sample_reports salted folded  only these

Each sample is a whole project, run on synthetic patients, so its counts are real ones.
The reports go in build/reports/, in place of those from the run before.
"""

import argparse
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from pprl_kit._files import REPORT
from tests.helpers.paths import SOURCE_ROOT
from tests.helpers.project import (
    HASHING,
    PROJECT_SETTINGS,
    SYNTH_FIELDS,
    as_linkage_report,
    with_sites,
)
from tests.helpers.workspaces import run_in
from tests.project_flow import Flow, walk
from tests.test_guides import combined

REPORTS = SOURCE_ROOT / "build" / "reports"
SITES = ["site_a", "site_b", "site_c"]
WORKERS = 4  # Projects to run at once
TABLES = {
    "scores": {
        "primary_key": ["person_id"],
        "keep": [{"not_empty": "score"}],
        "columns": {"score": {"prefer": [{"highest": "score"}]}},
    }
}
BASE = PROJECT_SETTINGS | with_sites(SITES) | {"tables": TABLES}


@dataclass(frozen=True)
class Sample:
    """A project to report on.

    ``shows`` says what to look for. The receipts of the participants in ``lost`` never
    reach the coordinator.
    """

    shows: str
    settings: dict
    lost: list[str] = field(default_factory=list)


def _fields(shares: dict[str, float], required: tuple[str, ...] = ()) -> dict:
    return {
        name: SYNTH_FIELDS[name]
        | {"share": share, "required_for_hashing": name in required}
        for name, share in shares.items()
    }


def _linked_at(threshold: float, **changed: object) -> dict:
    return BASE | {"linkage": {"threshold": threshold}} | changed


SAMPLES = {
    "typical": Sample("three sites with no folds or salt", _linked_at(0.85)),
    "salted": Sample(
        "a salt and required fields",
        _linked_at(
            0.85,
            fields=_fields(
                {"name": 0.4, "city": 0.1, "state": 0.05, "zip": 0.2, "dob": 0.25},
                required=("name", "zip"),
            ),
            hashing=HASHING | {"record_salt": {"field": "zip", "length": 3}},
        ),
    ),
    "folded": Sample(
        "two folds",
        _linked_at(0.7, hashing=HASHING | {"bits": 4096, "fill": 0.2, "xor_folds": 2}),
    ),
    "many_folds": Sample(
        "more folds than the diagram draws",
        _linked_at(
            0.7, hashing=HASHING | {"bits": 16_384, "fill": 0.05, "xor_folds": 4}
        ),
    ),
    "narrow_fields": Sample(
        "fields too narrow for their names",
        _linked_at(
            0.85,
            fields=_fields(
                {"name": 0.6, "city": 0.02, "state": 0.02, "zip": 0.02, "dob": 0.34}
            ),
        ),
    ),
    "low_threshold": Sample("a very low threshold", _linked_at(0.65)),
    "linkage_report": Sample(
        "a linkage-only protocol",
        as_linkage_report(_linked_at(0.85)),
    ),
    "combined_roles": Sample(
        "participants with several roles",
        combined(_linked_at(0.85), "coordinator and site, merge and recipient")
        | {"waive_role_separation": True},
    ),
    "lost_receipts": Sample(
        "receipts that were not received",
        _linked_at(0.85),
        lost=["link", "site_b"],
    ),
}


def _scenario() -> dict:
    """Return synthetic patients who are at one, two or three sites, with typos."""
    pairs = [SITES[:2], SITES[1:], [SITES[0], SITES[2]]]
    return {
        "seed": "sample reports",
        "sites": SITES,
        "outputs": ["patients"],
        "generated_individuals": [
            {"sites": SITES, "count": 400},
            *({"sites": pair, "count": 150} for pair in pairs),
            *({"sites": [site], "count": 400} for site in SITES),
        ],
        "pii": {
            "name": {"typos": {"rate": 0.1, "max_edits": 1}},
            "address": {"typos": {"rate": 0.1, "max_edits": 1}},
        },
    }


def _run(folder: Path, argv: list[str], answers: str) -> str:
    """Run a command that must succeed."""
    code, output = run_in(folder, argv, answers)
    assert code == 0, f"{' '.join(argv)} in {folder.name}:\n{output}"
    return output


def write(name: str, reports: Path) -> Path:
    """Run the project of the sample ``name``, and save its report in ``reports``."""
    sample = SAMPLES[name]
    settings = sample.settings | {"name": f"Sample report: {name}"}
    with tempfile.TemporaryDirectory() as made:
        folder = Path(made)

        def transfer(sender: str, path: Path, receiver: str, save: bool) -> None:  # noqa: FBT001 (as Flow calls it)
            lost = sender in sample.lost and ".receipt" in path.name
            if save and not lost:
                shutil.copy(path, folder / receiver)

        flow = Flow(folder=folder, settings=settings, run=_run, transfer=transfer)
        for step in walk(flow, _scenario()):
            if step.name == "report":
                break
        reports.mkdir(parents=True, exist_ok=True)
        saved = reports / f"{name}.pdf"
        shutil.copyfile(flow.workspace(flow.coordinator) / REPORT, saved)
    return saved


def main(argv: list[str] | None = None) -> int:
    """Write the samples named on the command line, or every sample."""
    parser = argparse.ArgumentParser(prog="python -m tests.sample_reports")
    parser.add_argument("names", nargs="*", metavar="NAME", help=", ".join(SAMPLES))
    names = parser.parse_args(argv).names or list(SAMPLES)
    if unknown := [name for name in names if name not in SAMPLES]:
        parser.error(
            f"no sample {', '.join(unknown)}; choose from {', '.join(SAMPLES)}"
        )
    failed = False
    with ProcessPoolExecutor(WORKERS) as pool:
        running = {pool.submit(write, name, REPORTS): name for name in names}
        for done in as_completed(running):
            name = running[done]
            if problem := done.exception():
                failed = True
                print(f"{name} failed: {problem}", file=sys.stderr)
            else:
                saved = done.result().relative_to(SOURCE_ROOT).as_posix()
                print(f"{saved}: {SAMPLES[name].shows}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
