"""Search over thresholds and fields' shares for linkage settings.

uv run python -m tools.sweep <settings file>

A coordinator runs this on synthetic data, to choose a project's threshold
and its fields' shares. It hashes the patient files with each set of
shares, and links them at each threshold.
"""

import sys
from itertools import pairwise
from math import isnan, nan
from typing import TYPE_CHECKING, cast

import pandas as pd

from pprl_kit import _encoding, _hash, _link, _system, _wording
from pprl_kit import _messages as pprl_msg
from pprl_kit._bundles import new_secret
from pprl_kit._checks import ValidationContext
from pprl_kit._config import load_config
from pprl_kit._inputs import (
    HashFile,
    badly_written,
    check_columns,
    check_formats,
    check_input_csv,
    check_output,
    find_unhashed,
    prepared_fields,
)
from pprl_kit._io import (
    display_name,
    spreadsheet_rows,
    workspace,
    write_csv_frame,
)
from pprl_kit._log import silenced
from pprl_kit._messages import Kind, Label
from pprl_kit._progress import finish_progress, plan_steps, progress, step, stoppable
from pprl_kit._schema import check_fields, check_id_column, field_shares, field_types
from pprl_kit._shared import STUDY_ID, is_number, is_whole_number, paired
from pprl_kit._ui import note_user, ok_user, show

from . import messages as msg
from .metrics import count_true_pairs, density_stats, f1_score, precision_recall
from .running import run_tool

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# The steps of the bar. The sweep prepares first. Then, for each set of
# shares, it prepares again, hashes each site's records, and links them once
# for every threshold (see _planned). Each step's share of the bar is the
# number of pairs it compares, or the equivalent amount of time.
STEPS = ((msg.STEP_PREPARING, 1), (msg.STEP_LINKING, 99))

# The prefix of the result columns that hold each field's share.
SHARE = "share_"


PREPARING_PAIRS_PER_RECORD = 1_000
HASHING_PAIRS_PER_RECORD = 11_000


def _linking_pairs(sizes: list[int], thresholds: int) -> int:
    """Count the work of linking files of ``sizes`` at each of ``thresholds``.

    The work is in pairs compared, or the equivalent in time (see
    _link.sweep_work).
    """
    return sum(pairs for _, pairs in _link.sweep_work(sizes, thresholds))


def _site(i: int) -> str:
    """Make up a site's name for the ``i``th patient file."""
    return f"file_{i + 1}"


# Every key a sweep config may have.
SWEEP_KEYS = (
    "patients",
    "patient_id",
    "fields",
    "hashing",
    "thresholds",
    "output",
    "assessment",
    "workers",
)


def _is_share(value: object) -> bool:
    """Tell whether a config value is a number from 0 to 1.

    >>> [_is_share(v) for v in (0, 0.5, 1, 1.5, True)]
    [True, True, True, False, False]
    """
    return is_number(value) and 0 <= value <= 1


def _check_workers(ctx: ValidationContext, workers: object) -> int:
    """Check the number of worker processes.

    It must be a positive whole number, or absent, meaning all cores.
    """
    if workers is None:
        return _system.cpus()
    if is_whole_number(workers) and workers > 0:
        return workers
    ctx.fail(msg.Label.WORKERS, msg.WORKERS_INVALID(value=_wording.shown(workers)))
    return 1


def _threshold_problem(thresholds: object) -> str | None:
    """Check that ``thresholds`` is a list of numbers from 0 to 1.

    Return a message if it is not, or None if it is.

    >>> _threshold_problem([0.9, 0.95]) is None
    True
    >>> _threshold_problem([0.9, 1.5]).splitlines()[0]
    '`thresholds` should be a list of numbers from 0.0 to 1.0, but is [0.9, 1.5].'
    """
    if (
        isinstance(thresholds, list)
        and thresholds
        and all(_is_share(t) for t in thresholds)
    ):
        return None
    return msg.THRESHOLDS_INVALID(value=_wording.shown(thresholds))


# ---------------------------------------------------------------------------
# Config expansion
# ---------------------------------------------------------------------------


def _share_sets(ctx: ValidationContext, config: dict) -> list[dict] | None:
    """Check a sweep's `fields`, which is one set of shares or a list of them.

    Return the list, or None after recording the problems in ctx.

    Example config YAML:
        fields:
          - name: {type: text, share: 0.50, required_for_hashing: false}
            dob: {type: date, share: 0.50, required_for_hashing: false}
          - name: {type: text, share: 0.65, required_for_hashing: false}
            dob: {type: date, share: 0.35, required_for_hashing: false}
    """
    if "fields" not in config:  # Reported as a missing setting
        return None
    fields = config["fields"]
    share_sets = fields if isinstance(fields, list) and fields else [fields]
    if any(check_fields(ctx, each) is None for each in share_sets):
        return None
    return share_sets


def _format_schema_label(fields: dict) -> str:
    """Label a grid entry compactly by its shares."""
    return ", ".join(f"{name}={w}" for name, w in field_shares(fields).items())


# ---------------------------------------------------------------------------
# Shared sweep helpers
# ---------------------------------------------------------------------------


def _sweep_thresholds(
    hash_files: list[HashFile],
    thresholds: list[float],
    n: int | None,
    workers: int,
) -> list[dict]:
    """Link the hash files at each threshold and collect linkage metrics.

    The records are compared once, for every threshold (see
    _link.linked_at). The results are the same as from running link at
    each threshold.

    Parameters
    ----------
    hash_files : list of HashFile
        The hash files, as check_hash_files checked them.
    thresholds : list of float
        Thresholds to evaluate (will be sorted internally).
    n : int or None
        Ground-truth pair count. Enables precision/recall/f1 when set.
    workers : int
        The number of processes to compare records in.

    Returns
    -------
    list of dict
        Result dicts with keys: threshold, matches, and (if n is set)
        precision, recall, f1, tp, fp, fn.
    """
    thresholds = sorted(thresholds)
    sizes = [len(hash_file.hashes) for hash_file in hash_files]
    step(msg.STEP_LINKING)
    # The bar starts before the comparison, as link's does.
    steps = [
        (pprl_msg.STEP_READING_HASHES, 0),
        *_link.sweep_work(sizes, len(thresholds)),
    ]
    with silenced(), progress("link", steps):
        linked = _link.linked_at(hash_files, thresholds, workers)
    results = []
    for t, linkages in paired(thresholds, linked):
        match_count = linkages["group_id"].nunique()
        row = {
            "threshold": t,
            "matches": match_count,
        }

        if n is not None:
            pr = precision_recall(linkages, n)
            row.update(pr)
            row["f1"] = f1_score(pr["precision"], pr["recall"])

        results.append(row)

    return results


def _format_best_result(best: dict) -> str:
    """Format the threshold and shares of a best-result row for display."""
    shares = ", ".join(
        f"{key.removeprefix(SHARE)}={value:g}"
        for key, value in best.items()
        if key.startswith(SHARE) and not isnan(value)
    )
    return _wording.supplied(f"threshold={best['threshold']}, {shares}")


def _show_sweep_table(results: list[dict], *, assessment: bool) -> None:
    """Show a formatted table of sweep results."""
    threshold, matches, precision, recall = msg.SWEEP_TABLE_HEADINGS
    header = f"{threshold:<12} {matches:<10}"
    rule = f"{'-' * 12} {'-' * 10}"
    if assessment:
        header += f" {precision:<11} {recall:<10}"
        rule += f" {'-' * 11} {'-' * 10}"
    show(header.rstrip())
    show(rule)
    for row in results:
        line = f"{row['threshold']:<12.3f} {row['matches']:<10}"
        if assessment and "precision" in row:
            line += f" {row['precision']:<11.2%} {row['recall']:<10.2%}"
        show(line.rstrip())


def _finish_sweep(count: int, out_path: Path | None) -> None:
    """Show the closing line of a sweep."""
    if out_path is None:
        ok_user(msg.SWEPT(count=count))
    else:
        ok_user(msg.SWEPT_TO_FILE(count=count, output=display_name(out_path)))


# ---------------------------------------------------------------------------
# Sweep entry point
# ---------------------------------------------------------------------------


def sweep(config_path: str) -> int:
    """Run a search over linkage settings.

    For each set of shares, hash the patient files and measure their
    density. Then try each threshold and compute linkage quality metrics.

    Config YAML (see _share_sets):
        patients: ["site_a.csv", "site_b.csv"]
        patient_id: person_id
        fields:
          name: {type: text, share: 0.50, required_for_hashing: false}
          dob: {type: date, share: 0.25, required_for_hashing: false}
          city: {type: text, share: 0.25, required_for_hashing: false}
        hashing:
          bits: 1024
          fill: 0.5
          xor_folds: 0
          record_salt: null
        thresholds: [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
        output: sweep_results.csv
        assessment: true

    With ``assessment: true``, precision and recall treat the ``patient_id``
    column as the ground truth. Records at different sites with the same id
    are the same person. This holds for patient files that synth wrote with
    shared person ids.

    A sweep hashes with a new secret, and only in memory. The
    choice of secret does not affect how well records link.
    """
    config = load_config(config_path, SWEEP_KEYS)
    if isinstance(config, int):
        return config
    return _run_sweep(config, workspace())


# ---------------------------------------------------------------------------
# Search over shares with re-hashing
# ---------------------------------------------------------------------------


def _check_hashed(
    ctx: ValidationContext, config: dict
) -> tuple[list[dict] | None, bool]:
    """Check the settings that say how a sweep hashes, written as in project.yml.

    Return the sets of fields (see _share_sets), and whether `patient_id` is
    usable. Every setting that the config leaves out is reported.
    """
    for key in ("patient_id", "fields", "hashing", "assessment"):
        if key not in config:
            ctx.fail(msg.Label.SETTINGS, msg.SWEEP_MISSING_KEY(key=key))
    grid = _share_sets(ctx, config)
    if "hashing" in config:
        _encoding.check_settings(ctx, config["hashing"], grid or [])
    id_ok = "patient_id" in config and all(
        check_id_column(ctx, config["patient_id"], each) for each in (grid or [None])
    )
    return grid, id_ok


def _check_assessment(ctx: ValidationContext, value: object) -> bool | None:
    """Return `assessment`, or None after recording that it is not true or false."""
    if isinstance(value, bool):
        return value
    ctx.fail(
        msg.Label.ASSESSMENT,
        msg.CONFIG_NOT_TRUE_FALSE(key="assessment", value=_wording.shown(value)),
    )
    return None


def _check_grid_config(ctx: ValidationContext, config: dict, folder: Path) -> tuple:
    """Check every setting and input file of a sweep, recording problems in ctx.

    The patient files are checked the same way hash checks them, except that
    extra columns are allowed, since only the schema's fields are hashed.
    This way hashing cannot fail once the sweep has started. Each patient
    file is read here, once, and its rows are returned for the sweep to use,
    or None for a file that failed.
    """
    patients = config.get("patients")
    if not (isinstance(patients, list) and len(patients) > 1):
        ctx.fail(
            msg.Label.SETTINGS,
            msg.SWEEP_PATIENTS_NOT_LIST(value=_wording.shown(patients)),
        )
        patients = []
    problem = _threshold_problem(config.get("thresholds"))
    if problem:
        ctx.fail(msg.Label.THRESHOLDS, problem)
    assessment = None
    if "assessment" in config:
        assessment = _check_assessment(ctx, config["assessment"])
    workers = _check_workers(ctx, config.get("workers"))
    grid, id_ok = _check_hashed(ctx, config)

    out_path = None
    if config.get("output") is not None:
        out_path = check_output(
            ctx, Label.OUTPUT_FILE, "output", config["output"], folder
        )

    frames = []
    if grid and id_ok:
        for p in patients:
            _, df = check_input_csv(
                ctx,
                (Label.PATIENTS_FILE, Label.PATIENTS_CONTENT),
                "patients",
                Kind.PATIENTS,
                p,
                folder=folder,
                supplied=False,
            )
            frames.append(df)
            for fields in grid:
                check_patients(
                    ctx,
                    df,
                    p,
                    fields,
                    id_column=config["patient_id"],
                    allow_unhashed=True,
                )
    return frames, grid, assessment, workers, out_path


def check_patients(
    ctx: ValidationContext,
    df: pd.DataFrame | None,
    name: str | None,
    fields: object,
    *,
    id_column: str = STUDY_ID,
    allow_unhashed: bool = False,
) -> pd.DataFrame | None:
    """Check the rows of a synthetic patient file named ``name``, and the fields.

    ``df`` is None if the file could not be read.

    The rows must have the columns study_id and the fields, and any other
    column is left out. ``id_column`` allows an id column other than
    study_id. Rows that pprl hash would not hash (see Unhashed) are an
    error, unless ``allow_unhashed`` is set and other rows remain.

    Return the rows ready to hash, or None if anything failed.
    """
    types = check_fields(ctx, fields)
    if df is not None and len(df) == 0:
        ctx.fail(Label.PATIENTS_CONTENT, pprl_msg.FILE_NO_ROWS(name=name))
        df = None

    if df is None:
        return None
    columns_ok = types is not None and check_columns(
        ctx, Label.COLUMNS, df, [id_column, *types], name
    )
    if id_column in df.columns:
        _check_ids(ctx, df, name, id_column)
    if types is None:
        return None
    check_formats(ctx, df, types, name, msg.BAD_FORMAT)
    if not columns_ok:
        return None
    prepared = prepared_fields(df, types)
    unhashed = find_unhashed(prepared, cast("dict", fields)).rows
    if unhashed.all() if allow_unhashed else unhashed.any():
        ctx.fail(
            Label.IDENTIFIERS,
            msg.NO_IDENTIFIERS(
                name=name,
                count=int(unhashed.sum()),
                rows=spreadsheet_rows(df.index[unhashed]),
            ),
        )
    if ctx.has_failures:
        return None
    ids = df[[id_column]].rename(columns={id_column: STUDY_ID})
    return pd.concat([ids, prepared], axis="columns")


def _check_ids(
    ctx: ValidationContext, df: pd.DataFrame, name: str | None, column: str
) -> None:
    """Check that every id in ``column`` has no surrounding spaces and is unique.

    Each offending row is listed by its row number, never by its id.
    """
    ids = df[column]
    bad = badly_written(ids)
    if bad.any():
        ctx.fail(
            Label.IDS,
            msg.IDS_INVALID(
                column=column,
                name=name,
                count=int(bad.sum()),
                rows=spreadsheet_rows(df.index[bad]),
            ),
        )
    counts = ids[~bad].value_counts()
    repeated = counts[counts > 1].index
    if len(repeated):
        ctx.fail(
            Label.IDS,
            msg.DUPLICATE_IDS(
                column=column,
                name=name,
                count=len(repeated),
                rows=spreadsheet_rows(df.index[ids.isin(repeated) & ~bad]),
            ),
        )


def _planned(sizes: list[int], share_sets: int, thresholds: int) -> list:
    """Plan a sweep's remaining steps, once it has read its patient files."""
    records = sum(sizes)
    return [
        (msg.STEP_PREPARING, PREPARING_PAIRS_PER_RECORD * records),
        *((pprl_msg.STEP_HASHING, HASHING_PAIRS_PER_RECORD * size) for size in sizes),
        (msg.STEP_LINKING, _linking_pairs(sizes, thresholds)),
    ] * share_sets


def _run_sweep(config: dict, folder: Path) -> int:
    """Search over sets of shares, re-hashing for each set."""
    ctx = ValidationContext()
    frames, grid, assessment, workers, out_path = _check_grid_config(
        ctx, config, folder
    )
    if ctx.conclude():
        return 1
    # A file is None only after a failure, which conclude has reported.
    patients = [df for df in frames if df is not None]
    if len(patients) != len(frames):
        raise AssertionError
    sizes = [len(df) for df in patients]
    plan_steps(_planned(sizes, len(grid), len(config["thresholds"])))
    stoppable("link", _link.comparisons(sizes) * len(grid))
    secret = new_secret()
    thresholds = sorted(config["thresholds"])
    id_column = config["patient_id"]

    n = None
    if assessment:
        n = count_true_pairs(patients, id_column)

    results = []
    for index, fields in enumerate(grid, 1):
        place = {
            "index": index,
            "total": len(grid),
            "label": _wording.supplied(_format_schema_label(fields)),
        }
        step(msg.STEP_PREPARING)
        hash_files = _hashed(patients, id_column, secret, fields, config["hashing"])
        row_base = (
            _schema_columns(fields)
            | _folded_columns(config["hashing"])
            | _density_columns(hash_files)
        )
        threshold_results = _sweep_thresholds(hash_files, thresholds, n, workers)

        _add_marginal_rates(threshold_results)
        results.extend(row_base | row for row in threshold_results)
        if assessment:
            best_f1 = max(r["f1"] for r in threshold_results)
            note_user(msg.SWEEP_CONFIG_BEST_F1(f1=best_f1, **place))
        else:
            note_user(msg.SWEEP_CONFIG_DONE(**place))

    if out_path is not None:
        _write_grid_results(results, out_path)
    finish_progress()
    show()
    _report_best(results, assessment=assessment)
    _finish_sweep(len(thresholds) * len(grid), out_path)
    return 0


def _hashed(
    patients: list[pd.DataFrame],
    id_column: str,
    secret: str,
    fields: dict,
    hashing: dict,
) -> list[HashFile]:
    """Hash each patient file's rows for one grid entry, in memory.

    ``patients`` holds each file's rows, as the checks read them. Hashing
    uses the grid entry's shares and the ``hashing`` settings.
    Use the file's ids as study_ids, so the assessment can compare them.
    Leave out the rows that pprl hash would not hash. The
    assessment counts their matches as missed, so it shows what a required
    field costs.
    """
    settled = _encoding.settle(fields, hashing)
    types = field_types(fields)
    ready = []
    for patient_rows in patients:
        prepared = prepared_fields(patient_rows, types)
        kept = ~find_unhashed(prepared, fields).rows
        ids = patient_rows[id_column].rename(STUDY_ID)
        rows = pd.concat([ids, prepared], axis="columns")[kept]
        ready.append(rows.reset_index(drop=True))
    hash_files = []
    for i, rows in enumerate(ready):
        step(pprl_msg.STEP_HASHING, len(rows))
        hashes = _hash.hash_all(rows, secret, settled)
        hash_files.append(HashFile(None, _site(i), rows[[STUDY_ID]], hashes))
    return hash_files


def _schema_columns(fields: dict) -> dict:
    """Put a grid entry's shares in the first columns of its result rows."""
    return {f"{SHARE}{name}": w for name, w in field_shares(fields).items()}


def _folded_columns(hashing: dict) -> dict:
    """Give the hashes' length once folded, and the share a full record sets.

    These describe the hashes that link compares. The hashing settings
    describe them before folding.
    """
    length, share = _encoding.after_folding(hashing)
    return {"compared_bits": length, "expected_density": share}


def _density_columns(hash_files: list[HashFile]) -> dict:
    """Measure the density of a grid entry's hashes, as result columns.

    The density covers all of the entry's files together.
    """
    density = density_stats([h for hash_file in hash_files for h in hash_file.hashes])
    return {
        "density_mean": density["density_mean"],
        "density_min": density["density_min"],
        "density_max": density["density_max"],
    }


def _add_marginal_rates(threshold_results: list[dict]) -> None:
    """Add each threshold's marginal match rate to its row.

    The rate is the number of matches lost per unit of threshold between this
    threshold and the next (a finite difference). The last row gets NaN.
    """
    for row, following in pairwise(threshold_results):
        dt = following["threshold"] - row["threshold"]
        lost = row.get("matches", 0) - following.get("matches", 0)
        row["marginal_match_rate"] = lost / dt if dt > 0 else nan
    if threshold_results:
        threshold_results[-1]["marginal_match_rate"] = nan


def _write_grid_results(results: list[dict], out_path: Path) -> None:
    """Write a sweep's result rows to the CSV file ``out_path``."""
    results_df = pd.DataFrame(results)
    schema_cols = [c for c in results_df.columns if c.startswith(SHARE)]
    linkage_cols = ["threshold", "matches", "precision", "recall", "f1"]
    security_cols = [
        "compared_bits",
        "expected_density",
        "density_mean",
        "density_min",
        "density_max",
    ]
    signal_cols = ["marginal_match_rate"]
    desired_order = schema_cols + linkage_cols + security_cols + signal_cols
    ordered_cols = [c for c in desired_order if c in results_df.columns]
    write_csv_frame(results_df[ordered_cols], out_path)


def _report_best(results: list[dict], *, assessment: bool) -> None:
    """Show the best of a sweep's results.

    With an assessment, the best result has the highest F1. Without one, it
    is the result that the marginal match rate suggests.
    """
    if assessment:
        best = max(results, key=lambda r: r["f1"])
        ok_user(
            msg.SWEEP_BEST(
                f1=best["f1"],
                precision=best["precision"],
                recall=best["recall"],
                settings=_format_best_result(best),
            )
        )
    else:
        rated = [r for r in results if not isnan(r["marginal_match_rate"])]
        if rated:  # A suggestion needs at least two thresholds.
            best = max(rated, key=lambda r: r["marginal_match_rate"])
            ok_user(
                msg.SWEEP_SUGGESTED(
                    settings=_format_best_result(best),
                    matches=int(best["matches"]),
                )
            )


def main(argv: Sequence[str]) -> int:
    """Run sweep on the settings file ``argv`` names, and return the exit code."""
    return run_tool("sweep", argv, STEPS, sweep)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
