"""Link synthetic data with many settings, to help choose a threshold and shares.

uv run python -m tools.sweep <settings file>

A sweep hashes the patient files with each set of shares, and links them at each
threshold.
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

# The steps of the progress bar, until the patient files are read and the rest can be
# planned. Each has the number of pairs it compares, or that take as long.
STEPS = ((msg.STEP_PREPARING, 1), (msg.STEP_LINKING, 99))

# The prefix of the result columns that hold each field's share.
SHARE = "share_"

# How many pairs link compares in the time that it takes to prepare, or to hash, one
# record.
PREPARING_PAIRS_PER_RECORD = 1_000
HASHING_PAIRS_PER_RECORD = 11_000


def _linking_pairs(sizes: list[int], thresholds: int) -> int:
    """Count the pairs compared to link files of ``sizes``, or that take as long."""
    return sum(pairs for _, pairs in _link.sweep_work(sizes, thresholds))


def _site(i: int) -> str:
    """Make up a site's name for the ``i``th patient file."""
    return f"file_{i + 1}"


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
    """Check `workers`, and return it, or the number of processors if it is absent."""
    if workers is None:
        return _system.cpus()
    if is_whole_number(workers) and workers > 0:
        return workers
    ctx.fail(msg.Label.WORKERS, msg.WORKERS_INVALID(value=_wording.shown(workers)))
    return 1


def _threshold_problem(thresholds: object) -> str | None:
    """Return a message if ``thresholds`` is not a list of numbers from 0 to 1.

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
# Settings
# ---------------------------------------------------------------------------


def _share_sets(ctx: ValidationContext, config: dict) -> list[dict] | None:
    """Check a sweep's `fields`, which is one set of shares or a list of them.

    Return the list, or None after reporting the problems. For example:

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


def _share_label(fields: dict) -> str:
    """Name a set of fields by its shares, such as name=0.5, dob=0.5."""
    return ", ".join(f"{name}={share}" for name, share in field_shares(fields).items())


# ---------------------------------------------------------------------------
# Linking and showing results
# ---------------------------------------------------------------------------


def _linked_results(
    hash_files: list[HashFile],
    thresholds: list[float],
    true_pairs: int | None,
    workers: int,
) -> list[dict]:
    """Link the hash files at each threshold, and return a row of results for each.

    The records are compared once for every threshold. The results are the same as from
    linking at each one. If the number of ``true_pairs`` is known, each row also has the
    linkage's precision, recall and F1.
    """
    thresholds = sorted(thresholds)
    sizes = [len(hash_file.hashes) for hash_file in hash_files]
    step(msg.STEP_LINKING)
    steps = [
        (pprl_msg.STEP_READING_HASHES, 0),
        *_link.sweep_work(sizes, len(thresholds)),
    ]
    with silenced(), progress("link", steps):
        linked = _link.linked_at(hash_files, thresholds, workers)
    results = []
    for threshold, linkages in paired(thresholds, linked):
        row = {"threshold": threshold, "matches": linkages["group_id"].nunique()}

        if true_pairs is not None:
            quality = precision_recall(linkages, true_pairs)
            row.update(quality)
            row["f1"] = f1_score(quality["precision"], quality["recall"])

        results.append(row)

    return results


def _shown_settings(best: dict) -> str:
    """Write the threshold and the shares of a row of results, to show them."""
    shares = ", ".join(
        f"{key.removeprefix(SHARE)}={value:g}"
        for key, value in best.items()
        if key.startswith(SHARE) and not isnan(value)
    )
    return _wording.supplied(f"threshold={best['threshold']}, {shares}")


def _finish_sweep(count: int, out_path: Path | None) -> None:
    """Show the closing line of a sweep."""
    if out_path is None:
        ok_user(msg.SWEPT(count=count))
    else:
        ok_user(msg.SWEPT_TO_FILE(count=count, output=display_name(out_path)))


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------


def sweep(config_path: str) -> int:
    """Link the patient files with every combination of shares and threshold.

    The settings file is, for example:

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

    ``fields`` can also be a list, with one item for each set of shares.

    With ``assessment: true``, records at different sites with the same ``patient_id``
    must be of the same person, as in patient files that synth wrote with shared person
    ids. Precision and recall depend on it.

    A sweep makes a new secret, and keeps its hashes only in memory. The choice of
    secret does not affect how well records link.
    """
    config = load_config(config_path, SWEEP_KEYS)
    if isinstance(config, int):
        return config
    return _run_sweep(config, workspace())


# ---------------------------------------------------------------------------
# Steps of a sweep
# ---------------------------------------------------------------------------


def _check_hashed(
    ctx: ValidationContext, config: dict
) -> tuple[list[dict] | None, bool]:
    """Check the settings that say how to hash, which are as in project.yml.

    Return the sets of fields, and whether `patient_id` can be used.
    """
    for key in ("patient_id", "fields", "hashing", "assessment"):
        if key not in config:
            ctx.fail(msg.Label.SETTINGS, msg.SWEEP_MISSING_KEY(key=key))
    share_sets = _share_sets(ctx, config)
    if "hashing" in config:
        _encoding.check_settings(ctx, config["hashing"], share_sets or [])
    id_ok = "patient_id" in config and all(
        check_id_column(ctx, config["patient_id"], each)
        for each in (share_sets or [None])
    )
    return share_sets, id_ok


def _check_assessment(ctx: ValidationContext, value: object) -> bool | None:
    """Return `assessment`, or None after reporting that it is not true or false."""
    if isinstance(value, bool):
        return value
    ctx.fail(
        msg.Label.ASSESSMENT,
        msg.CONFIG_NOT_TRUE_FALSE(key="assessment", value=_wording.shown(value)),
    )
    return None


def _check_config(ctx: ValidationContext, config: dict, folder: Path) -> tuple:
    """Check every setting and patient file, so that hashing cannot fail later.

    A patient file may have columns that are not fields. Return its rows, or None in
    their place if it has a problem, so that no file is read twice.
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
    share_sets, id_ok = _check_hashed(ctx, config)

    out_path = None
    if config.get("output") is not None:
        out_path = check_output(
            ctx, Label.OUTPUT_FILE, "output", config["output"], folder
        )

    frames = []
    if share_sets and id_ok:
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
            for fields in share_sets:
                check_patients(
                    ctx,
                    df,
                    p,
                    fields,
                    id_column=config["patient_id"],
                    allow_unhashed=True,
                )
    return frames, share_sets, assessment, workers, out_path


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

    ``df`` is None if the file could not be read. A row that pprl hash would not hash is
    a problem, unless ``allow_unhashed`` is set and other rows remain.

    Return the ids, as study_ids, and the fields, ready to hash. Any other column is
    left out. Return None if there was a problem.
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
    """Check that every id is unique, and has no spaces around it.

    Messages list the rows by number, and never show an id.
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
    """Plan the rest of the progress bar, from the number of rows in each file."""
    records = sum(sizes)
    return [
        (msg.STEP_PREPARING, PREPARING_PAIRS_PER_RECORD * records),
        *((pprl_msg.STEP_HASHING, HASHING_PAIRS_PER_RECORD * size) for size in sizes),
        (msg.STEP_LINKING, _linking_pairs(sizes, thresholds)),
    ] * share_sets


def _run_sweep(config: dict, folder: Path) -> int:
    """Check the settings and files, and then hash and link with each set of shares."""
    ctx = ValidationContext()
    frames, share_sets, assessment, workers, out_path = _check_config(
        ctx, config, folder
    )
    if ctx.conclude():
        return 1
    # A file is None only after a failure, which conclude has reported.
    patients = [df for df in frames if df is not None]
    if len(patients) != len(frames):
        raise AssertionError
    sizes = [len(df) for df in patients]
    plan_steps(_planned(sizes, len(share_sets), len(config["thresholds"])))
    stoppable("link", _link.comparisons(sizes) * len(share_sets))
    secret = new_secret()
    thresholds = sorted(config["thresholds"])
    id_column = config["patient_id"]

    true_pairs = count_true_pairs(patients, id_column) if assessment else None

    results = []
    for index, fields in enumerate(share_sets, 1):
        place = {
            "index": index,
            "total": len(share_sets),
            "label": _wording.supplied(_share_label(fields)),
        }
        step(msg.STEP_PREPARING)
        hash_files = _hashed(patients, id_column, secret, fields, config["hashing"])
        row_base = (
            _share_columns(fields)
            | _folding_columns(config["hashing"])
            | _density_columns(hash_files)
        )
        threshold_results = _linked_results(hash_files, thresholds, true_pairs, workers)

        _add_marginal_rates(threshold_results)
        results.extend(row_base | row for row in threshold_results)
        if assessment:
            best_f1 = max(r["f1"] for r in threshold_results)
            note_user(msg.SWEEP_CONFIG_BEST_F1(f1=best_f1, **place))
        else:
            note_user(msg.SWEEP_CONFIG_DONE(**place))

    if out_path is not None:
        _write_results(results, out_path)
    finish_progress()
    show()
    _report_best(results, assessment=assessment)
    _finish_sweep(len(thresholds) * len(share_sets), out_path)
    return 0


def _hashed(
    patients: list[pd.DataFrame],
    id_column: str,
    secret: str,
    fields: dict,
    hashing: dict,
) -> list[HashFile]:
    """Hash each patient file's rows with one set of fields, in memory.

    The file's ids become study_ids, so that the assessment can compare them. Rows that
    pprl hash would not hash are left out. The assessment counts their matches as
    missed, so it shows what a required field costs.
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


def _share_columns(fields: dict) -> dict:
    """Return the result columns that hold each field's share."""
    return {f"{SHARE}{name}": share for name, share in field_shares(fields).items()}


def _folding_columns(hashing: dict) -> dict:
    """Return the length of the hashes that link compares, and a full record's density.

    The hashing settings give both as they are before folding.
    """
    length, share = _encoding.after_folding(hashing)
    return {"compared_bits": length, "expected_density": share}


def _density_columns(hash_files: list[HashFile]) -> dict:
    """Return the density of every file's hashes together, as result columns."""
    density = density_stats([h for hash_file in hash_files for h in hash_file.hashes])
    return {
        "density_mean": density["density_mean"],
        "density_min": density["density_min"],
        "density_max": density["density_max"],
    }


def _add_marginal_rates(threshold_results: list[dict]) -> None:
    """Add to each row how many matches are lost per unit of threshold, up to the next.

    The last threshold has no next one, so its rate is NaN.
    """
    for row, following in pairwise(threshold_results):
        dt = following["threshold"] - row["threshold"]
        lost = row.get("matches", 0) - following.get("matches", 0)
        row["marginal_match_rate"] = lost / dt if dt > 0 else nan
    if threshold_results:
        threshold_results[-1]["marginal_match_rate"] = nan


def _write_results(results: list[dict], out_path: Path) -> None:
    """Write the rows of results to the CSV file ``out_path``."""
    results_df = pd.DataFrame(results)
    share_cols = [c for c in results_df.columns if c.startswith(SHARE)]
    linkage_cols = ["threshold", "matches", "precision", "recall", "f1"]
    security_cols = [
        "compared_bits",
        "expected_density",
        "density_mean",
        "density_min",
        "density_max",
    ]
    signal_cols = ["marginal_match_rate"]
    desired_order = share_cols + linkage_cols + security_cols + signal_cols
    ordered_cols = [c for c in desired_order if c in results_df.columns]
    write_csv_frame(results_df[ordered_cols], out_path)


def _report_best(results: list[dict], *, assessment: bool) -> None:
    """Show the result with the highest F1, or suggest one if there is no assessment.

    The suggested threshold is the one above which matches are lost fastest.
    """
    if assessment:
        best = max(results, key=lambda r: r["f1"])
        ok_user(
            msg.SWEEP_BEST(
                f1=best["f1"],
                precision=best["precision"],
                recall=best["recall"],
                settings=_shown_settings(best),
            )
        )
    else:
        rated = [r for r in results if not isnan(r["marginal_match_rate"])]
        if rated:  # A suggestion needs at least two thresholds.
            best = max(rated, key=lambda r: r["marginal_match_rate"])
            ok_user(
                msg.SWEEP_SUGGESTED(
                    settings=_shown_settings(best),
                    matches=int(best["matches"]),
                )
            )


def main(argv: Sequence[str]) -> int:
    """Run sweep on the settings file ``argv`` names, and return the exit code."""
    return run_tool("sweep", argv, STEPS, sweep)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
