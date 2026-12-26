"""Run ``pprl link``: link every site's hashes into groups, one group per patient.

Each group gets a random group id, and so does each record that links to
no other. In a merged dataset project, link writes a linkage file for each
site, which gives each of the site's study_ids its group id (see
``_write_linkages``). In a linkage report project it writes none: what it
found goes to the log alone, in the linkage summary, for the report. Each site's hash
file is locked to the link agent's public key, and link unlocks it with the
link agent's private key. Link locks each site's linkage file to that
site's public key, from the link agent's bundle.

Link deletes the hash files once it has finished. For a
link agent who is also the merge agent, it deletes the link agent's private
key too, so that no copy of a hash file left by mistake can be opened once
the sites' tables arrive. It records the key's fingerprint in the run's
data line, so that the receipt still names the workspace's key.

The command checks all of its inputs before it writes any output. It reads
and writes every file in one ``folder``, the workspace.
"""

import contextlib
from array import array
from dataclasses import dataclass
from functools import partial
from itertools import combinations, permutations, repeat
from multiprocessing import shared_memory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import (
    _encoding,
    _histogram,
    _locking,
    _quality,
    _system,
    _wording,
)
from . import _messages as msg
from ._checks import ValidationContext
from ._inputs import (
    check_hash_files,
    check_output,
    check_pprl_input,
    checked_hash_files,
    delete_spent,
    opened_bundle,
)
from ._io import display_name, for_writing_together
from ._log import fact
from ._messages import Label
from ._progress import advance, finish_progress, plan_steps, step, stoppable
from ._settings import check_number_in_range
from ._shared import GROUP_ID, STUDY_ID, Role, paired, present
from ._ui import logged_only, note_user, ok_user, show
from ._workers import worker_pool
from .derived.data61.anonlink import probabilistic_greedy_solve, split_to_chunks

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from bitarray import bitarray

    from ._inputs import HashFile
    from ._pprl_file import PprlFile

# Linkage compares each record with every record in the other files, in
# chunks of about CHUNK_COMPARISONS comparisons. When the total reaches
# PARALLEL_MIN_COMPARISONS, the chunks run in worker processes. Starting the
# workers takes about a second, so this only saves time at roughly 17,000
# records per site (with two sites). The results are the same either way.
PARALLEL_MIN_COMPARISONS = 300_000_000
CHUNK_COMPARISONS = 25_000_000

# The time that grouping and writing take per record, expressed as the
# number of pairs that could be compared in the same time. Measured at
# 100,000 records per site on 8 cores.
GROUPING_PAIRS_PER_RECORD = 2_800
WRITING_PAIRS_PER_RECORD = 350

# In a worker process, the shared memory that holds the hashes. Keeping it
# here keeps the worker attached.
_attached: shared_memory.SharedMemory | None = None


def _layout(hashes: list[list[bitarray]]) -> tuple[list[int], int]:
    """Return the files' sizes and the number of bytes in each hash.

    Every hash has the same length, which is a whole number of bytes (see
    check_hash_files).
    """
    sizes = [len(h) for h in hashes]
    nbytes = next((len(h[0]) // 8 for h in hashes if h), 0)
    return sizes, nbytes


def _rows(
    buffer: memoryview | bytearray | None, sizes: list[int], nbytes: int
) -> np.ndarray:
    """View ``buffer`` as one row of bytes for each hash in every file."""
    return np.ndarray((sum(sizes), nbytes), np.int8, buffer)


def _fill_rows(hashes: list[list[bitarray]], rows: np.ndarray) -> None:
    """Write each file's hashes into ``rows``, one file after the other.

    Each row holds the bytes of one bitarray.
    """
    start = 0
    for h in hashes:
        rows[start : start + len(h)] = np.frombuffer(b"".join(h), np.int8).reshape(
            len(h), rows.shape[1]
        )
        start += len(h)


def _datasets_of(rows: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    """Return each file's part of ``rows``, which holds every file's hashes."""
    datasets, start = [], 0
    for size in sizes:
        datasets.append(rows[start : start + size])
        start += size
    return datasets


def _hashes_in_process(hashes: list[list[bitarray]]) -> list[np.ndarray]:
    """Pack each file's hashes in this process (see _datasets_of)."""
    sizes, nbytes = _layout(hashes)
    # pragma: no mutate start, every byte is written, so numpy may make the buffer
    rows = _rows(bytearray(sum(sizes) * nbytes), sizes, nbytes)
    # pragma: no mutate end
    _fill_rows(hashes, rows)
    return _datasets_of(rows, sizes)


@contextlib.contextmanager
def _shared_hashes(
    hashes: list[list[bitarray]],
) -> Generator[tuple[str, list[int], int]]:
    """Pack each file's hashes into shared memory for the worker processes.

    Each worker attaches to the memory once, instead of receiving a copy of
    the hashes with every chunk. Yield (name, sizes, nbytes) for
    _attach_hashes.
    """
    sizes, nbytes = _layout(hashes)
    memory = shared_memory.SharedMemory(create=True, size=max(1, sum(sizes) * nbytes))
    try:
        _fill_rows(hashes, _rows(memory.buf, sizes, nbytes))
        yield memory.name, sizes, nbytes
    finally:
        memory.close()
        memory.unlink()


def _attach_hashes(name: str, sizes: list[int], nbytes: int) -> list:
    """Attach a worker process to the hashes that the main process shares.

    See _shared_hashes. Return the hashes as _datasets_of does. The worker
    stays attached until it stops.
    """
    global _attached  # noqa: PLW0603 (set once per worker process, as it starts)
    # track=False, because the main process frees the memory, not each worker.
    _attached = shared_memory.SharedMemory(name, track=False)
    return _datasets_of(_rows(_attached.buf, sizes, nbytes), sizes)


def comparisons(sizes: list[int]) -> int:
    """Count the pairs of records that a linkage of files of ``sizes`` compares.

    Each record is compared with every record in the other files.

    >>> comparisons([3, 4, 5])
    47
    """
    return sum(a * b for a, b in combinations(sizes, 2))


def _sampled_pairs(sizes: list[int]) -> int:
    """Count the pairs compared when finding the sample's best scores."""
    return sum(min(a, _quality.SAMPLE) * b for a, b in permutations(sizes, 2))


def work(sizes: list[int], *, writing: bool) -> list:
    """List the steps link takes after reading files of ``sizes``.

    Each step is (words, pairs compared or the equivalent in time). Only a
    link that is ``writing`` writes linkage files.
    """
    records = sum(sizes)
    # pragma: no mutate start, these shares of the time only move the progress bar
    grouping = GROUPING_PAIRS_PER_RECORD * records
    writing_linkage = WRITING_PAIRS_PER_RECORD * records
    # pragma: no mutate end
    steps = [
        (msg.STEP_COMPARING, comparisons(sizes)),
        (msg.STEP_GROUPING, grouping),
        (msg.STEP_BEST_SCORES, _sampled_pairs(sizes)),
    ]
    if writing:
        steps.append((msg.STEP_WRITING_LINKAGE, writing_linkage))
    return steps


@contextlib.contextmanager
def _comparing(
    hashes: list[list[bitarray]],
    workers: int,
    min_comparisons: int = PARALLEL_MIN_COMPARISONS,
) -> Generator[Callable]:
    """Yield a map(task, *arguments) function for comparing the packed hashes.

    The function runs a comparison ``task`` (see _hashes_in_process). It uses
    ``workers`` processes when there are at least ``min_comparisons``
    comparisons, and this process otherwise. The processes start once and
    serve every comparison in a linkage.
    """
    if workers == 1 or comparisons([len(h) for h in hashes]) < min_comparisons:
        datasets = _hashes_in_process(hashes)
        # zip is not strict here: a task's arguments may come from an endless
        # repeat().
        yield lambda task, *arguments: map(
            partial(task, datasets), *arguments, strict=False
        )
        return
    with (
        _shared_hashes(hashes) as shared,
        worker_pool(workers, (_attach_hashes, *shared)) as compare,
    ):
        yield compare


def _compare_chunk(  # noqa: PLR0917 (a pool maps it, passing arguments by position)
    datasets: list[np.ndarray],
    first: int,
    a0: int,
    a1: int,
    second: int,
    b0: int,
    b1: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the candidate pairs between two chunks of records.

    The chunks are records a0 to a1 of file ``first`` and records b0 to b1
    of file ``second``. Return (similarities, records, records).
    """
    sims, r0, r1 = _encoding.similar_pairs(
        datasets[first][a0:a1], datasets[second][b0:b1], threshold
    )
    return sims, r0 + np.uintc(a0), r1 + np.uintc(b0)


def _candidate_pairs(
    compare: Callable,
    sizes: list[int],
    threshold: float,
    chunk_comparisons: int = CHUNK_COMPARISONS,
) -> tuple:
    """Find every pair of records from different files with similarity >= threshold.

    The pairs are sorted by similarity, highest first, then by file and
    record. The comparison runs in chunks, using ``compare`` (see
    _comparing).
    """
    arguments = list(split_to_chunks(chunk_comparisons, sizes))
    sims, d0, d1, r0, r1 = [np.empty(0)], *([np.empty(0, np.uintc)] for _ in range(4))
    for (first, a0, a1, second, b0, b1), (s, rows0, rows1) in paired(
        arguments, compare(_compare_chunk, *paired(*arguments), repeat(threshold))
    ):
        sims.append(s)
        d0.append(np.full(len(s), first, np.uintc))
        d1.append(np.full(len(s), second, np.uintc))
        r0.append(rows0)
        r1.append(rows1)
        advance((a1 - a0) * (b1 - b0))
    sims, d0, d1, r0, r1 = map(np.concatenate, (sims, d0, d1, r0, r1))
    order = np.lexsort((r1, r0, d1, d0, np.negative(sims)))
    return (
        array("d", sims[order].tobytes()),
        (_numbers(d0[order]), _numbers(d1[order])),
        (_numbers(r0[order]), _numbers(r1[order])),
    )


def _numbers(values: np.ndarray) -> array:
    """Copy ``values``, of numpy's type uintc, into an array of the same type."""
    return array("I", values.tobytes())  # pragma: no mutate, each is below 2**31


# The chain rule: two groups of linked records join when at least this share
# of the pairs between them score above the threshold. For example, with
# three or more sites, records at A and C that each match B but not each
# other are grouped (1 of 2 pairs). A fourth record that matches only C is not
# (1 of 3 pairs).
CHAIN_AGREEMENT = 0.5


def link(
    hashes: list[str],
    threshold: float,
    outputs: list[str],
    *,
    sites: list[str],
    private_key: str,
    bundle: str,
    provenance: dict,
    linkage_files: bool,
    delete_key: bool,
    folder: Path | str,
    workers: int | None = None,
) -> int:
    """Link hashes across multiple sites by how similar they are.

    Read two or more hash files and compute the similarities between records
    at different sites. Resolve groups with probabilistic greedy solving.
    Write a linkage file for each site, which names every hash file as an
    input. Write the linkage summary to the link agent's log: what link
    found around the threshold, its findings, and a histogram of best scores
    (see ``_log_quality``). It is logged only, and the receipt carries it to
    the coordinator. It holds only counts, never a record.

    Once every output is written, every hash file is deleted. A link that
    stops deletes nothing.

    Parameters
    ----------
    hashes : list of str
        List of 2 or more hash file names. Each must be locked to the link
        agent's public key.
    threshold : float
        Minimum similarity for a match (0.0 to 1.0).
    outputs : list of str
        The filename of each site's linkage file, one for each hash file, in
        the same order. Not used without ``linkage_files``.
    sites : list of str
        The site each hash file must be, in order.
    private_key : str
        Filename of the link agent's private key file, which unlocks the
        bundle and every hash file.
    bundle : str
        Filename of the link agent's bundle. It holds each site's public
        key, and each site's linkage file is locked to it.
    provenance : dict
        The ``project`` and ``bundle_set`` that every hash file must belong
        to, and that the linkage files are written for.
    linkage_files : bool
        Whether to write each site's linkage file, as pprl link does in a
        merged dataset project. Without them, as in a linkage report
        project, link writes no file, and its bundle holds no site's key.
    delete_key : bool
        Whether to delete the link agent's private key with the hash files,
        as pprl link does for a link agent who is also the merge agent, and
        record its fingerprint.
    folder : Path or str
        The workspace, which holds every file named here.
    workers : int, optional
        The number of processes to compare records in. Defaults to all CPU
        cores. Large linkages are split across them, with the same result.

    Returns
    -------
    int
        0 on success, 1 on validation failure.

    Output schema
    -------------
    Each site's linkage file is for that site, and its ``linkage`` member,
    locked to the site's public key, has the columns study_id and group_id.
    It has one row for each of the site's hashes, in study_id order. A group
    id is 128 random bits, drawn anew for each group of linked records and
    for each record that links to no other, so linked records at different
    sites share a group id and no other records do.

    A group holds at most one record from each site, because each row of a
    site's file is a different patient. When two records from one site both
    match a third record, only the closer pair is grouped. Groups join by the
    chain rule (see CHAIN_AGREEMENT).
    """
    inputs = _checked_inputs(
        hashes,
        threshold,
        outputs if linkage_files else None,
        sites=sites,
        private_key=private_key,
        bundle=bundle,
        provenance=provenance,
        folder=folder,
    )
    if inputs is None:
        return 1
    workers = workers or _system.cpus()  # pragma: no mutate, only the speed
    groups, quality = _groups_found(inputs, workers)
    if inputs.linkage_paths:
        step(msg.STEP_WRITING_LINKAGE)
        with for_writing_together(*inputs.linkage_paths):
            _write_linkages(inputs, groups)
    finish_progress()
    if inputs.linkage_paths:
        names = [display_name(path) for path in inputs.linkage_paths]
        ok_user(msg.WROTE_LINKAGES(names=_wording.listed(names)))
    else:
        ok_user(msg.LINKED())
    _log_quality(quality)
    _delete_inputs(inputs, delete_key=delete_key)
    return 0


@dataclass(frozen=True)
class _Inputs:
    """What link works from, once every input has passed its checks.

    It holds each site's hash file, unlocked, and the path of each site's
    linkage file, in the same order. There are no paths in a project whose
    link writes no linkage files. The private key file and the opened bundle
    are the link agent's. ``provenance`` is as link takes it.
    """

    hash_files: list[HashFile]
    threshold: float
    linkage_paths: list[Path]
    private_file: PprlFile
    link_bundle: PprlFile
    provenance: dict


def _checked_inputs(
    hashes: list[str],
    threshold: float,
    outputs: list[str] | None,
    *,
    sites: list[str],
    private_key: str,
    bundle: str,
    provenance: dict,
    folder: Path | str,
) -> _Inputs | None:
    """Check every input of link, and return them, ready to use.

    The arguments are as link takes them, but ``outputs`` is None in a
    project whose link writes no linkage files. Return None if any check
    fails, once every problem has been shown.
    """
    ctx = ValidationContext()
    check_number_in_range(ctx, Label.THRESHOLD, msg.THRESHOLD_INVALID, threshold)
    writing = outputs is not None
    linkage_paths = _linkage_outputs(ctx, outputs, hashes, folder) if writing else []
    private_file = check_pprl_input(
        ctx,
        Label.PRIVATE_KEY,
        private_key,
        folder,
        "private_key",
        provenance=provenance,
    )
    link_bundle = opened_bundle(
        ctx,
        bundle,
        private_file,
        folder,
        provenance,
        role=Role.LINK,
        check=lambda opened: _check_site_keys(opened, sites if writing else []),
    )
    hash_files = check_hash_files(
        ctx, hashes, folder, sites, provenance, private_key=private_file
    )
    if ctx.conclude():
        return None
    # Any of these is None only after a failure, which conclude has reported.
    return _Inputs(
        hash_files=checked_hash_files(hash_files),
        threshold=threshold,
        linkage_paths=present(linkage_paths),
        private_file=present(private_file),
        link_bundle=present(link_bundle),
        provenance=provenance,
    )


def _groups_found(inputs: _Inputs, workers: int) -> tuple[list, _quality.Quality]:
    """Link the records of ``inputs``, comparing them in ``workers`` processes.

    Return the groups of two or more records, and the linkage summary (see
    _quality.summary).
    """
    hashes = [hash_file.hashes for hash_file in inputs.hash_files]
    sizes = [len(h) for h in hashes]
    correlations = _encoding.bit_correlations(hashes)
    plan_steps(work(sizes, writing=bool(inputs.linkage_paths)))
    stoppable("link", comparisons(sizes))
    [(candidate_pairs, groups, best)] = _grouped(
        inputs.hash_files, [inputs.threshold], workers, sample=True
    )
    quality = _quality.summary(
        [hash_file.site for hash_file in inputs.hash_files],
        sizes,
        inputs.threshold,
        candidate_pairs,
        groups,
        linked=[_quality.datasets_in(group) for group in groups],
        best=best,
        correlations=correlations,
    )
    return groups, quality


def _delete_inputs(inputs: _Inputs, *, delete_key: bool) -> None:
    """Delete every hash file, now that link has written every output.

    With ``delete_key``, delete the link agent's private key too, and record
    its fingerprint in the run's data line.
    """
    spent = [present(hash_file.file).path for hash_file in inputs.hash_files]
    if delete_key:
        fingerprint = _locking.fingerprint(inputs.private_file)
        fact("key_fingerprints", {str(Role.LINK): fingerprint})
        spent.append(inputs.private_file.path)
    delete_spent(spent)


def _linkage_outputs(
    ctx: ValidationContext,
    outputs: object,
    hashes: object,
    folder: Path | str,
) -> list[Path] | None:
    """Check where each site's linkage file goes: one for each of ``hashes``.

    None of the files may exist yet. Return their paths, in order, or None
    if ``outputs`` is not a list of one name for each hash file.
    """
    count = len(hashes) if isinstance(hashes, list) else None
    if not isinstance(outputs, list) or (count is not None and len(outputs) != count):
        ctx.fail(
            Label.OUTPUT_FILE, msg.LINK_OUTPUTS_NOT_LIST(value=_wording.shown(outputs))
        )
        return None
    paths = [
        check_output(ctx, Label.OUTPUT_FILE, "outputs", name, folder)
        for name in outputs
    ]
    # A path that is None has failed in ``ctx``, so the paths are not used.
    return [path for path in paths if path is not None]


def _grouped(
    hash_files: list[HashFile],
    thresholds: list[float],
    workers: int,
    *,
    sample: bool,
) -> list[tuple]:
    """Compare each file's hashes once, and link them into groups at each threshold.

    The comparison keeps every pair at or above the lowest of ``thresholds``.
    The pairs come sorted by similarity, highest first, so each threshold's
    pairs are the ones at the start of the list (see _at_least), exactly
    those a comparison at that threshold would find.

    Return, for each threshold in order, the candidate pairs (see
    _candidate_pairs) and the groups of two or more records. If ``sample``
    is set, also return the sample for near misses (see _sampled_best);
    otherwise None. Any worker processes start once and serve every
    comparison.
    """
    hashes = [hash_file.hashes for hash_file in hash_files]
    sizes = [len(h) for h in hashes]
    step(msg.STEP_COMPARING, comparisons(sizes))
    results = []
    with _comparing(hashes, workers) as compare:
        every_pair = _candidate_pairs(compare, sizes, min(thresholds))
        for threshold in thresholds:
            step(msg.STEP_GROUPING)
            candidate_pairs = _at_least(every_pair, threshold)
            groups = _solved(candidate_pairs)
            best = None  # pragma: no mutate, read only with a sample
            if sample:
                step(msg.STEP_BEST_SCORES, _sampled_pairs(sizes))
                best = _sampled_best(compare, sizes, groups, workers)
            results.append((candidate_pairs, groups, best))
    return results


def _at_least(candidate_pairs: tuple, threshold: float) -> tuple:
    """Keep the ``candidate_pairs`` whose similarity is at least ``threshold``.

    The pairs are sorted by similarity, highest first (see _candidate_pairs),
    so these are the pairs at the start.

    >>> sims = array("d", [0.9, 0.8, 0.7])
    >>> pairs = (sims, ([0, 0, 0], [1, 1, 1]), ([0, 1, 2], [0, 1, 2]))
    >>> sims, _, (records, _) = _at_least(pairs, 0.8)
    >>> sims.tolist(), records
    ([0.9, 0.8], [0, 1])
    """
    sims, (d0, d1), (r0, r1) = candidate_pairs
    kept = int(np.count_nonzero(np.frombuffer(sims) >= threshold))
    return sims[:kept], (d0[:kept], d1[:kept]), (r0[:kept], r1[:kept])


def _solved(candidate_pairs: tuple) -> list:
    """Link the ``candidate_pairs`` into groups of two or more records.

    The solver returns groups in an order that depends on how its groups
    merged. Sort records within each group, then the groups themselves, so
    that each group's number depends only on its records.
    """
    groups = probabilistic_greedy_solve(
        candidate_pairs, merge_threshold=CHAIN_AGREEMENT
    )
    return sorted(tuple(sorted(group)) for group in groups)


def _group_numbers(groups: list, sizes: list[int]) -> list[np.ndarray]:
    """Give each record of each file the number of its group, or -1 if it has none.

    A group's number is its place in ``groups``. Return each file's numbers,
    in its order.
    """
    numbers, datasets, records = _quality.group_members(groups)
    # pragma: no mutate start, numpy's own integer type holds the numbers too
    places = [np.full(size, -1, np.int64) for size in sizes]
    # pragma: no mutate end
    for dataset, found in enumerate(places):
        at = datasets == dataset
        found[records[at]] = numbers[at]
    return places


def _group_ids(hash_files: list[HashFile], groups: list) -> list[np.ndarray]:
    """Give every record of every file its group id, file by file.

    The records of a group share one random group id. Each record in no
    group gets one of its own. Return each file's group ids, in its order.
    """
    places = _group_numbers(groups, [len(hash_file.rows) for hash_file in hash_files])
    count = len(groups)
    for found in places:
        unlinked = found < 0
        found[unlinked] = np.arange(count, count + int(unlinked.sum()))
        count += int(unlinked.sum())
    # pragma: no mutate start, only how numpy holds the ids depends on the type
    ids = np.array(_locking.group_ids(count), dtype=object)
    # pragma: no mutate end
    return [ids[found] for found in places]


def _study_id_order(study_ids: pd.Series) -> pd.Series:
    """Return the sort key of ``study_ids``: as numbers, if every one is a number.

    >>> list(_study_id_order(pd.Series(["10", "9"])))
    [10, 9]
    >>> list(_study_id_order(pd.Series(["10", "b"])))
    ['10', 'b']
    """
    numbers = pd.to_numeric(study_ids, errors="coerce")
    return study_ids if numbers.isna().any() else numbers


def _check_site_keys(link_bundle: PprlFile, sites: object) -> None:
    """Check that the opened ``link_bundle`` holds a usable key for each of ``sites``.

    Raise PprlFileError if not.
    """
    for site in sites if isinstance(sites, list) else []:
        _locking.check_public_key(link_bundle, site)


def _write_linkages(inputs: _Inputs, groups: list) -> None:
    """Write each site's linkage file, at its place in the ``inputs``' paths.

    Each file is for its hash file's site. Its ``linkage`` member gives each
    of the site's study_ids its group id (see _group_ids), in study_id
    order. It is locked to the site's public key in the link agent's bundle.
    Every file names every hash file as an input.
    """
    hash_files = inputs.hash_files
    files = [present(hash_file.file) for hash_file in hash_files]
    for path, hash_file, rows in paired(
        inputs.linkage_paths, hash_files, _linkage_rows(hash_files, groups)
    ):
        _locking.write_linkage(
            path,
            _locking.compress_frame(rows),
            inputs.link_bundle,
            provenance={**inputs.provenance, "site": hash_file.site},
            inputs=files,
        )


def _linkage_rows(hash_files: list[HashFile], groups: list) -> list[pd.DataFrame]:
    """Return each site's linkage rows, as its linkage file's member holds them.

    Each gives every one of the site's study_ids its group id (see
    _group_ids), in study_id order. The study_ids are unique, so no sort
    order of equal values is needed.
    """
    return [
        pd.DataFrame(
            {STUDY_ID: hash_file.rows[STUDY_ID].to_numpy(), GROUP_ID: ids}
        ).sort_values(STUDY_ID, key=_study_id_order)
        for hash_file, ids in paired(hash_files, _group_ids(hash_files, groups))
    ]


def _linked(linkages: list[pd.DataFrame], sites: list[str]) -> pd.DataFrame:
    """Join each of ``sites``' ``linkages`` rows into the records that link.

    Return one row for each record whose group holds records at two or more
    of the sites, with the columns group_id, site and study_id.

    >>> a = pd.DataFrame({"study_id": ["1", "2"], "group_id": ["g", "h"]})
    >>> b = pd.DataFrame({"study_id": ["5"], "group_id": ["g"]})
    >>> _linked([a, b], ["x", "y"])
      group_id site study_id
    0        g    x        1
    1        g    y        5
    """
    frames = [rows.assign(site=site) for rows, site in paired(linkages, sites)]
    rows = pd.concat(frames)[[GROUP_ID, "site", STUDY_ID]]
    return rows[rows.duplicated(GROUP_ID, keep=False)].reset_index(drop=True)


def sweep_work(sizes: list[int], thresholds: int) -> list:
    """List the steps of ``linked_at`` for files of ``sizes``, as ``work`` does.

    One comparison serves every one of the ``thresholds``, each of which is
    then grouped.
    """
    # pragma: no mutate start, this share of the time only moves the progress bar
    grouping = (msg.STEP_GROUPING, GROUPING_PAIRS_PER_RECORD * sum(sizes))
    # pragma: no mutate end
    return [(msg.STEP_COMPARING, comparisons(sizes)), *[grouping] * thresholds]


def linked_at(
    hash_files: list[HashFile], thresholds: list[float], workers: int
) -> list[pd.DataFrame]:
    """Link the checked ``hash_files`` at each of ``thresholds``, as a sweep does.

    Compare the records once, then group them at each threshold. Return, for
    each threshold in order, the records that link, as _linked gives them
    for the linkage files that link would write at that threshold.
    Nothing is written.
    """
    sites = [hash_file.site for hash_file in hash_files]
    return [
        _linked(_linkage_rows(hash_files, groups), sites)
        for _, groups, _ in _grouped(hash_files, thresholds, workers, sample=False)
    ]


def _sampled_best(
    compare: Callable, sizes: list[int], groups: list, workers: int
) -> dict:
    """Sample each site's records, with their best scores at each other site.

    For each site and each other site, take a random sample of the site's
    records: up to _quality.SAMPLE records, drawn afresh on each run. For each
    sampled record, find its best score at the other site, and whether it
    is linked to a record there. Return {(site, other): (records, scores,
    linked)}.

    >>> from bitarray import bitarray
    >>> one, other = bitarray("10" * 32), bitarray("01" * 32)
    >>> hashes = [[one], [other] * 7 + [one]]
    >>> with _comparing(hashes, 1) as compare:
    ...     best = _sampled_best(compare, [1, 8], [((0, 0), (1, 7))], 1)
    >>> records, scores, linked = best[(1, 0)]
    >>> records.tolist() == list(range(8)), scores.tolist()[-2:], linked.tolist()[-2:]
    (True, [0.0, 1.0], [False, True])
    """
    places = _group_numbers(groups, sizes)
    # held[g, d] tells whether group g has a record in dataset d. The last
    # row, which group number -1 picks, is for the records in no group.
    numbers, datasets, _ = _quality.group_members(groups)
    # pragma: no mutate start, any spare rows stay False, as that last one does
    held = np.zeros((len(groups) + 1, len(sizes)), bool)
    # pragma: no mutate end
    held[numbers, datasets] = True
    rng = np.random.default_rng()
    best = {}
    for a, b in permutations(range(len(sizes)), 2):
        size = sizes[a]
        records = np.sort(rng.choice(size, min(size, _quality.SAMPLE), replace=False))
        scores = best_scores(compare, a, records, b, sizes[b], workers=workers)
        linked = held[places[a][records], b]
        best[(a, b)] = (records, scores, linked)
    return best


def _best_chunk(  # noqa: PLR0917 (a pool maps it, passing arguments by position)
    datasets: list[np.ndarray],
    first: int,
    records: np.ndarray,
    second: int,
    b0: int,
    b1: int,
) -> np.ndarray:
    """Find the best score for each of ``records`` within a chunk of another file.

    ``records`` are in file ``first``. The chunk is records b0 to b1 of file
    ``second``.
    """
    return _encoding.highest_similarities(
        datasets[first][records], datasets[second][b0:b1]
    )


def best_scores(
    compare: Callable,
    first: int,
    records: np.ndarray,
    second: int,
    size: int,
    *,
    workers: int,
    chunk_comparisons: int = CHUNK_COMPARISONS,
) -> np.ndarray:
    """Find the best score in file ``second`` for each of ``records`` in file ``first``.

    A record's best score is its highest similarity with any of the
    ``size`` records of file ``second``. The comparison runs over chunks of
    ``second``, using ``compare`` (see _comparing).
    """
    best = np.zeros(len(records))
    if not len(records) or not size:
        return best
    # Make chunks of at least chunk_comparisons, and a few per worker. Each
    # chunk sends the sample's record numbers to its worker.
    # pragma: no mutate start, only the speed depends on the size of a chunk
    rows = max(1, chunk_comparisons // len(records), -(-size // (4 * workers)))
    # pragma: no mutate end
    starts = range(0, size, rows)
    for start, found in paired(
        starts,
        compare(
            _best_chunk,
            repeat(first),
            repeat(records),
            repeat(second),
            starts,
            (min(start + rows, size) for start in starts),
        ),
    ):
        np.maximum(best, found, out=best)
        advance(len(records) * (min(start + rows, size) - start))
    return best


def _log_quality(quality: _quality.Quality) -> None:
    """Write the linkage summary to the link agent's log, and show nothing.

    The summary is a checklist of what link found (see
    ``_quality.show_checklist``), then the text histogram of best scores. The
    link agent can act on none of it, so it is never shown. The
    receipt carries the log to the coordinator. The run's data line holds
    the summary's figures, without the wording of its findings.
    """
    with logged_only():
        note_user(msg.LINKAGE_SUMMARY)
        _quality.show_checklist(quality)
        note_user(msg.HISTOGRAM_TEXT_TITLE)
        show(_histogram.histogram_text(quality))
    fact("linkage", {k: v for k, v in quality.items() if k != "findings"})
