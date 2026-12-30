"""Run ``pprl link``: link every site's hashes into groups, one group per patient.

Each group gets a random group id, and so does each record that links to no other. So a
site cannot tell from its linkage file which of its patients are linked. Link locks each
site's linkage file to that site's public key.

In a linkage report project, link writes no linkage files. What it found goes only to
the log, in the linkage summary.

After link has written every output, it deletes the hash files. If the link agent is
also the merge agent, it deletes the link agent's private key too. So nobody can open a
copy of a hash file that was left by mistake, once the sites' tables arrive. The run's
data line records the key's fingerprint, so that the receipt still names the workspace's
key.
"""

import contextlib
from array import array
from dataclasses import dataclass
from functools import partial
from itertools import combinations, permutations, repeat
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, NamedTuple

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

# With at least PARALLEL_MIN_COMPARISONS, worker processes compare the records. The
# workers take about a second to start, so they save time only from about 17,000 records
# at each of two sites. The results are the same.
PARALLEL_MIN_COMPARISONS = 300_000_000
CHUNK_COMPARISONS = 25_000_000

# The time to group or write one record, as the number of pairs that could be compared
# in the same time. Measured with 100,000 records per site on 8 cores.
GROUPING_PAIRS_PER_RECORD = 2_800
WRITING_PAIRS_PER_RECORD = 350

# In a worker process, the shared memory that holds the hashes. The worker stays
# attached only while something refers to it.
_attached: shared_memory.SharedMemory | None = None


def _layout(hashes: list[list[bitarray]]) -> tuple[list[int], int]:
    """Return how many hashes each file has, and the number of bytes in each hash."""
    sizes = [len(h) for h in hashes]
    nbytes = next((len(h[0]) // 8 for h in hashes if h), 0)
    return sizes, nbytes


def _rows(
    buffer: memoryview | bytearray | None, sizes: list[int], nbytes: int
) -> np.ndarray:
    """View ``buffer`` as one row of bytes for each hash in every file."""
    return np.ndarray((sum(sizes), nbytes), np.int8, buffer)


def _fill_rows(hashes: list[list[bitarray]], rows: np.ndarray) -> None:
    """Write each file's hashes into ``rows``, one file after the other."""
    start = 0
    for h in hashes:
        rows[start : start + len(h)] = np.frombuffer(b"".join(h), np.int8).reshape(
            len(h), rows.shape[1]
        )
        start += len(h)


def _datasets_of(rows: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    """Split ``rows``, which holds every file's hashes, into each file's part."""
    datasets, start = [], 0
    for size in sizes:
        datasets.append(rows[start : start + size])
        start += size
    return datasets


def _hashes_in_process(hashes: list[list[bitarray]]) -> list[np.ndarray]:
    """Return each file's hashes as rows of bytes, in this process's memory."""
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
    """Put every file's hashes in shared memory, and yield what _attach_hashes takes.

    So each worker does not receive a copy of the hashes with every chunk.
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
    """Attach a worker process to the shared hashes, and return each file's rows."""
    global _attached  # noqa: PLW0603 (set once per worker process, as it starts)
    # track=False, because the main process frees the memory, not each worker.
    _attached = shared_memory.SharedMemory(name, track=False)
    return _datasets_of(_rows(_attached.buf, sizes, nbytes), sizes)


def comparisons(sizes: list[int]) -> int:
    """Count the pairs of records from different files, for files of ``sizes``.

    >>> comparisons([3, 4, 5])
    47
    """
    return sum(a * b for a, b in combinations(sizes, 2))


def _sampled_pairs(sizes: list[int]) -> int:
    """Count the pairs that are compared to find the sample's best scores."""
    return sum(min(a, _quality.SAMPLE) * b for a, b in permutations(sizes, 2))


def work(sizes: list[int], *, writing: bool) -> list:
    """List the steps that link takes after it reads files of ``sizes``.

    Each step is its words, and the pairs compared, or as many as take the same time.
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
    """Yield a map(task, *arguments) function that compares the packed hashes.

    It gives each ``task`` every file's rows as a first argument. If there are at least
    ``min_comparisons``, it runs the tasks in ``workers`` processes, which start only
    once.
    """
    if workers == 1 or comparisons([len(h) for h in hashes]) < min_comparisons:
        datasets = _hashes_in_process(hashes)
        # Not strict, because some arguments come from an endless repeat().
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

    The chunks are records a0 to a1 of file ``first``, and b0 to b1 of file ``second``.
    Return (similarities, records of the first, records of the second).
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

    Return (similarities, datasets, records), sorted by similarity, highest first, and
    then by file and record.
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


# The chain rule: two groups of linked records join if at least this share of the pairs
# between them reach the threshold. For example, records at sites A and C both match a
# record at B, but not each other. All three are grouped (1 of 2 pairs). A fourth record
# that matches only C does not join them (1 of 3 pairs).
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
    """Link records at different sites by how similar their hashes are.

    Write a linkage file for each site. Write the linkage summary, which never holds a
    record, to the log. Then delete every hash file. If link stops, it deletes nothing.

    Parameters
    ----------
    hashes : list of str
        Filenames of at least two hash files.
    threshold : float
        The lowest similarity at which two records match, from 0 to 1.
    outputs : list of str
        Filename of the linkage file for each hash file, in the same order.
    sites : list of str
        The site that each hash file must be from, in the same order.
    private_key : str
        Filename of the link agent's private key file, which unlocks the bundle and the
        hash files.
    bundle : str
        Filename of the link agent's bundle, which holds each site's public key.
    provenance : dict
        The ``project`` and ``bundle_set`` of the files.
    linkage_files : bool
        Whether to write linkage files. If not, ``outputs`` is not used, and the bundle
        holds no site's key.
    delete_key : bool
        Whether to delete the link agent's private key too, and record its fingerprint.
    folder : Path or str
        The workspace. It holds every file named here.
    workers : int, optional
        The number of processes that compare records. The default is one for each CPU
        core.

    Returns
    -------
    int
        0 on success, 1 on failure.

    Output schema ------------- A linkage file gives the group id of each of the site's
    study_ids, in study_id order. Linked records at different sites have the same group
    id, and no other records do. A group id is 128 random bits, and is new on each run.

    Each row of a site's file is a different patient, so a group holds at most one
    record from each site. If two records from one site match the same record, only the
    closer pair is grouped. Groups join by the chain rule.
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
    """The checked inputs of link.

    ``linkage_paths`` has a path for each of the ``hash_files``, or none if link writes
    no linkage files. ``link_bundle`` is the opened bundle.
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
    """Check every input of link. Return None if a check fails.

    The arguments are the same as for link, but ``outputs`` is None if link writes no
    linkage files.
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
    return _Inputs(
        hash_files=checked_hash_files(hash_files),
        threshold=threshold,
        linkage_paths=present(linkage_paths),
        private_file=present(private_file),
        link_bundle=present(link_bundle),
        provenance=provenance,
    )


def _groups_found(inputs: _Inputs, workers: int) -> tuple[list, _quality.Quality]:
    """Return the groups of two or more records, and the linkage summary."""
    hashes = [hash_file.hashes for hash_file in inputs.hash_files]
    sizes = [len(h) for h in hashes]
    correlations = _encoding.bit_correlations(hashes)
    plan_steps(work(sizes, writing=bool(inputs.linkage_paths)))
    stoppable("link", comparisons(sizes))
    [linkage] = _grouped(inputs.hash_files, [inputs.threshold], workers, sample=True)
    quality = _quality.summary(
        [hash_file.site for hash_file in inputs.hash_files],
        sizes,
        inputs.threshold,
        linkage.candidate_pairs,
        linkage.groups,
        linked=[_quality.datasets_in(group) for group in linkage.groups],
        best=present(linkage.best),
        correlations=correlations,
    )
    return linkage.groups, quality


def _delete_inputs(inputs: _Inputs, *, delete_key: bool) -> None:
    """Delete every hash file, and the link agent's private key if ``delete_key``."""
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
    """Check the name of each site's linkage file, one for each of ``hashes``."""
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
    return [path for path in paths if path is not None]


class _Linkage(NamedTuple):
    """What one threshold gives.

    ``groups`` holds the groups of two or more records. ``best`` is the sample of best
    scores, or None if it was not asked for.
    """

    candidate_pairs: tuple
    groups: list
    best: dict | None


def _grouped(
    hash_files: list[HashFile],
    thresholds: list[float],
    workers: int,
    *,
    sample: bool,
) -> list[_Linkage]:
    """Compare the records once, and link them into groups at each of ``thresholds``.

    If ``sample``, also find the best scores of a sample of records.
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
            results.append(_Linkage(candidate_pairs, groups, best))
    return results


def _at_least(candidate_pairs: tuple, threshold: float) -> tuple:
    """Keep the ``candidate_pairs`` whose similarity is at least ``threshold``.

    The pairs are sorted by similarity, so these are the pairs at the start.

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

    The solver's order depends on how its groups merged. The groups are sorted here, so
    that their order depends only on their records.
    """
    groups = probabilistic_greedy_solve(
        candidate_pairs, merge_threshold=CHAIN_AGREEMENT
    )
    return sorted(tuple(sorted(group)) for group in groups)


def _group_numbers(groups: list, sizes: list[int]) -> list[np.ndarray]:
    """Return, for each file, the place in ``groups`` of each record's group.

    A record in no group has -1.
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
    """Return, for each file, the group id of every record.

    The records of a group share a random group id. A record in no group has one of its
    own.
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
    """Return the sort key of ``study_ids``: numbers, if every one is a number.

    >>> list(_study_id_order(pd.Series(["10", "9"])))
    [10, 9]
    >>> list(_study_id_order(pd.Series(["10", "b"])))
    ['10', 'b']
    """
    numbers = pd.to_numeric(study_ids, errors="coerce")
    return study_ids if numbers.isna().any() else numbers


def _check_site_keys(link_bundle: PprlFile, sites: object) -> None:
    """Raise PprlFileError if ``link_bundle`` lacks a usable key for any site."""
    for site in sites if isinstance(sites, list) else []:
        _locking.check_public_key(link_bundle, site)


def _write_linkages(inputs: _Inputs, groups: list) -> None:
    """Write each site's linkage file, with every hash file as an input."""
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
    """Return, for each site, the rows of its linkage file."""
    return [
        pd.DataFrame(
            {STUDY_ID: hash_file.rows[STUDY_ID].to_numpy(), GROUP_ID: ids}
        ).sort_values(STUDY_ID, key=_study_id_order)
        for hash_file, ids in paired(hash_files, _group_ids(hash_files, groups))
    ]


def _linked(linkages: list[pd.DataFrame], sites: list[str]) -> pd.DataFrame:
    """Return the records that link, from the rows of each site's linkage file.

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
    """List the steps of ``linked_at`` for files of ``sizes``, as ``work`` does."""
    # pragma: no mutate start, this share of the time only moves the progress bar
    grouping = (msg.STEP_GROUPING, GROUPING_PAIRS_PER_RECORD * sum(sizes))
    # pragma: no mutate end
    return [(msg.STEP_COMPARING, comparisons(sizes)), *[grouping] * thresholds]


def linked_at(
    hash_files: list[HashFile], thresholds: list[float], workers: int
) -> list[pd.DataFrame]:
    """Link the ``hash_files`` at each of ``thresholds``, and write nothing.

    Return, for each threshold, the records that link: the same as if link ran at that
    threshold.
    """
    sites = [hash_file.site for hash_file in hash_files]
    return [
        _linked(_linkage_rows(hash_files, linkage.groups), sites)
        for linkage in _grouped(hash_files, thresholds, workers, sample=False)
    ]


def _sampled_best(
    compare: Callable, sizes: list[int], groups: list, workers: int
) -> dict:
    """Take a random sample of each site's records, for each other site.

    Return {(site, other): (records, their best scores at the other site, whether each
    is linked to a record there)}.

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
    # held[g, d] says whether group g has a record in dataset d. Group -1, for the
    # records in no group, is the last row.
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
    """Find the best score of each of ``records`` in a chunk of another file.

    ``records`` are in file ``first``. The chunk is records b0 to b1 of file ``second``.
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

    File ``second`` has ``size`` records. A best score is the highest similarity with
    any of them.
    """
    best = np.zeros(len(records))
    if not len(records) or not size:
        return best
    # Each chunk sends the sample's record numbers to its worker, so make only a few
    # chunks for each worker.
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
    """Write the linkage summary to the log, and do not show it.

    The link agent can do nothing about it. The receipt carries the log to the
    coordinator. The data line holds the summary's figures, without the text of its
    findings.
    """
    with logged_only():
        note_user(msg.LINKAGE_SUMMARY)
        _quality.show_checklist(quality)
        note_user(msg.HISTOGRAM_TEXT_TITLE)
        show(_histogram.histogram_text(quality))
    fact("linkage", {k: v for k, v in quality.items() if k != "findings"})
