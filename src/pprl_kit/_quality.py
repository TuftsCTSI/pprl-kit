"""Measure how strong a linkage is.

These measures are counts and shares, and never a record. Link writes them only to the
link agent's log, and the receipt carries them to the coordinator. They help the
coordinator to judge whether the linkage is plausible, and decide nothing. Only
``threshold`` decides which records link.

For each pair of sites, the summary gives:

- Weak pairs: linked pairs that score just above the threshold. A higher threshold would
  split them.
- Near misses: records that are not linked to the other site, whose best score there is
  just below the threshold. A lower threshold would link them. They are estimated from a
  sample, because to find every record's best score would double link's comparisons.
- False pairs: a rough estimate, from the records with several candidates. There is no
  estimate of missed pairs. The coordinator judges them from the overlap that the study
  expects.
- The same-secret check: whether the sites' hashes look made with one secret.
- Findings: what the coordinator must compare with the project's settings.

The summary also counts the rare combinations of sites. Someone who sees which sites
each person key has rows from could match a person key to a group at a rare combination.
"""

import itertools
import math
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from . import _encoding
from . import _messages as msg
from ._facts import Linkage
from ._shared import paired
from ._ui import info_block, note_user, ok_user, warn_user

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ._facts import FalsePairs, NearMisses, RareCombinations, SitePair


BIN = 0.01  # The width of each bin in a histogram of scores
REVIEW_BAND = 0.05  # How far link reports on, on either side of the threshold
SAMPLE = 20_000  # How many records per site get their best score found
# A share above one of these limits is a finding.
MOST_LINKED = 0.95
MANY_FALSE = 0.10
MOSTLY_WEAK = 0.5
# A combination of sites is rare if this many linked groups or fewer have it.
SMALL = 10
# How many steps false_pairs uses when searching for its answer.
_FALSE_STEPS = 4_000


class Quality(Linkage):
    """What the linkage summary shows: its figures, and the text of its findings."""

    findings: list[str]


def band(threshold: float) -> tuple[float, float]:
    """Return the range of scores around ``threshold`` that link reports on.

    >>> band(0.85), band(0.98)
    ((0.8, 0.9), (0.93, 1.0))
    """
    return (
        round(max(threshold - REVIEW_BAND, 0.0), 6),
        round(min(threshold + REVIEW_BAND, 1.0), 6),
    )


def histogram(scores: np.ndarray) -> list:
    """Count the ``scores`` in each bin from 0 to 1. A score of 1 is in the last bin.

    >>> found = histogram([0.0, 0.805, 0.8099, 1.0])
    >>> found[0], found[80], found[99], sum(found)
    (1, 2, 1, 4)
    """
    bins = round(1 / BIN)
    places = np.floor(np.asarray(scores, dtype=float) / BIN + 1e-9)
    places = np.clip(places.astype(int), 0, bins - 1)
    return np.bincount(places, minlength=bins).tolist()


def datasets_in(group: Iterable[tuple[int, int]]) -> set:
    """Return the datasets of a linked group of (dataset, record) pairs.

    >>> datasets_in([(0, 12), (2, 5)])
    {0, 2}
    """
    return {dataset for dataset, _ in group}


def group_members(groups: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the group number, dataset and record of every record in ``groups``.

    ``groups`` holds each group's (dataset, record) pairs.

    >>> [a.tolist() for a in group_members([((0, 12), (2, 5)), ((1, 3),)])]
    [[0, 0, 1], [0, 2, 1], [12, 5, 3]]
    """
    lengths = np.fromiter(map(len, groups), np.int64, len(groups))
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.chain.from_iterable(groups)),
        np.int64,
        2 * int(lengths.sum()),
    )
    return np.repeat(np.arange(len(groups)), lengths), flat[0::2], flat[1::2]


def linked_between(groups: list, count: int) -> np.ndarray:
    """Count, for each pair of ``count`` datasets, the groups that link them.

    ``groups`` holds each group's (dataset, record) pairs. Entry [i, j] of the result
    counts the groups with records at both datasets i and j.

    >>> linked_between([((0, 12), (2, 5)), ((1, 3),), ((0, 1), (1, 4), (2, 2))], 3)
    array([[2, 1, 2],
           [1, 2, 1],
           [2, 1, 2]])
    """
    numbers, datasets, _ = group_members(groups)
    at = np.zeros((len(groups), count), dtype=np.int64)
    at[numbers, datasets] = 1
    return at.T @ at


def rare_combinations(linked: list[set[int]]) -> RareCombinations:
    """Count the rare combinations of sites, and the groups at them.

    ``linked`` gives each group's datasets. A group counts toward the combination of
    exactly its sites. A group at one site does not count, because it links no sites.
    Return only the counts, and never a combination or a group.

    >>> rare_combinations([{0, 1}] * 12 + [{0, 2}] * 3 + [{0, 1, 2}] + [{1}])
    {'combinations': 2, 'groups': 4}
    """
    counts = Counter(frozenset(sites) for sites in linked if len(sites) > 1)
    rare = [count for count in counts.values() if count <= SMALL]
    return {"combinations": len(rare), "groups": sum(rare)}


def groups_by_sites(linked: list[set[int]], sizes: list[int]) -> dict[str, int]:
    """Count the patients that link found at each number of sites.

    ``linked`` gives each group's datasets, and ``sizes`` how many records each dataset
    has. Each group is one patient, with at most one record from each site. Each record
    in no group is one patient too.

    >>> groups_by_sites([{0, 2}, {1, 2}, {0, 1, 2}], [3, 3, 3])
    {'1': 2, '2': 2, '3': 1}
    """
    found = np.bincount(
        np.fromiter(map(len, linked), np.int64, len(linked)),
        minlength=len(sizes) + 1,
    )
    found[1] = sum(sizes) - sum(map(len, linked))
    return {str(count): int(found[count]) for count in range(1, len(sizes) + 1)}


def group_strengths(pairs: tuple, groups: list, sizes: list[int]) -> tuple:
    """Find each group's strength, which is the score of its weakest pair.

    ``pairs`` are the candidate pairs, as (scores, datasets, records). Return the
    strengths by group, and the pairs within groups as (scores, first dataset, second
    dataset).
    """
    scores, (d0, d1), (r0, r1) = (np.asarray(pairs[0]), *pairs[1:])
    d0, d1, r0, r1 = (np.asarray(a, dtype=np.int64) for a in (d0, d1, r0, r1))
    width = max(sizes, default=0) + 1
    group_of = np.full(len(sizes) * width, -1, dtype=np.int64)
    numbers, datasets, records = group_members(groups)
    group_of[datasets * width + records] = numbers
    first, second = group_of[d0 * width + r0], group_of[d1 * width + r1]
    within = (first >= 0) & (first == second)
    strengths = np.full(len(groups), np.inf)
    np.minimum.at(strengths, first[within], scores[within])
    return strengths, (scores[within], d0[within], d1[within])


def false_pairs(
    candidates: Sequence[float], without: Sequence[float], several: float
) -> int | None:
    """Estimate how many false pairs a pair of sites has.

    Return None if no number of false pairs can explain how many records have several
    candidates.

    ``candidates`` gives how many records at each site have a candidate at the other,
    and ``without`` how many have none. ``several`` is how many records, across both
    sites, have two or more candidates.

    Suppose that F false pairs are on records with no true counterpart. Then a share p =
    F / (without + F) of those records has a false candidate. The records that have both
    a counterpart and a false candidate make up ``several``. So ``several`` is the sum
    of (candidates - F) * p. This assumes that records with a counterpart have false
    candidates as often as records without one.

    >>> false_pairs([4_500, 4_500], [95_500, 95_500], 34)
    398
    >>> false_pairs([4_500, 4_500], [95_500, 95_500], 2_000) is None
    True
    """
    if not several:
        return 0
    grid = np.linspace(0, min(candidates), _FALSE_STEPS + 1)
    implied = sum(
        (found - grid) * grid / np.maximum(none + grid, 1)
        for found, none in paired(candidates, without)
    )
    enough = np.nonzero(implied >= several)[0]
    return round(float(grid[enough[0]])) if len(enough) else None


def _count_interval(count: float, z: float = 1.96) -> tuple:
    """Return a 95% interval for a ``count`` of rare events.

    This uses Wilson and Hilferty's approximation to the Poisson distribution.

    >>> [round(value, 1) for value in _count_interval(25)]
    [16.2, 36.9]
    """

    def edge(value: float, sign: int) -> float:
        return value * (1 - 1 / (9 * value) + sign * z / (3 * math.sqrt(value))) ** 3

    return (edge(count, -1) if count else 0.0, edge(count + 1, 1))


def false_estimate(
    candidates: Sequence[float], without: Sequence[float], several: float
) -> FalsePairs:
    """Return ``false_pairs`` with a 95% interval.

    The interval reflects only the uncertainty in the count ``several``, and not in the
    estimate's assumption. A value that cannot be found is None.
    """
    low, high = _count_interval(several)
    return {
        "estimate": false_pairs(candidates, without, several),
        "low": false_pairs(candidates, without, low),
        "high": false_pairs(candidates, without, high),
    }


def summary(
    sites: list[str],
    sizes: list[int],
    threshold: float,
    pairs: tuple,
    groups: list,
    *,
    linked: list[set[int]],
    best: dict,
    correlations: dict,
) -> Quality:
    """Summarize what link found.

    - ``pairs`` are the candidate pairs, as (scores, datasets, records).
    - ``linked`` gives each group's datasets.
    - ``best`` gives, for each (dataset, other dataset), the records in the sample,
      their best scores at the other dataset, and whether each is linked to a record
      there.
    - ``correlations`` gives, for each pair of datasets, how closely the sites agree on
      how often each bit is set, or None if this was not checked.
    """
    low, high = band(threshold)
    _, (within, w0, w1) = group_strengths(pairs, groups, sizes)
    _, (d0, d1), (r0, r1) = pairs
    d0, d1, r0, r1 = (np.asarray(a, dtype=np.int64) for a in (d0, d1, r0, r1))
    together = linked_between(groups, len(sites))
    found: list[SitePair] = []
    for i, j in itertools.combinations(range(len(sites)), 2):
        between = ((w0 == i) & (w1 == j)) | ((w0 == j) & (w1 == i))
        scores = within[between]
        candidates: dict[str, int] = {}
        ambiguous: dict[str, int] = {}
        near: dict[str, NearMisses] = {}
        for a, b in ((i, j), (j, i)):
            at = ((d0 == a) & (d1 == b), r0), ((d0 == b) & (d1 == a), r1)
            records = np.concatenate([index[mask] for mask, index in at])
            counts = np.bincount(records, minlength=sizes[a]) if len(records) else []
            candidates[sites[a]] = int((np.asarray(counts) >= 1).sum())
            ambiguous[sites[a]] = int((np.asarray(counts) > 1).sum())
            near[sites[a]] = _near_misses(best[(a, b)], (low, threshold), sizes[a])
        with_one = [candidates[sites[i]], candidates[sites[j]]]
        pair: SitePair = {
            "sites": [sites[i], sites[j]],
            "linked": int(together[i, j]),
            "linked_pairs": int(between.sum()),
            "weak": int((scores < high).sum()),
            "bit_correlation": correlations[i, j],
            "records": {sites[i]: sizes[i], sites[j]: sizes[j]},
            "candidates": candidates,
            "ambiguous": ambiguous,
            "near": near,
            "false": false_estimate(
                with_one,
                [sizes[i] - with_one[0], sizes[j] - with_one[1]],
                sum(ambiguous.values()),
            ),
        }
        found.append(pair)
    linkage: Linkage = {
        "threshold": threshold,
        "review_band": [low, high],
        "pairs": found,
        "rare_combinations": rare_combinations(linked),
        "groups_by_sites": groups_by_sites(linked, sizes),
        "best": np.sum(
            [histogram(scores_at) for _, scores_at, _ in best.values()], axis=0
        ).tolist(),
    }
    return {**linkage, "findings": findings(linkage)}


def _near_misses(best: tuple, scores: tuple[float, float], size: int) -> NearMisses:
    """Count one site's near misses at another, and estimate them for all its records.

    ``best`` is the site's sample, as ``summary`` takes it. ``scores`` are the lowest
    score of a near miss, and the threshold. ``size`` is how many records the site has.
    """
    sampled, scores_at, is_linked = best
    low, threshold = scores
    near = (~is_linked) & (scores_at >= low) & (scores_at < threshold)
    share = size / len(sampled) if len(sampled) else 0
    return {
        "sample": len(sampled),
        "in_sample": int(near.sum()),
        "estimate": round(int(near.sum()) * share),
    }


def findings(quality: Linkage) -> list[str]:
    """List the findings about a linkage, as messages."""
    shown = []
    for pair in quality["pairs"]:
        first, second = pair["sites"]
        sizes_by_site = pair["records"]
        smaller = min(pair["sites"], key=lambda s: sizes_by_site[s])
        correlation = pair["bit_correlation"]
        if not _encoding.same_secret(correlation):
            shown.append(
                msg.LINK_SECRET_UNCONFIRMED(
                    first=first, second=second, correlation=correlation
                )
            )
        if not pair["linked"]:
            shown.append(msg.NOTHING_LINKED_PAIR(first=first, second=second))
        if pair["linked"] and pair["linked"] > MOST_LINKED * sizes_by_site[smaller]:
            share = pair["linked"] / sizes_by_site[smaller]
            shown.append(
                msg.LINK_MOST(first=first, second=second, share=share, smaller=smaller)
            )
        false = pair["false"]["estimate"]
        if false is None:
            shown.append(msg.LINK_FALSE_UNKNOWN(first=first, second=second))
        elif pair["linked_pairs"] and false > MANY_FALSE * pair["linked_pairs"]:
            shown.append(
                msg.LINK_MANY_FALSE(
                    first=first, second=second, share=false / pair["linked_pairs"]
                )
            )
        if pair["linked_pairs"] and pair["weak"] > MOSTLY_WEAK * pair["linked_pairs"]:
            shown.append(
                msg.LINK_MOSTLY_WEAK(
                    first=first,
                    second=second,
                    share=pair["weak"] / pair["linked_pairs"],
                )
            )
    return shown


def show_checklist(quality: Quality) -> None:
    """Show the linkage summary's checklist, in the order of the coordinator's guide.

    A finding is a warning without a fix, because it can show a problem but stops
    nothing.
    """
    for pair in quality["pairs"]:
        _show_secret(pair)
    for pair in quality["pairs"]:
        first, second = pair["sites"]
        linked = pair["linked"]
        first_records = pair["records"][first]
        second_records = pair["records"][second]
        shares = {
            "first": first,
            "second": second,
            "linked": linked,
            "first_share": linked / first_records if first_records else 0,
            "second_share": linked / second_records if second_records else 0,
        }
        note_user(msg.REPORT_PAIR(**shares))
    heading, rows = _best_scores(quality)
    note_user(heading)
    info_block(rows)
    for pair in quality["pairs"]:
        _show_false(pair)
    for finding in quality["findings"]:
        warn_user(msg.REPORT_FINDING(text=finding))
    if not quality["findings"]:
        ok_user(msg.REPORT_NO_FINDINGS)
    rare = quality["rare_combinations"]
    note_user(
        msg.REPORT_RARE(
            limit=SMALL,
            combinations=int(rare["combinations"]),
            groups=int(rare["groups"]),
        )
    )


def _show_secret(pair: SitePair) -> None:
    """Show what the same-secret check found for a pair of sites."""
    first, second = pair["sites"]
    correlation = pair["bit_correlation"]
    if correlation is None:
        note_user(msg.REPORT_SECRET_UNCHECKED(first=first, second=second))
    elif not _encoding.same_secret(correlation):
        note_user(
            msg.REPORT_SECRET_UNCONFIRMED(
                first=first, second=second, correlation=float(correlation)
            )
        )
    else:
        ok_user(
            msg.REPORT_SAME_SECRET(
                first=first, second=second, correlation=float(correlation)
            )
        )


def _show_false(pair: SitePair) -> None:
    """Show the estimate of false pairs for a pair of sites, with its 95% range."""
    first, second = pair["sites"]
    false = pair["false"]
    if false["estimate"] is None:
        note_user(msg.REPORT_FALSE_UNKNOWN(first=first, second=second))
        return
    shown = msg.REPORT_FALSE if false["high"] is not None else msg.REPORT_FALSE_OPEN
    note_user(
        shown(
            first=first,
            second=second,
            false=false["estimate"],
            low=false["low"],
            high=false["high"],
        )
    )


def _best_scores(quality: Linkage) -> tuple[str, list[tuple[str, str]]]:
    """Return the heading and rows of a table of best scores around the review band."""
    counts = quality["best"]
    low, high = quality["review_band"]
    threshold = quality["threshold"]
    total = sum(counts)
    edges = [0, _bin(low), _bin(threshold), _bin(high), len(counts)]
    labels = [
        msg.REPORT_BELOW(low=low),
        msg.REPORT_NEAR(low=low, threshold=threshold),
        msg.REPORT_WEAK(threshold=threshold, high=high),
        msg.REPORT_ABOVE(high=high),
    ]
    rows = []
    for label, (start, end) in paired(labels, itertools.pairwise(edges)):
        count = sum(counts[start:end])
        rows.append((label, f"{count:>7,}  {count / (total or 1):>6.1%}"))
    if high >= 1.0:  # No score can be above the band.
        rows.pop()
    every = all(
        near["sample"] == pair["records"][site]
        for pair in quality["pairs"]
        for site, near in pair["near"].items()
    )
    scope = msg.REPORT_ALL if every else msg.REPORT_SAMPLED(sample=SAMPLE)
    return msg.REPORT_BEST(count=total, scope=scope), rows


def _bin(score: float) -> int:
    """Return the bin that ``score`` is in, or the end of the last bin for a score of 1.

    >>> _bin(0.75), _bin(1.0)
    (75, 100)
    """
    return math.floor(score / BIN + 1e-9)
