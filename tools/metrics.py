"""Measure hashes and linkages: density, precision, recall and F1.

This imports nothing from pprl, so any module can use it.
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from bitarray import bitarray


def density_stats(hashes: list[bitarray]) -> dict[str, float]:
    """Return the mean, lowest and highest density of hashes of one length.

    A hash's density is the proportion of its bits that are set. In a hash with too low
    a density, frequency attacks can find single bigrams. A hash with too high a density
    says little about who it is.

    Examples
    --------
        >>> from bitarray import bitarray
        >>> result = density_stats([bitarray('10101010'), bitarray('11111111')])
        >>> result['density_mean']
        0.75
        >>> result['density_min']
        0.5
        >>> result['density_max']
        1.0
    """
    if len(hashes) == 0:
        return {"density_mean": 0.0, "density_min": 0.0, "density_max": 0.0}

    set_bits = np.fromiter((h.count() for h in hashes), np.float64, len(hashes))
    densities = set_bits / len(hashes[0])

    return {
        "density_mean": float(densities.mean()),
        "density_min": float(densities.min()),
        "density_max": float(densities.max()),
    }


def count_true_pairs(record_dfs: list[pd.DataFrame], column: str = "study_id") -> int:
    """Count the pairs of records, at different sites, that are of the same person.

    Two records are of the same person if they have the same id in ``column``. This is
    true only of test data whose ids mean the same person at every site, such as the
    person_ids that synth writes with ``person_ids: shared``, or study_ids made from
    them. Two records from one site never count as a pair.

    Examples
    --------
        >>> import pandas as pd
        >>> a = pd.DataFrame({"study_id": ["1", "2", "3"]})
        >>> b = pd.DataFrame({"study_id": ["2", "3"]})
        >>> c = pd.DataFrame({"study_id": ["3", "9"]})
        >>> count_true_pairs([a, b, c])
        4
    """
    if not record_dfs:
        return 0
    rows = pd.concat(
        [
            pd.DataFrame({"record_id": df[column].astype(str), "site": site})
            for site, df in enumerate(record_dfs)
        ]
    )
    # An id that k sites hold gives k(k-1)/2 true pairs.
    sites_per_id = rows.drop_duplicates()["record_id"].value_counts()
    return int((sites_per_id * (sites_per_id - 1) // 2).sum())


def precision_recall(
    linkage_df: pd.DataFrame, true_pairs: int, column: str = "study_id"
) -> dict:
    """Return a linkage's precision and recall, and the pairs that they come from.

    Every pair of records from different sites in one group is a true positive (tp) if
    the two have the same id in ``column``, and a false positive (fp) if not. The rest
    of the ``true_pairs``, from ``count_true_pairs``, are false negatives (fn).

    Examples
    --------
        >>> import pandas as pd
        >>> linkages = pd.DataFrame({
        ...     "group_id": ["1", "1", "2", "2"],
        ...     "site": ["a", "b", "a", "b"],
        ...     "study_id": ["2", "2", "1", "3"],
        ... })
        >>> result = precision_recall(linkages, true_pairs=2)
        >>> result["tp"], result["fp"], result["fn"]
        (1, 1, 1)
    """
    rows = linkage_df[["group_id", "site"]].assign(
        record_id=linkage_df[column].astype(str)
    )
    rows = rows.drop_duplicates()

    # An id that k sites hold in a group gives k(k-1)/2 true pairs.
    sites_per_id = rows.groupby(["group_id", "record_id"]).size()
    tp = int((sites_per_id * (sites_per_id - 1) // 2).sum())

    # A group with n_s ids at site s, T in all, has (T² - Σ n_s²)/2
    # cross-site pairs.
    ids_per_site = rows.groupby(["group_id", "site"]).size()
    ids_per_group = ids_per_site.groupby(level="group_id").sum()
    pairs = int(((ids_per_group**2).sum() - (ids_per_site**2).sum()) // 2)
    fp = pairs - tp

    fn = true_pairs - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}


def f1_score(precision: float, recall: float) -> float:
    """Return the harmonic mean of precision and recall.

    Examples
    --------
        >>> f1_score(1.0, 1.0)
        1.0
        >>> f1_score(0.0, 0.0)
        0.0
        >>> f1_score(0.5, 0.5)
        0.5
    """
    return (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
