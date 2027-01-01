"""Test hashing and linkage against the answers of clkhash and anonlink.

pprl's hashing and grouping are adapted from clkhash and anonlink. Its Dice coefficient
is its own. It must give the same hashes and the same links as those libraries, bit for
bit. The answers in tests/expected/known_answers were made with clkhash 0.18.3+tufts.3
and anonlink 0.16.0+tufts.4:

- clkhash.json has records, and their hashes under several settings. Besides names, the
  records have artificial values: one repeated bigram, repeated words, more bigrams than
  bits, characters outside ASCII and outside the Basic Multilingual Plane, spaces, and
  single characters.
- anonlink.json has three files of hashes. For each of several thresholds, it has the
  candidate pairs between them, in order, and the groups that the probabilistic greedy
  solver makes of them. It also has each record's best score at each other file.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from pprl_kit import _encoding
from pprl_kit._encoding import hash_from_text, hash_text
from pprl_kit._hash import hash_all
from pprl_kit._link import _candidate_pairs, _comparing, _solved, best_scores
from pprl_kit._shared import STUDY_ID
from tests.helpers.paths import EXPECTED_DIR
from tests.helpers.project import HASHING

ANSWERS = EXPECTED_DIR / "known_answers"
CLKHASH = json.loads((ANSWERS / "clkhash.json").read_text("utf-8"))
ANONLINK = json.loads((ANSWERS / "anonlink.json").read_text("utf-8"))
HASHES = [[hash_from_text(h) for h in file] for file in ANONLINK["hashes"]]
SIZES = [len(file) for file in HASHES]
# Tiles of the default size, and tiles so small that every file takes many of them,
# which skips more of them.
TILES = {"default tiles": {}, "small tiles": {"_TILE_ROWS": 3, "_TILE_COLUMNS": 2}}


# Every case is hashed in this process. The cases with a record salt, which hashes the
# records out of order, are also hashed by two worker processes.
HASH_RUNS = [
    pytest.param(workers, case, id=f"{workers}-{case}")
    for case, answer in CLKHASH["cases"].items()
    for workers in ((1, 2) if "record_salt" in answer["settings"] else (1,))
]


@pytest.mark.parametrize(("workers", "case"), HASH_RUNS)
def test_hashes(workers: int, case: str) -> None:
    """Records have clkhash's hashes, with and without folds and salts.

    If worker processes hash them, each record's hash is still in its place.
    """
    # The answers give each field a weight, the length of the folded hash, and the
    # positions that all fields write as a multiple of that length (fill_ratio). A
    # field's share is its weight over all weights. The record is hashed into 2 **
    # xor_folds times the length, and fill is the share of those bits that the positions
    # set.
    weights = {
        name: spec["weight"] if isinstance(spec, dict) else spec
        for name, spec in CLKHASH["fields"].items()
    }
    fields = {
        name: {"share": weight / sum(weights.values())}
        for name, weight in weights.items()
    }
    # The answers give only the settings that a case uses.
    settings = dict(CLKHASH["cases"][case]["settings"])
    fill_ratio = settings.pop("fill_ratio")
    folds = settings.get("xor_folds", 0)
    hashing: dict = (
        HASHING
        | settings
        | {
            "bits": settings.pop("hash_length") << folds,
            "fill": 1 - math.exp(-fill_ratio / 2**folds),
        }
    )
    if hashing["record_salt"] is not None:
        hashing["record_salt"] = {"length": None} | hashing["record_salt"]
    rows = pd.DataFrame(CLKHASH["records"], columns=list(fields))
    rows.insert(0, STUDY_ID, [str(i) for i in range(len(rows))])
    hashed = hash_all(
        rows,
        CLKHASH["secret"],
        _encoding.settle(fields, hashing),
        workers,
        chunk_rows=3,
    )
    assert [hash_text(h) for h in hashed] == CLKHASH["cases"][case]["hashes"]


@pytest.mark.parametrize("tiles", TILES)
@pytest.mark.parametrize("run", ANONLINK["runs"], ids=lambda run: str(run["threshold"]))
def test_candidate_pairs_and_groups(
    run: dict, tiles: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Link finds anonlink's candidate pairs, in its order, and the same groups.

    The pairs include ties, empty hashes, and chains of records across three files.
    """
    for name, value in TILES[tiles].items():
        monkeypatch.setattr(_encoding, name, value)
    with _comparing(HASHES, 1) as compare:
        pairs = _candidate_pairs(
            compare, SIZES, run["threshold"], chunk_comparisons=200
        )
    sims, datasets, records = pairs
    assert list(sims) == run["sims"]
    assert [list(d) for d in datasets] == run["datasets"]
    assert [list(r) for r in records] == run["records"]
    groups = [[list(record) for record in group] for group in _solved(pairs)]
    assert groups == run["groups"]


@pytest.mark.parametrize("tiles", TILES)
def test_best_scores(tiles: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each record's best score at each other file is anonlink's best score."""
    for name, value in TILES[tiles].items():
        monkeypatch.setattr(_encoding, name, value)
    with _comparing(HASHES, 1) as compare:
        for pair, expected in ANONLINK["best"].items():
            first, second = map(int, pair.split(","))
            records = np.arange(SIZES[first])
            scores = best_scores(
                compare, first, records, second, SIZES[second], workers=1
            )
            assert list(scores) == expected, pair


@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.8, 0.95, 1.0])
@pytest.mark.parametrize("bits", [64, 1024, _encoding.HASH_LENGTH_MAX])
def test_every_pair_scored(bits: int, threshold: float) -> None:
    """The pairs found are those that a plain count of each pair's bits finds.

    Some hashes are copies with a few bits changed, and some set no bits or all of them.
    """
    rng = np.random.default_rng(bits)
    one = rng.random((40, bits)) < rng.uniform(0.3, 0.7, (40, 1))
    other = one ^ (rng.random(one.shape) < rng.choice([0, 0.02, 0.1, 0.5], (40, 1)))
    one[:2], other[1:3] = [[False], [True]], [[False], [True]]
    shared = one.astype(int) @ other.T.astype(int)
    total = one.sum(axis=1)[:, None] + other.sum(axis=1)
    expected = np.divide(2 * shared, total, out=np.zeros(shared.shape), where=total > 0)
    rows = [np.packbits(site, axis=1).view(np.int8) for site in (one, other)]
    sims, rows0, rows1 = _encoding.similar_pairs(*rows, threshold)
    found = {(i, j): s for s, i, j in zip(sims, rows0, rows1, strict=True)}
    assert len(found) == len(sims)
    assert found == {
        (i, j): expected[i, j] for i, j in np.argwhere(expected >= threshold)
    }
    best = _encoding.highest_similarities(*rows)
    assert best.tolist() == expected.max(axis=1).tolist()
