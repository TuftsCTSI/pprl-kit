"""Encode records as hashes, and score how alike two hashes are.

Only this module knows how pprl hashes, and what the project's `hashing` settings mean.

Two sites' hashes can be compared only if both were made with the same secret, fields
and settings.

The scheme is a Bloom filter for each record, scored by the Dice coefficient. In every
project, the keys come from HKDF-SHA256, and the bits from keyed BLAKE2b. These are the
settings, in the order that hashing uses them:

- `bits` is the number of bits that each record is hashed into. `fill` is the share of
  them that a record with every field is expected to set.
- `xor_folds` is how many times each hash is then folded in half. Folding clears the
  bits set in both halves. So folded hashes score lower, and need their own threshold.
- `record_salt` salts each record by its own value of a field, or is null.

project.yml must give every setting, because pprl has no defaults. No log holds any of
them.
"""

import base64
import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard

import numpy as np
from bitarray import bitarray

from . import _messages as msg
from . import _wording
from ._messages import Label
from ._schema import field_shares
from ._settings import form_problems
from ._shared import RECORD_COLUMNS, is_number, is_text, is_whole_number, paired
from .derived.data61 import clkhash

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    import pandas as pd

    from ._checks import ValidationContext

SETTINGS = ("bits", "fill", "xor_folds", "record_salt")
RECORD_SALT_KEYS = ("field", "length")

# A folded hash also has at least HASH_LENGTH_MIN bits. HASH_LENGTH_MAX is the most that
# clkhash allows.
HASH_LENGTH_MIN = 64
HASH_LENGTH_MAX = 65_536
FILL_MAX = 0.98
# To salt with more of a value is the same as to salt with all of it, for which
# `length` is null.
RECORD_SALT_LENGTH_MAX = 64

# HKDF's info: a fixed label that ties the keys to this use. It is not a secret, and
# every project uses the same one. Each project has a new secret, which makes its keys
# its own. So HKDF needs no salt for the project, only the salt of a record.
KDF_INFO = b"pprl CLK v1"
KEY_SIZE = 64  # Bytes in each field's key
# HKDF makes a key for each of these, in order: a record's row number, its
# RECORD_COLUMNS and its fields. Only the fields are hashed, so the first keys are not
# used. A change to this would change every hash.
KEY_PLACES_SKIPPED = 1 + len(RECORD_COLUMNS)

# Below this correlation, two sites' hashes do not look made with one secret.
SAME_SECRET = 0.3
# With fewer records than this, a site's bits say too little to check.
SAME_SECRET_RECORDS = 1000
_BIT_CHUNK = 10_000  # How many hashes to count the bits of at a time


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def check_settings(ctx: ValidationContext, hashing: object, share_sets: list) -> None:
    """Check the project's `hashing` settings.

    ``share_sets`` lists each set of fields that the settings are used with. A set that
    cannot be used is skipped, because the check of the fields reports it.
    """
    for problem in form_problems(msg.PLACE_HASHING, hashing, SETTINGS):
        ctx.fail(Label.HASHING, problem)
    if not isinstance(hashing, dict):
        return
    share_sets = [fields for fields in share_sets if isinstance(fields, dict)]
    least = _least_length(share_sets)
    if "bits" in hashing:
        _check_bits(ctx, hashing["bits"], least)
    if "fill" in hashing:
        _check_fill(ctx, hashing["fill"])
    if "xor_folds" in hashing:
        _check_xor_folds(ctx, hashing["xor_folds"], hashing.get("bits"), least)
    if "record_salt" in hashing:
        _check_record_salt(ctx, hashing["record_salt"], share_sets)


def _least_length(share_sets: list) -> int:
    """Return the fewest bits that a folded hash may have: 8 for each field.

    >>> _least_length([{"a": {}, "b": {}}]), _least_length([dict.fromkeys(range(9))])
    (64, 72)
    """
    # pragma: no mutate start, any default below 8 fields gives HASH_LENGTH_MIN
    return max(HASH_LENGTH_MIN, 8 * max(map(len, share_sets), default=0))
    # pragma: no mutate end


def _check_bits(ctx: ValidationContext, value: object, least: int) -> None:
    """Check `bits`, which must be a power of 2, and at least ``least``."""
    if not (_is_bit_count(value) and least <= value):
        ctx.fail(
            Label.BITS,
            msg.BITS_INVALID(
                value=_wording.supplied(_wording.shown(value)),
                lo=HASH_LENGTH_MIN,
                hi=HASH_LENGTH_MAX,
            ),
        )


def _check_fill(ctx: ValidationContext, value: object) -> None:
    """Check `fill`, the share of bits that a complete record is expected to set."""
    if not (is_number(value) and 0 < value <= FILL_MAX):
        ctx.fail(
            Label.FILL,
            msg.FILL_INVALID(
                value=_wording.supplied(_wording.shown(value)), hi=FILL_MAX
            ),
        )


def _is_bit_count(value: object) -> TypeGuard[int]:
    """Tell whether ``value`` can be `bits`, before the number of fields limits it.

    >>> [_is_bit_count(v) for v in (1024, 1000, 32, 2**17, True)]
    [True, False, False, False, False]
    """
    return (
        is_whole_number(value)
        and HASH_LENGTH_MIN <= value <= HASH_LENGTH_MAX
        and value.bit_count() == 1
    )


def _check_xor_folds(
    ctx: ValidationContext, value: object, bits: object, least: int
) -> None:
    """Check `xor_folds`. The folded hash must keep at least ``least`` bits.

    ``bits`` can be unusable, which its own check reports.
    """
    if type(value) is not int or value < 0:
        ctx.fail(
            Label.XOR_FOLDS,
            msg.XOR_FOLDS_INVALID(value=_wording.supplied(_wording.shown(value))),
        )
        return
    if not (_is_bit_count(bits) and least <= bits):
        return
    most = (bits // least).bit_length() - 1
    if value > most:
        ctx.fail(
            Label.XOR_FOLDS,
            msg.XOR_FOLDS_TOO_MANY(value=value, bits=bits, most=most, least=least),
        )


def _check_record_salt(ctx: ValidationContext, value: object, share_sets: list) -> None:
    """Check `record_salt`, which must be None or give a field and a length.

    The field must be in every one of ``share_sets``. A length of None means the field's
    whole value.

    >>> from ._checks import ValidationContext
    >>> ctx = ValidationContext()
    >>> text = {"type": "text", "required_for_hashing": True}
    >>> _check_record_salt(ctx, {"field": "name", "length": 0}, [{"name": text}])
    >>> len(ctx.rows)
    1
    """
    if value is None:
        return
    for problem in form_problems(msg.PLACE_RECORD_SALT, value, RECORD_SALT_KEYS):
        ctx.fail(Label.RECORD_SALT, problem)
    if not isinstance(value, dict):
        return
    field, length = value.get("field"), value.get("length")
    is_field = is_text(field) and all(field in fields for fields in share_sets)
    if "field" in value and not is_field:
        ctx.fail(
            Label.RECORD_SALT,
            msg.RECORD_SALT_NOT_A_FIELD(value=_wording.supplied(_wording.shown(field))),
        )
    length_ok = length is None or (
        is_whole_number(length) and 1 <= length <= RECORD_SALT_LENGTH_MAX
    )
    if not length_ok:
        ctx.fail(
            Label.RECORD_SALT,
            msg.RECORD_SALT_LENGTH_INVALID(
                value=_wording.supplied(_wording.shown(length)),
                hi=RECORD_SALT_LENGTH_MAX,
            ),
        )
    if is_field:
        settings = [fields[field] for fields in share_sets]
        cut = length if length_ok else None  # A bad length is reported above.
        for problem in _salt_field_problems(str(field), settings, cut):
            ctx.fail(Label.RECORD_SALT, problem)


def _salt_field_problems(field: str, settings: list, length: object) -> list[str]:
    """List what is wrong with salting by ``field``, as messages.

    ``settings`` holds the field's settings in each set of fields. Settings that cannot
    be used are skipped, because the check of the fields reports them.

    The field must be required for hashing. If not, every record without a value in it
    would get the same empty salt, and could match only other records without one.

    A ``text`` field must salt with its whole value. Its words are sorted before
    hashing, so one word more or less can change its first characters.

    >>> text = {"type": "text", "required_for_hashing": False}
    >>> len(_salt_field_problems("name", [text], 3))
    2
    >>> _salt_field_problems("name", [text | {"required_for_hashing": True}], None)
    []
    """
    blocks = [each for each in settings if isinstance(each, dict)]
    shown = _wording.supplied(field)
    problems = []
    if length is not None and any(each.get("type") == "text" for each in blocks):
        problems.append(msg.RECORD_SALT_LENGTH_TEXT(field=shown, length=length))
    if any(each.get("required_for_hashing") is False for each in blocks):
        problems.append(msg.RECORD_SALT_NOT_REQUIRED(field=shown))
    return problems


def _field_bits(fields: dict, bits: int, fill: float) -> dict:
    """Return the number of bit positions that each field writes.

    A record writes positions at random, so it writes some more than once. To write
    ``n`` × ``bits`` positions sets about 1 - e ** -``n`` of the bits. Together, the
    fields write enough for ``fill`` of the bits to be set. A record with an empty
    field, or with repeated bigrams, sets fewer.

    >>> fields = {"name": {"share": 0.75}, "dob": {"share": 0.25}}
    >>> _field_bits(fields, 1024, 0.5)
    {'name': 532, 'dob': 177}
    """
    positions = -math.log1p(-fill) * bits
    return {
        name: max(1, round(share * positions))
        for name, share in field_shares(fields).items()
    }


@dataclass(frozen=True)
class Encoding:
    """How every record is hashed, as ``settle`` works it out from the settings.

    ``bits`` gives the number of bit positions that each of the ``fields`` writes.
    ``hash_length`` is the number of bits in a hash after folding.
    """

    fields: tuple[str, ...]
    bits: tuple[int, ...]
    hash_length: int
    xor_folds: int = 0
    record_salt: dict | None = None


def settle(fields: dict, hashing: dict) -> Encoding:
    """Work out how records are hashed, from ``fields`` and ``hashing``, both checked.

    >>> hashing = {"bits": 1024, "fill": 0.5, "xor_folds": 1,
    ...            "record_salt": None}
    >>> fields = {"name": {"share": 0.5}, "dob": {"share": 0.5}}
    >>> settled = settle(fields, hashing)
    >>> settled.fields, settled.bits, settled.hash_length
    (('name', 'dob'), (355, 355), 512)
    """
    bits = _field_bits(fields, hashing["bits"], hashing["fill"])
    return Encoding(
        fields=tuple(bits),
        bits=tuple(bits.values()),
        hash_length=hashing["bits"] >> hashing["xor_folds"],
        xor_folds=hashing["xor_folds"],
        record_salt=hashing["record_salt"],
    )


def after_folding(hashing: dict) -> tuple[int, float]:
    """Return the length of a folded hash, and the share of its bits that are set.

    ``hashing`` must be checked. The share is for a record with every field, as `fill`
    is before folding. A fold sets a bit where exactly one of the two halves has it set.
    So each fold turns a share p into 2 × p × (1 - p).

    >>> hashing = {"bits": 4096, "fill": 0.159, "xor_folds": 2, "record_salt": None}
    >>> length, share = after_folding(hashing)
    >>> length, round(share, 2)
    (1024, 0.39)
    """
    folds = hashing["xor_folds"]
    share = (1 - (1 - 2 * hashing["fill"]) ** (2**folds)) / 2
    return hashing["bits"] >> folds, share


# ---------------------------------------------------------------------------
# Encoding records
# ---------------------------------------------------------------------------


def keyed_records(
    rows: pd.DataFrame, secret: str, settled: Encoding
) -> Generator[tuple[Sequence[int], list[tuple[str, ...]], tuple[bytes, ...]]]:
    """Group the records in ``rows`` by the keys that each one is hashed with.

    ``rows`` holds the record columns, and the fields prepared for hashing. Yield each
    group's positions in ``rows``, its records and its keys. A record is the values of
    its fields, in order.

    With a `record_salt`, records with different salt values get different keys. So the
    same bigram sets different bits in them. Without one, every record is in one group.
    """
    places = KEY_PLACES_SKIPPED + len(settled.fields)
    for salt, (positions, records) in _salted_records(rows, settled).items():
        keys = clkhash.field_keys(
            secret.encode("utf-8"), places, key_size=KEY_SIZE, salt=salt, info=KDF_INFO
        )
        yield positions, records, keys[KEY_PLACES_SKIPPED:]


def _salted_records(rows: pd.DataFrame, settled: Encoding) -> dict:
    """Group the records in ``rows`` by the HKDF salt that each one uses.

    Each salt has its records' positions, and the records. Without a `record_salt`, the
    salt is None. With one, it is a zero byte and then the record's salt value.
    """
    # pragma: no mutate start, an index of None leaves it out as False does
    records = list(rows[list(settled.fields)].itertuples(index=False, name=None))
    # pragma: no mutate end
    if settled.record_salt is None:
        return {None: (range(len(records)), records)}
    groups = {}
    for place, (record, value) in enumerate(
        paired(records, _record_salt_values(rows, settled.record_salt))
    ):
        salt = b"\0" + value.encode("utf-8")
        places, salted = groups.setdefault(salt, ([], []))
        places.append(place)
        salted.append(record)
    return groups


def _record_salt_values(rows: pd.DataFrame, record_salt: dict) -> pd.Series:
    """Return each row's salt value: its field, cut to `length` characters.

    Only records with the same salt value can match. If two sites' records of one
    patient have different values, the match is lost.

    >>> import pandas as pd
    >>> rows = pd.DataFrame({"zip": ["02101", "", "10001"]})
    >>> list(_record_salt_values(rows, {"field": "zip", "length": 3}))
    ['021', '', '100']
    >>> list(_record_salt_values(rows, {"field": "zip", "length": None}))
    ['02101', '', '10001']
    """
    return rows[record_salt["field"]].str[: record_salt["length"]]


def encode_chunk(
    records: Sequence[tuple[str, ...]], keys: tuple[bytes, ...], settled: Encoding
) -> list[bitarray]:
    """Hash each of ``records``, which share their fields' ``keys``."""
    return [
        clkhash.encode(
            record,
            keys,
            settled.bits,
            length=settled.hash_length,
            xor_folds=settled.xor_folds,
        )
        for record in records
    ]


# ---------------------------------------------------------------------------
# A hash as text
# ---------------------------------------------------------------------------


def hash_text(clk: bitarray) -> str:
    """Write a hash as text: its bytes, in base64.

    >>> hash_text(bitarray("1010101011111111"))
    'qv8='
    """
    return base64.b64encode(clk.tobytes()).decode("ascii")


def hash_from_text(text: str) -> bitarray:
    """Read a hash that ``hash_text`` wrote.

    Raise ValueError for any other text, even if base64 can decode it.

    >>> hash_from_text("qv8=")
    bitarray('1010101011111111')
    >>> hash_from_text("qv8= ")
    Traceback (most recent call last):
    ...
    ValueError: not a hash as pprl hash writes one
    """
    clk = bitarray()
    clk.frombytes(base64.b64decode(text.encode("utf-8")))
    if hash_text(clk) != text:
        reason = "not a hash as pprl hash writes one"
        raise ValueError(reason)
    return clk


# ---------------------------------------------------------------------------
# Comparing hashes
#
# Each function takes two sites' hashes as arrays, with one row of bytes for
# each hash.
# ---------------------------------------------------------------------------

# A tile compares up to _TILE_ROWS hashes of one site with up to _TILE_COLUMNS of the
# other, so that its arrays stay in the processor's cache.
_TILE_ROWS = 64
_TILE_COLUMNS = 1024
# The comparison of a tile stops early if at most this share of its pairs is left.
_FEW_LEFT = 0.01


@dataclass(frozen=True)
class _Sorted:
    """A site's hashes, sorted by how many bits they set.

    ``order`` is the row number of each hash, and ``counts`` is how many bits it sets.
    ``words`` has a row for each hash, and ``columns`` is the same with a column for
    each. ``rest`` says how many bits each hash sets after its first n words, for each n
    at which a comparison can stop early.
    """

    order: np.ndarray
    counts: np.ndarray
    words: np.ndarray
    columns: np.ndarray
    rest: dict[int, np.ndarray]


def similar_pairs(
    rows0: np.ndarray, rows1: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the pairs of rows0 and rows1 whose similarity is at least ``threshold``.

    Return (similarities, rows in rows0, rows in rows1), in no particular order.
    """
    one, other = _sorted_hashes(rows0), _sorted_hashes(rows1)
    sims, i0, i1 = [np.empty(0)], [np.empty(0, np.uintc)], [np.empty(0, np.uintc)]
    for tile0, tile1 in _tiles(one.counts, other.counts, threshold):
        found0, found1 = _candidates(one, other, tile0, tile1, threshold)
        found0, found1 = found0 + tile0.start, found1 + tile1.start
        both = one.words[found0] & other.words[found1]
        shared = np.bitwise_count(both).sum(axis=1)
        found = _dice(shared, one.counts[found0], other.counts[found1])
        similar = found >= threshold
        sims.append(found[similar])
        i0.append(one.order[found0[similar]].astype(np.uintc))
        i1.append(other.order[found1[similar]].astype(np.uintc))
    return np.concatenate(sims), np.concatenate(i0), np.concatenate(i1)


def highest_similarities(rows0: np.ndarray, rows1: np.ndarray) -> np.ndarray:
    """Return the highest similarity of each row of rows0 with any row of rows1.

    It is 0 if rows1 has no rows.
    """
    one, other = _sorted_hashes(rows0), _sorted_hashes(rows1)
    best = np.zeros(len(rows0))
    for tile0, tile1 in _tiles(one.counts, other.counts, 0.0):
        shared = _no_bits(one, tile0, tile1)
        for word, column in paired(one.words[tile0].T, other.columns[:, tile1]):
            shared += np.bitwise_count(word[:, None] & column)
        sims = _dice(shared, one.counts[tile0][:, None], other.counts[tile1])
        at = one.order[tile0]
        best[at] = np.maximum(best[at], sims.max(axis=1))
    return best


def _sorted_hashes(rows: np.ndarray) -> _Sorted:
    """Sort a site's hashes by how many bits they set."""
    words = _words(rows)
    counts = np.bitwise_count(words).sum(axis=1, dtype=np.int64)
    order = np.argsort(counts, kind="stable")
    words = words[order]
    # pragma: no mutate start, only the speed depends on where a comparison can stop
    stops = (words.shape[1] // 4, words.shape[1] // 2)
    # pragma: no mutate end
    return _Sorted(
        order=order,
        counts=counts[order],
        words=words,
        columns=np.ascontiguousarray(words.T),
        rest={
            n: np.bitwise_count(words[:, n:]).sum(axis=1, dtype=np.int64) for n in stops
        },
    )


def _tiles(
    counts0: np.ndarray, counts1: np.ndarray, threshold: float
) -> Generator[tuple[slice, slice]]:
    """Yield the ranges of hashes that each tile compares.

    ``counts0`` and ``counts1`` are how many bits each hash sets, sorted. So the hashes
    of a tile set similar numbers of bits, and a tile is skipped if no pair in it can
    reach ``threshold``.
    """
    for start0 in range(0, len(counts0), _TILE_ROWS):
        tile0 = slice(start0, min(start0 + _TILE_ROWS, len(counts0)))
        low, high = _possible_counts(counts0[tile0], threshold)
        first = int(np.searchsorted(counts1, low))
        # pragma: no mutate start, the range is a bit wider than any count reached
        last = int(np.searchsorted(counts1, high, side="right"))
        # pragma: no mutate end
        for start1 in range(first, last, _TILE_COLUMNS):
            yield tile0, slice(start1, min(start1 + _TILE_COLUMNS, last))


def _candidates(
    one: _Sorted, other: _Sorted, tile0: slice, tile1: slice, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Find the pairs in a tile that may reach ``threshold``, by their place in it.

    Every pair that reaches it is found. After some of the words, a pair can share at
    most the bits that it shares so far, and the fewer of the bits that each hash still
    has. If few pairs can reach the threshold, the other words are not compared.
    """
    # Half a bit less than the pair needs, so that rounding never drops a pair.
    needed = threshold * (one.counts[tile0][:, None] + other.counts[tile1]) - 0.5
    shared = _no_bits(one, tile0, tile1)
    block = one.words[tile0]
    for n, column in enumerate(other.columns[:, tile1]):
        shared += np.bitwise_count(block[:, n, None] & column)
        if n + 1 in one.rest:
            rest = np.minimum(one.rest[n + 1][tile0][:, None], other.rest[n + 1][tile1])
            possible = 2 * (shared + rest) >= needed
            # pragma: no mutate start, only the speed depends on when this stops
            if np.count_nonzero(possible) <= _FEW_LEFT * possible.size:
                return np.nonzero(possible)
            # pragma: no mutate end
    return np.nonzero(2 * shared.astype(np.int64) >= needed)


def _no_bits(one: _Sorted, tile0: slice, tile1: slice) -> np.ndarray:
    """Return a count of 0 for each pair in a tile, in a type that holds every count."""
    bits = one.words.shape[1] * one.words.itemsize * 8
    shape = tile0.stop - tile0.start, tile1.stop - tile1.start
    return np.zeros(shape, np.min_scalar_type(bits))


def _dice(shared: np.ndarray, counts0: np.ndarray, counts1: np.ndarray) -> np.ndarray:
    """Return the Dice coefficient of each pair.

    It is 2 × (bits set in both) / (bits set in one + bits set in the other), and 0 if
    neither has a bit set.
    """
    total = counts0 + counts1
    return np.divide(
        2 * shared.astype(np.int64),
        total,
        out=np.zeros(shared.shape),
        where=total > 0,  # pragma: no mutate, 1 bit in all shares none
    )


def _words(rows: np.ndarray) -> np.ndarray:
    """View ``rows`` as 64-bit words, or as bytes if a row is not whole words."""
    rows = np.ascontiguousarray(rows)
    # pragma: no mutate start, only the speed depends on the size of a word
    return rows.view(np.uint64 if rows.shape[1] % 8 == 0 else np.uint8)
    # pragma: no mutate end


def _possible_counts(counts: np.ndarray, threshold: float) -> tuple[float, float]:
    """Return the fewest and most set bits a row may have to reach ``threshold``.

    Two rows with p and q set bits have a Dice coefficient of at most
    2 × min(p, q) / (p + q). So a row with p bits can reach a threshold t > 0 only with
    a row of p × t / (2 - t) to p × (2 - t) / t bits. The range is one bit wider at each
    end, so that rounding never drops a pair.
    """
    # pragma: no mutate start, a wider range only compares more pairs
    if threshold <= 0:
        return -np.inf, np.inf
    low, high = int(counts.min()), int(counts.max())
    return low * threshold / (2 - threshold) - 1, high * (2 - threshold) / threshold + 1
    # pragma: no mutate end


# ---------------------------------------------------------------------------
# The same-secret check
# ---------------------------------------------------------------------------


def _bit_shares(hashes: list[bitarray]) -> np.ndarray:
    """Return the share of a site's ``hashes`` that set each bit.

    >>> _bit_shares([bitarray("11000000"), bitarray("10000001")]).tolist()
    [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    """
    counts = 0
    # pragma: no mutate start, strict is False by default, and numpy takes any
    # negative length as -1
    for chunk in itertools.batched(hashes, _BIT_CHUNK, strict=False):
        rows = np.frombuffer(b"".join(chunk), np.uint8).reshape(len(chunk), -1)
        # pragma: no mutate end
        counts = counts + np.unpackbits(rows, axis=1).sum(axis=0)
    return np.asarray(counts / len(hashes))


def bit_correlations(hashes: list[list[bitarray]]) -> dict:
    """Correlate how often each bit is set at each pair of sites.

    The result is keyed by the sites' positions in ``hashes``. It is None if a site has
    too few records, or sets every bit equally often.

    A common bigram sets the same bits at every site that uses the same secret. So two
    such sites agree, whoever their patients are. With different secrets, the sites'
    bits are unrelated. The link agent already holds the hashes, so this reveals nothing
    new to them.

    A high correlation shows one secret, but a low one does not prove two. A
    `record_salt` with many values spreads each bigram over different bits. Folding a
    very full hash leaves every bit set about equally often. Either can hide that two
    sites share a secret.

    >>> one = [bitarray("11000000")] * SAME_SECRET_RECORDS
    >>> half = one[:500] + [bitarray("10100000")] * 500
    >>> bit_correlations([one, half, one[1:]])
    {(0, 1): 0.816, (0, 2): None, (1, 2): None}
    """
    shares = [_bit_shares(h) if len(h) >= SAME_SECRET_RECORDS else None for h in hashes]
    found = {}
    for i, j in itertools.combinations(range(len(hashes)), 2):
        first, second = shares[i], shares[j]
        apart = first is None or second is None or not (first.std() and second.std())
        found[(i, j)] = (
            None if apart else round(float(np.corrcoef(first, second)[0, 1]), 3)
        )
    return found


def same_secret(correlation: float | None) -> bool:
    """Tell whether two sites' hashes look made with one secret.

    A correlation of None shows nothing, so it counts as one secret.

    >>> [same_secret(c) for c in (None, SAME_SECRET, SAME_SECRET - 0.001)]
    [True, True, False]
    """
    return correlation is None or correlation >= SAME_SECRET
