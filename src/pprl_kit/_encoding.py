"""Encode records as hashes, and score how alike two hashes are.

This is the only module that knows how pprl hashes. The others use:

- The settings: ``check_settings`` and ``settle``. A project's settings
  travel as one dict, its `hashing` settings, and only this module reads what
  is in it.
- Encoding: ``keyed_records`` and ``encode_chunk``.
- A hash as text: ``hash_text``, ``hash_from_text`` and ``hash_bits``.
- Comparing: ``similar_pairs`` and ``highest_similarities``, which score
  two hashes from 0 to 1.
- The same-secret check: ``bit_correlations`` and ``same_secret``.

Every hash in a project has the same number of bits, which is a whole number
of bytes. Two sites' hashes can be compared only if both were made with the
same secret, fields and settings.

The scheme is a Bloom filter for each record, scored by the Dice coefficient.
Its settings, which the coordinator writes in project.yml, are each an input
to hashing, in the order that hashing uses them:

- `bits`, the number of bits each record is hashed into, and `fill`, the
  share of them that a record with every field is expected to set (see
  ``_field_bits``). Like the fields' shares, a project chooses its own.
- `xor_folds`, the number of times each hash is then folded in half, or 0
  (see ``settle``). The link agent compares hashes of `bits` / 2 **
  `xor_folds` bits. Folding clears the bits set in both halves, so folded
  hashes have fewer bits set (see ``after_folding``) and score lower, and
  need their own threshold.
- `record_salt`, to salt each record by its own value of a field that is
  required for hashing (see ``_record_salt_values``), or null.

project.yml gives every one of them: pprl has no defaults. Everything else is
fixed here and is not a setting: the key derivation (HKDF-SHA256, with a
fixed label naming the protocol) and the encoding (keyed BLAKE2b). No log
holds any of the settings.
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

    from ._ui import ValidationContext

SETTINGS = ("bits", "fill", "xor_folds", "record_salt")
RECORD_SALT_KEYS = ("field", "length")

# The limits of `bits` and `fill`. A record is hashed into a power of 2 of
# bits, at most HASH_LENGTH_MAX: clkhash's MAX_LENGTH (see derived.data61.
# clkhash). Folded, the hash is still at least HASH_LENGTH_MIN bits long.
HASH_LENGTH_MIN = 64
HASH_LENGTH_MAX = 65_536
FILL_MAX = 0.98
# The most characters of a field that `record_salt` salts with. Salting with
# more of a value is no different from salting with all of it, which a
# `length` of null says.
RECORD_SALT_LENGTH_MAX = 64

# HKDF's info: a fixed label that ties the keys to this use. It is not a
# secret, and every project uses the same one; each project's own secret,
# which pprl bundles makes new, makes its keys its own. So HKDF needs no salt
# for the project, only the salt of a record's group (see _salted_records).
KDF_INFO = b"pprl CLK v1"
# The length of each field's key, in bytes.
KEY_SIZE = 64
# HKDF derives a key for each place in a record, in order: the record's row
# number, then its RECORD_COLUMNS, then its fields. Only the fields are
# hashed, so each field uses the key at its own place after the first
# KEY_PLACES_SKIPPED. Changing this would change every hash.
KEY_PLACES_SKIPPED = 1 + len(RECORD_COLUMNS)

# Below this correlation, two sites' hashes do not look made with one secret
# (see bit_correlations).
SAME_SECRET = 0.3
# With fewer records than this at a site, its bits say too little to check.
SAME_SECRET_RECORDS = 1000
# How many hashes bit_correlations counts at a time.
_BIT_CHUNK = 10_000


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def check_settings(ctx: ValidationContext, hashing: object, share_sets: list) -> None:
    """Check `hashing`, the block that holds every one of SETTINGS.

    ``share_sets`` lists each set of fields that the settings are used with.
    A set may be unusable; check_fields reports that.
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
    """Return the fewest bits a hash may have once folded: 8 for each field.

    It is never below HASH_LENGTH_MIN.

    >>> _least_length([{"a": {}, "b": {}}]), _least_length([dict.fromkeys(range(9))])
    (64, 72)
    """
    # pragma: no mutate start, any default below 8 fields gives HASH_LENGTH_MIN
    return max(HASH_LENGTH_MIN, 8 * max(map(len, share_sets), default=0))
    # pragma: no mutate end


def _check_bits(ctx: ValidationContext, value: object, least: int) -> None:
    """Check `bits`, the number of bits each record is hashed into.

    It must be a power of 2 within the limits above, and at least ``least``
    (see ``_least_length``).
    """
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
    """Check `fill`: a number above 0, up to the limit."""
    if not (is_number(value) and 0 < value <= FILL_MAX):
        ctx.fail(
            Label.FILL,
            msg.FILL_INVALID(
                value=_wording.supplied(_wording.shown(value)), hi=FILL_MAX
            ),
        )


def _is_bit_count(value: object) -> TypeGuard[int]:
    """Tell whether ``value`` is a power of 2 within the limits above.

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
    """Check `xor_folds`, which must be a whole number >= 0.

    Each fold halves the hash, which must keep at least ``least`` bits (see
    ``_least_length``), so a usable ``bits`` limits the folds. ``bits``
    itself may be unusable; _check_bits reports that.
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
    """Check `record_salt`, which must be None or a block of RECORD_SALT_KEYS.

    Its ``field`` must be in every one of ``share_sets``, and be required
    for hashing in each (see ``_salt_field_problems``). Its ``length`` must
    be a whole number from 1 to RECORD_SALT_LENGTH_MAX, or None for the
    field's whole value. A ``text`` field takes only None. A length that is
    not allowed is reported once, whatever the field.

    >>> from ._ui import ValidationContext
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

    ``settings`` holds the field's settings in each set of fields, and
    ``length`` is the salt's `length`. Settings that are not usable are
    reported where the fields are checked, and are skipped here.

    The field must be required for hashing. Otherwise every record without a
    value in it would get the same empty salt, and could match only other
    records without one. A ``text`` field salts by its whole value: its words
    are sorted before hashing, so its first characters are those of whichever
    word sorts first, and one word more or less can change them.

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

    A record writes positions at random, so some are written more than once:
    writing ``n`` × ``bits`` positions sets about 1 - e ** -``n`` of the
    bits. The record writes enough for ``fill`` of them to be set, and each
    field writes its share of those, at least 1. A record with an empty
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
    """How every record is hashed: what ``settle`` derives from the settings.

    ``fields`` are the fields hashed, in order, and ``bits`` the number of
    bit positions each one writes (see ``_field_bits``). Each record is
    hashed into `bits` bits, which ``xor_folds`` folds make ``hash_length``
    bits long. ``record_salt`` is the setting that salts each record's keys
    separately, if any (see ``_record_salt_values``).
    """

    fields: tuple[str, ...]
    bits: tuple[int, ...]
    hash_length: int
    xor_folds: int = 0
    record_salt: dict | None = None


def settle(fields: dict, hashing: dict) -> Encoding:
    """Settle how records are hashed, from ``fields`` and the hashing settings.

    ``fields`` and ``hashing``, which holds every one of SETTINGS, must already
    be checked. Each field's bits come from `bits` and `fill` (see
    ``_field_bits``).

    Records are hashed into `bits` bits, which are then folded in half
    `xor_folds` times.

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
    """Return the length of the hashes that link compares, and their share set.

    ``hashing`` must already be checked. The share is that of a record with
    every field, as `fill` is before folding. A fold keeps a bit where
    exactly one of the two halves has it, so a share p becomes 2 × p ×
    (1 - p), and `xor_folds` folds give (1 - (1 - 2 × `fill`) ** (2 **
    `xor_folds`)) / 2.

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

    ``rows`` is a DataFrame of the record columns and the fields, as
    Patients.rows holds them (see _patients). Every field's value is a string.

    Yield each group's positions in ``rows``, its records, and its keys, for
    ``encode_chunk``. A record is its fields' values, in order.

    With a `record_salt`, records with different salt values get different
    keys, so the same bigram sets different bits in them (see
    ``_record_salt_values``). Otherwise every record is in one group.
    """
    places = KEY_PLACES_SKIPPED + len(settled.fields)
    for salt, (positions, records) in _salted_records(rows, settled).items():
        keys = clkhash.field_keys(
            secret.encode("utf-8"), places, key_size=KEY_SIZE, salt=salt, info=KDF_INFO
        )
        yield positions, records, keys[KEY_PLACES_SKIPPED:]


def _salted_records(rows: pd.DataFrame, settled: Encoding) -> dict:
    """Group the records in ``rows`` by the HKDF salt each one uses.

    Each group gives the salt, the records' positions, and the records. A
    record is its fields' values, in order. Without a `record_salt`, all
    records are in one group, with no salt. With one, each record's salt is
    a zero byte followed by the record's own salt value.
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
    """Return each row's salt value for a project's `record_salt` setting.

    The value is the row's ``field``, as _patients prepared it,
    shortened to ``length`` characters, or whole if that is None. Only a
    ``date``, ``zip`` or ``state`` field is shortened, since a ``text``
    field's words are sorted.

    Only records with the same salt value can match. If two sites' records
    of the same patient have different values, the match is lost. The field
    is required for hashing, so every hashed record has a value.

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
    """Hash each of ``records``, which share their fields' ``keys``.

    Every hash has the same number of bits, which is a whole number of bytes.
    """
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

    Raise ValueError for any other text, even text that base64 would decode,
    such as a hash with a space or a line break in it.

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


def hash_bits(encoded: str) -> int:
    """Count the bits in a hash, written as text (see ``hash_text``).

    >>> hash_bits("qv8=")
    16
    """
    return 8 * len(base64.b64decode(encoded.encode("utf-8")))


# ---------------------------------------------------------------------------
# Comparing hashes
#
# Each function takes two sites' hashes as arrays, with one row of bytes for
# each hash.
# ---------------------------------------------------------------------------

# _dice_tiles compares tiles of rows: up to _TILE_ROWS rows of one file with as
# many rows of the other as keep the tile within _TILE_WORDS 64-bit words, so
# that its working arrays stay in the processor's cache.
_TILE_ROWS = 64
_TILE_WORDS = 1 << 15


def similar_pairs(
    rows0: np.ndarray, rows1: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the pairs of rows0 and rows1 whose similarity reaches ``threshold``.

    Return (similarities, row in rows0, row in rows1) for each such pair, in
    no particular order.
    """
    sims, i0, i1 = [np.empty(0)], [np.empty(0, np.uintc)], [np.empty(0, np.uintc)]
    for at0, at1, tile in _dice_tiles(rows0, rows1, threshold):
        found0, found1 = np.nonzero(tile >= threshold)
        sims.append(tile[found0, found1])
        i0.append(at0[found0].astype(np.uintc))
        i1.append(at1[found1].astype(np.uintc))
    return np.concatenate(sims), np.concatenate(i0), np.concatenate(i1)


def highest_similarities(rows0: np.ndarray, rows1: np.ndarray) -> np.ndarray:
    """Return each row of rows0's highest similarity with any row of rows1.

    A row's best is 0 when rows1 has no rows.
    """
    best = np.zeros(len(rows0))
    for at0, _, tile in _dice_tiles(rows0, rows1, 0.0):
        np.maximum.at(best, at0, tile.max(axis=1))
    return best


def _dice_tiles(
    rows0: np.ndarray, rows1: np.ndarray, threshold: float
) -> Generator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute the Dice coefficient between rows0 and rows1, a tile at a time.

    Yield (row numbers in rows0, row numbers in rows1, similarities), where
    the similarities are a matrix with a row for each of the first and a
    column for each of the second. Tiles whose pairs can't reach
    ``threshold`` are skipped (see _possible_counts), so a pair missing from
    every tile scores below it.

    The Dice coefficient of two rows is 2 × (bits set in both) / (bits set in
    one + bits set in the other), and 0 when neither has any bit set.
    """
    words0, words1 = _words(rows0), _words(rows1)
    counts0 = np.bitwise_count(words0).sum(axis=1)
    counts1 = np.bitwise_count(words1).sum(axis=1)
    # Sorting both by their count of set bits gives each tile a narrow range
    # of counts, so more tiles can be skipped. Only the speed depends on how
    # they are sorted and how large the tiles are, since every pair is
    # sorted again (see _candidate_pairs).
    # pragma: no mutate start, only the speed depends on these
    order0 = np.argsort(counts0, kind="stable")
    order1 = np.argsort(counts1, kind="stable")
    sorted1 = counts1[order1]
    width = words0.shape[1]
    tile0 = max(1, min(_TILE_ROWS, _TILE_WORDS // max(1, width)))
    tile1 = max(1, _TILE_WORDS // max(1, width * tile0))
    # pragma: no mutate end
    for start0 in range(0, len(order0), tile0):
        at0 = order0[start0 : start0 + tile0]
        block0 = words0[at0]
        low, high = _possible_counts(counts0[at0], threshold)
        first = int(np.searchsorted(sorted1, low))
        # pragma: no mutate start, the range is a bit wider than any count reached
        last = int(np.searchsorted(sorted1, high, side="right"))
        # pragma: no mutate end
        for start1 in range(first, last, tile1):
            at1 = order1[start1 : min(start1 + tile1, last)]
            both = np.bitwise_and(block0[:, None, :], words1[at1][None, :, :])
            shared = np.bitwise_count(both).sum(axis=2)
            total = counts0[at0][:, None] + counts1[at1][None, :]
            sims = np.divide(
                2 * shared,
                total,
                out=np.zeros(shared.shape),
                where=total > 0,  # pragma: no mutate, 1 bit in all shares none
            )
            yield at0, at1, sims


def _words(rows: np.ndarray) -> np.ndarray:
    """View ``rows`` as 64-bit words, or as bytes if a row is not whole words."""
    rows = np.ascontiguousarray(rows)
    # pragma: no mutate start, only the speed depends on the size of a word
    return rows.view(np.uint64 if rows.shape[1] % 8 == 0 else np.uint8)
    # pragma: no mutate end


def _possible_counts(counts: np.ndarray, threshold: float) -> tuple[float, float]:
    """Return the fewest and most set bits a row may have to reach ``threshold``.

    Two rows with p and q set bits have a Dice coefficient of at most
    2 × min(p, q) / (p + q). So a row with p bits can only reach a threshold
    t > 0 with a row of p × t / (2 - t) to p × (2 - t) / t bits. The range
    is widened by one bit at each end, so that rounding never drops a pair.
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
    """Correlate the bits set at each pair of sites, keyed by position in ``hashes``.

    For each pair, this is the correlation between how often each bit is set
    at one site and how often it is set at the other, rounded. It is None if
    a site has too few records, or if a site's bit shares never vary.

    A common bigram sets the same bits at every site that hashes with the
    same secret. So two such sites agree, whoever their patients are. With
    different secrets, the sites' bits are unrelated. The link agent
    could compute this from the hashes it already holds, so the check
    reveals nothing new.

    A high correlation shows one secret, but a low one does not prove two. A
    `record_salt` with many values spreads each bigram over different bits,
    and folding a very full hash leaves every bit set about equally often.
    Either can hide the agreement between sites that share a secret.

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
    """Tell whether a pair of sites' hashes look made with one secret.

    See ``bit_correlations``. A correlation of None shows nothing, so it is
    not held against them.

    >>> [same_secret(c) for c in (None, SAME_SECRET, SAME_SECRET - 0.001)]
    [True, True, False]
    """
    return correlation is None or correlation >= SAME_SECRET
