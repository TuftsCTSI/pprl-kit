"""Prepare field values for hashing, and check the fields' settings and id column."""

import re
from typing import TYPE_CHECKING, TypeGuard

from anyascii import anyascii

from . import _messages as msg
from . import _wording
from ._dates import is_date
from ._messages import Label
from ._settings import form_problems
from ._shared import (
    CHECKED_FIELD_KEYS,
    LONGEST_COLUMN,
    PERSON_KEY,
    is_column_name,
    is_number,
    is_own_column,
)

if TYPE_CHECKING:
    from ._checks import ValidationContext

_RE_NON_ALNUM = re.compile(r"[^A-Z0-9]")

# The characters that anyascii writes for any kind of apostrophe.
_WITHOUT_APOSTROPHES = str.maketrans("", "", "'`")


# A field's type decides how its values are prepared for hashing:
# - text ignores case, punctuation and word order.
# - date keeps its order, so that 1990-03-04 and 1990-04-03 hash differently.
# - zip and state have a fixed form, so that a ZIP code that lost its leading zero
#   (2101 for 02101) is an error, and not a different value.
FIELD_TYPES = ("text", "date", "zip", "state")


def prepare_text(value: object) -> str:
    """Prepare a text value so that word order, punctuation and case do not matter.

    An apostrophe is removed, so that O'Example matches OExample. Records are
    assumed to drop an apostrophe more often than they replace it with a space
    (O Example). Any other punctuation, such as a hyphen, becomes a space, so that
    a double name matches in either order.

    Examples
    --------
        >>> prepare_text("O'Example Last-Name")
        'LAST NAME OEXAMPLE'
        >>> prepare_text("Name-Last OExample")
        'LAST NAME OEXAMPLE'
        >>> prepare_text("1990-03-15")
        '03 15 1990'
        >>> prepare_text("02101-1234")
        '02101 1234'
        >>> prepare_text("")
        ''
        >>> prepare_text("--")
        ''
        >>> prepare_text(None)
        ''
        >>> prepare_text(12345)
        '12345'
    """
    if value is None:
        return ""
    text = anyascii(str(value)).translate(_WITHOUT_APOSTROPHES)
    return " ".join(sorted(_RE_NON_ALNUM.sub(" ", text.upper()).split()))


def prepare_date(value: str) -> str:
    """Prepare a date, written yyyy-mm-dd, by keeping its digits in order.

    Examples
    --------
        >>> prepare_date("1990-03-04")
        '19900304'
        >>> prepare_date("")
        ''
    """
    return value.replace("-", "")


PREPARERS = {
    "text": prepare_text,
    "date": prepare_date,
    "zip": prepare_text,
    "state": prepare_text,
}

# For each type with a fixed format, a check that a value has it. The value is not
# empty.
FORMATS = {
    "date": is_date,
    "zip": re.compile(r"[0-9]{5}").fullmatch,
    "state": re.compile(r"[A-Z]{2}").fullmatch,
}


# A field's share is the part of a record's bit positions that the field writes.
FIELD_KEYS = ("type", "share", "required_for_hashing")
# HKDF can make keys for only a few more fields than this.
MOST_FIELDS = 50
# How far the shares' total may be from 1. Numbers such as 0.1 are not exact in
# binary.
SHARES_TOLERANCE = 1e-9


def field_problems(fields: object, keys: tuple[str, ...] = FIELD_KEYS) -> list[str]:
    """List what is wrong with ``fields``, as messages.

    Each field must have exactly the settings ``keys``. If they include "share",
    the shares must add up to 1. A field cannot have the name of a column that pprl
    adds, such as study_id. If a field's name cannot name a column, its settings
    are not checked.

    >>> field = {"type": "date", "share": 0.25, "required_for_hashing": False}
    >>> field_problems({"dob": field, "zip": field | {"share": 0.75}})
    []
    >>> [problem] = field_problems({"dob": field, "zip": field | {"share": 0.5}})
    >>> problem.startswith("The shares of `fields` should add up to 1")
    True
    """
    if not isinstance(fields, dict) or not fields:
        return [
            msg.FIELDS_NOT_SETTINGS(value=_wording.supplied(_wording.shown(fields)))
        ]
    problems = []
    if len(fields) > MOST_FIELDS:
        problems.append(msg.FIELDS_TOO_MANY(most=MOST_FIELDS, count=len(fields)))
    if misnamed := [name for name in fields if not is_column_name(name)]:
        shown = (_wording.written(name, LONGEST_COLUMN) for name in misnamed)
        problems.append(
            msg.FIELD_NAMES_INVALID(
                fields=_wording.supplied_list(shown), longest=LONGEST_COLUMN
            )
        )
    for name, field in fields.items():
        if name not in misnamed:
            problems += _field_problems(name, field, keys)
    if "share" not in keys:
        return problems
    given = [f.get("share") if isinstance(f, dict) else None for f in fields.values()]
    shares = [share for share in given if _is_share(share)]
    if len(shares) == len(given):
        total = sum(shares)
        if abs(total - 1) > SHARES_TOLERANCE:
            shown_total = _wording.supplied(str(round(total, 9)))
            problems.append(msg.FIELD_SHARES_TOTAL(total=shown_total))
    return problems


def _field_problems(name: str, field: object, keys: tuple[str, ...]) -> list[str]:
    """List what is wrong with one field, whose name can name a column."""
    shown_name = _wording.supplied(name)
    place = msg.PLACE_FIELD(field=shown_name)
    problems = [msg.FIELD_RESERVED(field=shown_name)] if is_own_column(name) else []
    problems += form_problems(place, field, keys)
    if isinstance(field, dict):
        problems += _value_problems(shown_name, field)
    return problems


def _is_share(value: object) -> TypeGuard[float]:
    """Tell whether ``value`` can be a field's share."""
    return is_number(value) and 0 < value <= 1


def _value_problems(name: str, field: dict) -> list[str]:
    """List what is wrong with the values of the settings that ``field`` gives."""

    def shown(key: str) -> str:
        return _wording.supplied(_wording.shown(field[key]))

    problems = []
    if "type" in field and field["type"] not in FIELD_TYPES:
        problems.append(
            msg.FIELD_BAD_TYPE(
                field=name, value=shown("type"), types=_wording.listed(FIELD_TYPES)
            )
        )
    if "share" in field and not _is_share(field["share"]):
        problems.append(msg.FIELD_BAD_SHARE(field=name, value=shown("share")))
    if "required_for_hashing" in field and not isinstance(
        field["required_for_hashing"], bool
    ):
        value = shown("required_for_hashing")
        problems.append(msg.FIELD_BAD_REQUIRED(field=name, value=value))
    return problems


def check_fields(
    ctx: ValidationContext, fields: object, *, shares: bool = True
) -> dict | None:
    """Check the fields to hash, and return each field's type.

    If ``shares`` is False, the fields have no shares, as in a site's invitation.
    """
    keys = FIELD_KEYS if shares else CHECKED_FIELD_KEYS
    problems = field_problems(fields, keys)
    for problem in problems:
        ctx.fail(Label.FIELDS, problem)
    if problems or not isinstance(fields, dict):
        return None
    return field_types(fields)


def check_id_column(
    ctx: ValidationContext, id_column: object, fields: object = None
) -> bool:
    """Check `patient_id`, the column that holds a site's own id.

    It cannot be a field, or have the name of a column that pprl adds. The one
    exception is PERSON_KEY, because pprl pack replaces the id with it.
    """
    if not is_column_name(id_column):
        value = _wording.written(id_column, LONGEST_COLUMN)
        ctx.fail(
            Label.ID_COLUMN, msg.ID_COLUMN_INVALID(value=value, longest=LONGEST_COLUMN)
        )
        return False
    if is_own_column(id_column) and id_column != PERSON_KEY:
        value = _wording.supplied(id_column)
        ctx.fail(Label.ID_COLUMN, msg.ID_COLUMN_RESERVED(value=value))
        return False
    if isinstance(fields, dict) and id_column in fields:
        ctx.fail(
            Label.ID_COLUMN,
            msg.ID_COLUMN_IS_FIELD(value=_wording.supplied(id_column)),
        )
        return False
    return True


def field_types(fields: dict) -> dict:
    """Return each field's type. ``fields`` is already checked.

    >>> field_types({"dob": {"type": "date", "share": 1, "required_for_hashing": True}})
    {'dob': 'date'}
    """
    return {name: field["type"] for name, field in fields.items()}


def required_fields(fields: dict) -> list[str]:
    """List the fields that a record needs a value in to be hashed.

    ``fields`` is already checked.

    >>> dob = {"type": "date", "share": 1, "required_for_hashing": True}
    >>> required_fields({"dob": dob})
    ['dob']
    """
    return [name for name, field in fields.items() if field["required_for_hashing"]]


def field_shares(fields: dict) -> dict:
    """Return each field's share. ``fields`` is already checked.

    >>> dob = {"type": "date", "share": 1, "required_for_hashing": True}
    >>> field_shares({"dob": dob})
    {'dob': 1}
    """
    return {name: field["share"] for name, field in fields.items()}
