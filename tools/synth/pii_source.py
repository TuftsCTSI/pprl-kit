"""Draw identifying information: dates of birth, names and addresses.

Another source can replace this module, if it has the same three functions:
``draw_birth_date``, ``draw_name`` and ``draw_address``.

Names and addresses come from Mimesis (US English locale). Each draw reseeds the
provider from the scenario's seed, so nothing depends on global random state or on
earlier draws. The pinned Mimesis version fixes the output.
"""

import calendar
import functools
from datetime import date
from typing import TYPE_CHECKING

from mimesis import Address, Person
from mimesis.locales import Locale

from .seeded_random import draw_between

if TYPE_CHECKING:
    import random

# The years of birth, both included, unless the scenario gives `birth_years`.
FIRST_BIRTH_YEAR = 1930
LAST_BIRTH_YEAR = 2010


def draw_birth_date(
    rng: random.Random,
    first_year: int = FIRST_BIRTH_YEAR,
    last_year: int = LAST_BIRTH_YEAR,
) -> date:
    """Draw a date of birth: the year, then the month, then the day."""
    year = draw_between(rng, first_year, last_year)
    month = draw_between(rng, 1, 12)
    day = draw_between(rng, 1, calendar.monthrange(year, month)[1])
    return date(year, month, day)


# There is one provider of each kind, because reading its data takes far longer than a
# draw.
@functools.cache
def _person() -> Person:
    """Return the name provider."""
    return Person(Locale.EN)


@functools.cache
def _address() -> Address:
    """Return the address provider."""
    return Address(Locale.EN)


def draw_name(seed: int) -> tuple[str, str]:
    """Draw a first and last name."""
    person = _person()
    person.reseed(seed)
    return person.first_name(), person.last_name()


def draw_address(seed: int) -> tuple[str, str, str]:
    """Draw a city, a two-letter state abbreviation and a five-digit ZIP code.

    The three are drawn independently, so they do not agree with each other.
    """
    address = _address()
    address.reseed(seed)
    return address.city(), address.state(abbr=True), address.zip_code()
