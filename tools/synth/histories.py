"""Generate an individual's history, and decide which sites record each part.

Each clinical module that the individual has draws groups of events. A site can record a
group if it is one of the individual's sites, and its ``site_coverage`` includes the
module. The ``event_sharing`` chances decide whether one of those sites records the
group, or several, or all of them. One site gets the group as drawn. Each other site
records an identical copy, or, with chance ``same_month``, a redrawn copy with new
values on a day in the same month. A routine exam is never redrawn, so each one stays a
single visit on its own date.

Each module has two random streams per individual. One first decides whether the
individual has the module, and then draws the history. The other decides which sites
record it. So a change to one module, or to how events are shared, never changes what
another module draws.
"""

from typing import TYPE_CHECKING

from .clinical_modules import (
    MODULES,
    EventGroup,
    History,
    day_in_same_month,
)
from .omop_cdm import known_table
from .scenario import EVENT_SHARING_KEYS, Individual, Scenario, read_event
from .seeded_random import (
    draw_between,
    first_of_rates,
    happens,
    seeded_rng,
    shuffled,
)

if TYPE_CHECKING:
    import random


def generated_events(scenario: Scenario, individual: Individual, person: dict) -> list:
    """Generate the events of each clinical module the individual has, with their sites.

    ``person`` is the individual's true OMOP person row.
    """
    events = []
    for use in individual.modules:
        rng = seeded_rng(scenario.seed, individual.individual_id, "module", use.name)
        if not happens(rng, use.prevalence):
            continue
        years = scenario.measurement_years
        if years is None:  # Never: a scenario with modules must give years.
            raise AssertionError
        history = History(
            module=use.name,
            rng=rng,
            person=person,
            first_year=years[0],
            last_year=years[1],
            care_sites=list(scenario.row_names.get("care_site", {})),
        )
        MODULES[use.name](history)
        sharing_rng = seeded_rng(
            scenario.seed, individual.individual_id, "sharing", use.name
        )
        for group in history.groups:
            for sites, rows, visit in recorded_copies(
                sharing_rng, scenario, individual, group
            ):
                events.extend(_clinical_events(scenario, rows, visit, sites))
    return events


def recorded_copies(
    rng: random.Random, scenario: Scenario, individual: Individual, group: EventGroup
) -> list:
    """Decide which sites record ``group``, and what each one records.

    Return ``[(sites, rows, visit)]``: first the group as drawn, and then each redrawn
    copy, with its one site.

    The draws are, in order: how many sites record the group, the order of the sites,
    and then, for each site after the first, whether its copy is redrawn, the copy's
    day, and its values. Make every draw, whether or not it is used, so that the stream
    stays in step.
    """
    sharing = scenario.event_sharing
    can_record = [
        site for site in individual.sites if sharing.covers(site, group.module)
    ]
    how_many = EVENT_SHARING_KEYS[first_of_rates(rng, sharing.rates)]
    recipients = shuffled(rng, can_record)[: _site_count(rng, how_many, can_record)]
    if not recipients:
        return []
    same_copy = [recipients[0]]
    redrawn = []
    for site in recipients[1:]:
        is_redrawn = happens(rng, sharing.same_month)
        day = day_in_same_month(rng, group.day)
        rows = group.make(rng, day)
        if is_redrawn and group.visit is None:
            redrawn.append(([site], rows, None))
        else:
            same_copy.append(site)
    in_site_order = [site for site in individual.sites if site in same_copy]
    return [(in_site_order, group.events, group.visit), *redrawn]


# "Several" means from 2 sites to all but one, so it needs at least this many.
_FEWEST_FOR_SEVERAL = 3


def _site_count(rng: random.Random, sharing: str, sites: list) -> int:
    """Draw how many sites record a group. With too few for several, all of them do."""
    several = draw_between(rng, 2, max(len(sites) - 1, 2))
    if sharing == "one_site":
        return 1
    if sharing == "several_sites" and len(sites) >= _FEWEST_FOR_SEVERAL:
        return several
    return len(sites)


def _clinical_events(
    scenario: Scenario, rows: list, visit: dict | None, sites: list
) -> list:
    """Read each drawn row as an event in the YAML is read."""
    events = []
    for table_name, columns in rows:
        table = known_table(table_name)  # Every module's tables exist.
        entry = dict(columns)
        if visit is not None and table.links_to_visit:
            entry["visit"] = visit
        event = read_event(table, entry, scenario.row_names)
        event.sites = list(sites)
        events.append(event)
    return events
