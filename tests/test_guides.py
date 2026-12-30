"""Test the guides against the code.

pprl invite writes one guide for each participant, from templates, whatever roles they
have. Each command that a guide names must be one that its reader's roles can run, in
the order that they run them. Each file must have the name that pprl reads or writes it
by. The tests write the guides for the example project, and for each way that it may
combine roles.
"""

import re
import string
from datetime import datetime

import pytest
import typst

from pprl_kit import _commands
from pprl_kit._config import read_config
from pprl_kit._coordinator_files import bundle_name, invitation_name
from pprl_kit._diagram import lane_label
from pprl_kit._files import (
    FILES,
    PATIENTS,
    RECEIPTS,
    REPORT,
    TABLES,
    receipt_name,
)
from pprl_kit._guides import (
    FIRST_STEPS,
    LAST_STEPS,
    PARTS,
    UNINSTALL_PPRL,
    UV_COMMANDS,
    UV_INSTALL_URL,
    UV_UNINSTALL_URL,
    guide_path,
    guide_steps,
    guides,
    render,
)
from pprl_kit._io import read_text
from pprl_kit._people import (
    LONGEST_EMAIL,
    LONGEST_NAME,
    Person,
    invited,
    project_roles,
    read_people,
    sites_of,
)
from pprl_kit._process import (
    LINKAGE_REPORT,
    MERGED_DATASET,
    Protocol,
    definitions,
    protocol,
)
from pprl_kit._shared import (
    LONGEST_COLUMN,
    OUTBOX,
    PROJECT_FILE,
    RELEASE,
    Role,
    guide_name,
    outbox,
)
from pprl_kit._typst import TEMPLATES, pdf
from pprl_kit.cli import PROJECT_COMMANDS
from tests.helpers.paths import EXAMPLES, SOURCE_ROOT
from tests.helpers.project import as_linkage_report

# When the guides are generated.
GENERATED = datetime.fromisoformat("2026-11-16T08:30:00-05:00")
# The most pages that a guide may have, with the process diagram.
MAX_PAGES = 4
# The commands that every role may run.
EVERY_ROLE = {"init", "inspect", "destroy"}
# Each way that the example project's roles are combined: the roles or site of each
# participant who has several. They take the name and email address of the first entry
# of `people` for one of these, and replace every such entry.
COMBINATIONS: dict[str, list[dict]] = {
    "separate": [],
    "merge and recipient": [{"role": ["merge", "recipient"]}],
    "coordinator and site": [{"role": ["coordinator"], "site": "site_a"}],
    "link and merge": [{"role": ["link", "merge"]}],
    "coordinator and site, merge and recipient": [
        {"role": ["coordinator"], "site": "site_a"},
        {"role": ["merge", "recipient"]},
    ],
    "coordinator and site, link and merge": [
        {"role": ["coordinator"], "site": "site_a"},
        {"role": ["link", "merge"]},
    ],
}
# Each project that the tests write guides for, by name: its output, and its combination
# in COMBINATIONS.
PROJECTS: dict[str, tuple[str, str]] = {
    **{name: (MERGED_DATASET, name) for name in COMBINATIONS},
    "linkage report": (LINKAGE_REPORT, "separate"),
    "linkage report, coordinator and site": (LINKAGE_REPORT, "coordinator and site"),
}
_FILE_LIKE = re.compile(r"/|\.(csv|pprl|pdf|txt|log|yml|md)\b")
WALKTHROUGH = SOURCE_ROOT / "docs" / "walkthrough.md"
# The line under each walkthrough step's heading that names the guide steps it follows,
# such as "> **Guide:** site guide, step D; coordinator guide, step F.", and each guide
# that it names, with its steps' letters.
_CITED = re.compile(r"^> \*\*Guide:\*\* (.+)\.$", re.MULTILINE)
_CITED_GUIDE = re.compile(r"^(\w+) guide, steps? (.+)$")
# A walkthrough step's pprl commands, without their arguments.
_WALKTHROUGH_COMMAND = re.compile(r"^(pprl \w+)", re.MULTILINE)
# A guide's mention of a step or two by letter, such as "step G", "steps B to D" or
# "steps N and O".
_STEP_CITED = re.compile(r"\bsteps? ([A-Z])\b(?: (to|and) ([A-Z])\b)?")
# A step letter or number written into a template, in a heading or after "step".
_STEP_WRITTEN = re.compile(
    r"#step\[\w|\bsteps? (?:\$step_\w+ (?:to|and) )?(?:[A-Z]\b|\d)"
)
# A guide step's heading: its letter, and its process steps, if any, such as "(PPRL
# steps 4 and 5)".
_HEADING = re.compile(
    r"^== #step\[([A-Z])\.\][^\n]*?(?: #pprl-step\[\(PPRL steps? ([^)]+)\)\])?$",
    re.MULTILINE,
)
# A Typst string, and a guide's call that shows code: commands (cmd, on lines of their
# own, or ic, in a sentence), a file or folder, or a column or value.
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
_SHOWN = re.compile(r'#(cmd|ic|file|code)\(((?:"(?:[^"\\]|\\.)*"(?:, )?)+)\)')
_KINDS = {"cmd": "command", "ic": "command", "file": "file", "code": None}
# Where a guide's text ends on the right: a US letter page, less its margin.
RIGHT_MARGIN = 8.5 * 72 - 0.75 * 72
# The parts of a page drawn as SVG that place glyphs: the start or end of a group, which
# may move what is in it, and the use of a glyph at a point. A group may also be empty,
# closed in its own tag.
_SVG_TAG = re.compile(r'<g(?: transform="(\w+)\(([^)]*)\)")?[^>]*>|</g>|<use [^>]*>')
_SVG_X = re.compile(r' x="([-\d.]+)"')


def _transform(kind: str, numbers: str) -> tuple[float, ...]:
    """Return an SVG transform as the matrix (a, b, c, d, e, f)."""
    values = [float(n) for n in numbers.replace(",", " ").split()]
    if kind == "matrix":
        return tuple(values)
    if kind == "translate":
        return (1, 0, 0, 1, values[0], values[1] if len(values) > 1 else 0)
    if kind == "scale":
        return (values[0], 0, 0, values[-1], 0, 0)
    raise AssertionError(kind)


def _glyph_starts(svg: str) -> list[float]:
    """List where each glyph starts, from the left, on a page drawn as SVG."""
    stack = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    starts = []
    for tag in _SVG_TAG.finditer(svg):
        text = tag.group()
        if text == "</g>":
            stack.pop()
        elif text.startswith("<g") and text.endswith("/>"):
            continue
        elif text.startswith("<g"):
            a, b, c, d, e, f = stack[-1]
            if tag.group(1) is None:
                stack.append(stack[-1])
                continue
            m = _transform(tag.group(1), tag.group(2))
            stack.append(
                (
                    a * m[0] + c * m[1],
                    b * m[0] + d * m[1],
                    a * m[2] + c * m[3],
                    b * m[2] + d * m[3],
                    a * m[4] + c * m[5] + e,
                    b * m[4] + d * m[5] + f,
                )
            )
        elif found := _SVG_X.search(text):
            a, _, _, _, e, _ = stack[-1]
            starts.append(a * float(found.group(1)) + e)
    return starts


def _assert_within_margins(path: str, page: str) -> None:
    """Check that every page of the guide at ``path`` ends within its margin."""
    pages = typst.compile(page.encode(), ignore_system_fonts=True, format="svg")
    for number, svg in enumerate(pages if isinstance(pages, list) else [pages], 1):
        widest = max(_glyph_starts(svg.decode()))
        assert widest < RIGHT_MARGIN, f"{path}, page {number}: {widest:.0f}pt"


def _unescaped(text: str) -> str:
    """Remove the backslashes that escape characters in Typst."""
    return re.sub(r"\\(.)", r"\1", text)


def _guide_steps(page: str) -> dict[str, str]:
    """Split a rendered guide into its steps, by letter."""
    found = re.findall(
        r"^== #step\[([A-Z])\.\](.*?)(?=^== |^#generated-by)",
        page,
        re.DOTALL | re.MULTILINE,
    )
    return dict(found)


def _code(page: str) -> list[tuple[str | None, str]]:
    """List every piece of code that a guide shows, as its kind and its text.

    The kind is "command", "file", or None for a column or value.
    """
    return [
        (_KINDS[call.group(1)], _unescaped(text))
        for call in _SHOWN.finditer(page)
        for text in _STRING.findall(call.group(2))
    ]


def _holds(entry: dict, holding: dict) -> bool:
    """Tell whether an entry of `people` has a role, or the site, of ``holding``."""
    site = entry.get("site")
    return (site is not None and site == holding.get("site")) or entry.get(
        "role"
    ) in holding.get("role", [])


def combined(project: dict, combination: str) -> dict:
    """Return ``project`` with its roles combined as in COMBINATIONS."""
    people = list(project["people"])
    for holding in COMBINATIONS[combination]:
        taken = [entry for entry in people if _holds(entry, holding)]
        first = {"name": taken[0]["name"], "email": taken[0]["email"], **holding}
        people = [
            first if entry is taken[0] else entry
            for entry in people
            if entry is taken[0] or entry not in taken
        ]
    return project | {"people": people}


def _project(name: str) -> dict:
    """Return the example project with its output and its roles as in PROJECTS."""
    output, combination = PROJECTS[name]
    example = read_config(EXAMPLES / PROJECT_FILE)
    if output == LINKAGE_REPORT:
        example = as_linkage_report(example)
    return combined(example, combination)


def _protocol(project: dict) -> Protocol:
    """Return a project's protocol, with each participant named as their files are."""
    return protocol(project["output"], project_roles(read_people(project)))


def _people(combination: str) -> dict[str, Person]:
    """Return the participants of a combination, by the name of their files."""
    return {person.owner: person for person in read_people(_project(combination))}


# Every guide, as its combination and the name of its reader's files.
GUIDES = [(c, owner) for c in PROJECTS for owner in _people(c)]
_IDS = [f"{c}: {owner}" for c, owner in GUIDES]


def _known_files(project: dict, person: Person) -> set[str]:
    """Return every file and folder that a guide may name, as the code names them."""
    sites, tables = sites_of(read_people(project)), project.get("tables", {})
    owner, held, site = person.owner, person.held, person.site
    known = {f"{owner}.log", f"{OUTBOX}/", f"{RECEIPTS}/{receipt_name(owner, 1)}"}
    if Role.COORDINATOR not in held:
        known |= {
            bundle_name(owner),
            invitation_name(owner),
            FILES["public_key"].written(owner),
        }
    if Role.SITE in held:
        known |= {
            FILES["private_key"].named(site),
            PATIENTS,
            f"{TABLES}/",
            *(f"{TABLES}/{t}.csv" for t in tables),
            FILES["prepared"].named(site),
            FILES["linkage"].named(site),
            FILES["hashes"].written(site, held),
            FILES["tables"].written(site, held),
        }
    if Role.LINK in held:
        known |= {
            *(FILES["hashes"].named(s) for s in sites),
            *(FILES["linkage"].written(s) for s in sites),
            *(FILES["linkage"].named(s) for s in sites),
        }
    if Role.MERGE in held:
        known |= {
            *(FILES["tables"].named(s) for s in sites),
            FILES["merged"].written(held=held),
        }
    if Role.RECIPIENT in held:
        merged = FILES["merged_folder"].name
        known |= {
            FILES["private_key"].named(Role.RECIPIENT),
            FILES["merged"].named(),
            FILES["merged_folder"].named(),
            *(f"{merged}/{t}.csv" for t in tables),
        }
    if Role.COORDINATOR in held:
        # The coordinator's tables of what to send name each file alone.
        others = [p.owner for p in invited(read_people(project))]
        known |= {
            PROJECT_FILE,
            guide_name(owner),
            REPORT,
            *(FILES["public_key"].named(o) for o in others),
            *(
                name(o)
                for name in (bundle_name, invitation_name, guide_name)
                for o in others
            ),
        }
    return known


def _pprl_problem(words: list[str], held: tuple[Role, ...]) -> str | None:
    """Return what is wrong with a pprl command that a guide shows, or None.

    ``held`` are the roles of the guide's reader.
    """
    if len(words) == 1:
        return None
    allowed = EVERY_ROLE | {
        name for name, c in _commands.COMMANDS.items() if c.role in held
    }
    if Role.COORDINATOR in held:
        allowed |= set(PROJECT_COMMANDS) | set(_commands.COMMANDS)
    if words[1] not in allowed:
        return f"{'/'.join(held)} cannot run pprl {words[1]}"
    if words[1] in ("init", "destroy") and words[2:]:
        return f"{words[1]} takes no folder or file"
    return None


def _command_problems(command: str, held: tuple[Role, ...]) -> str | None:
    """Return what is wrong with a command that a guide shows, or None."""
    words = command.split()
    if words[0] == "pprl":
        return _pprl_problem(words, held)
    if words[:4] == ["uv", "tool", "install", "--compile-bytecode"] and len(words) == 5:
        return None
    if command in UV_COMMANDS:
        return None
    return "not a command"


@pytest.fixture(name="written", scope="module")
def _written() -> dict[str, dict[str, str]]:
    """Write every combination's guides once, each by its path in the workspace."""
    return {c: guides(_project(c), RELEASE, GENERATED) for c in PROJECTS}


@pytest.fixture(name="page")
def _page(written: dict, request: pytest.FixtureRequest) -> str:
    """Return the guide of the participant that the test is for."""
    combination, owner = request.param
    return written[combination][guide_path(_people(combination)[owner])]


@pytest.mark.parametrize("combination", PROJECTS)
class TestEachProject:
    """The guides that pprl invite writes for one project."""

    def test_one_for_each(self, written: dict, combination: str) -> None:
        """Each participant gets one guide, named as their files are.

        The coordinator's is in the workspace. Each other one is in its reader's outbox
        folder, beside their invitation.
        """
        people = _people(combination).values()
        expected = {guide_name(p.owner) for p in people if Role.COORDINATOR in p.held}
        expected |= {
            outbox(p.owner, guide_name(p.owner))
            for p in people
            if Role.COORDINATOR not in p.held
        }
        assert set(written[combination]) == expected

    def test_sends_listed(self, written: dict, combination: str) -> None:
        """The coordinator's guide lists each other participant once in each table.

        A row has the label of their lane in the diagram, their email address and their
        files.
        """
        people = read_people(_project(combination))
        [coordinator] = [p for p in people if Role.COORDINATOR in p.held]
        page = written[combination][guide_path(coordinator)]
        for name in (invitation_name, bundle_name):
            rows = [
                _unescaped(line)
                for line in page.splitlines()
                if line.startswith("  [") and name("") in _unescaped(line)
            ]
            assert len(rows) == len(invited(people)), rows
            for person in invited(people):
                label = lane_label(person.held, person.site)
                [row] = [row for row in rows if person.email in row]
                assert row.startswith(f"  [{label}],"), row
                assert name(person.owner) in row, row


@pytest.mark.parametrize("page", GUIDES, ids=_IDS, indirect=True)
class TestEachGuide:
    """Each participant's guide, in every combination."""

    def test_compiles(self, page: str) -> None:
        """A guide compiles to a PDF/A file."""
        assert pdf(page, GENERATED).startswith(b"%PDF-")

    def test_short(self, page: str) -> None:
        """A guide is short enough to follow every time, and not only read once."""
        pages = typst.compile(page.encode(), ignore_system_fonts=True, format="svg")
        count = len(pages) if isinstance(pages, list) else 1
        assert count <= MAX_PAGES, f"The guide fills {count} pages"

    def test_install_and_remove(self, page: str) -> None:
        """A guide installs uv and then pprl first, and removes them last.

        Its first step links to uv's installation page, and its second installs pprl.
        The last step but one uninstalls pprl, and the last links to uv's own
        instructions to remove uv.
        """
        steps = list(_guide_steps(page).values())
        shown = [[t for k, t in _code(s) if k == "command"] for s in steps]
        second, before_last = shown[1], shown[-2]
        assert UV_INSTALL_URL in steps[0]
        assert any(c.startswith("uv tool install ") for c in second)
        assert UNINSTALL_PPRL in before_last
        assert UV_UNINSTALL_URL in steps[-1]

    def test_steps_cited(self, page: str) -> None:
        """Every step that a guide cites by letter is one of its own steps.

        In "steps N to M", N also comes before M.
        """
        sections = _guide_steps(page)
        problems = []
        for cited in _STEP_CITED.finditer(page):
            first, joined, last = cited.groups()
            if missing := [n for n in (first, last) if n and n not in sections]:
                problems.append(f"{cited.group()!r}: no step {missing}")
            elif joined == "to" and first >= last:
                problems.append(f"{cited.group()!r}: not in order")
        assert not problems, "\n".join(problems)


@pytest.mark.parametrize(("combination", "owner"), GUIDES, ids=_IDS)
class TestEachReader:
    """Each participant's guide, checked against their roles and steps."""

    def test_steps_numbered(self, written: dict, combination: str, owner: str) -> None:
        """A guide's steps have letters from A, one for each of its reader's steps."""
        project = _project(combination)
        page = written[combination][guide_path(_people(combination)[owner])]
        letters = list(_guide_steps(page))
        steps = guide_steps(_protocol(project), owner)
        assert letters == list(string.ascii_uppercase[: len(steps)])

    def test_process_steps(self, written: dict, combination: str, owner: str) -> None:
        """A guide's steps have, in order, each process step that involves its reader.

        Each heading gives its step's process steps. Together they are every step of the
        project that involves the reader, each once, in order.
        """
        project = _project(combination)
        page = written[combination][guide_path(_people(combination)[owner])]
        shown = []
        for _, held in _HEADING.findall(page):
            for part in re.split(r", | and ", held) if held else []:
                first, _, last = part.partition(" to ")
                shown += range(int(first), int(last or first) + 1)
        expected = [s.number for s in _protocol(project).steps if owner in s.people]
        assert shown == expected

    def test_reader_not_named(
        self, written: dict, combination: str, owner: str
    ) -> None:
        """A guide never names its reader as someone to send to or receive from.

        So it never tells them to send a file to themself, or to save one that their own
        command wrote.
        """
        person = _people(combination)[owner]
        page = written[combination][guide_path(person)]
        assert person.email not in _unescaped(page)

    def test_columns_for_sites_only(
        self, written: dict, combination: str, owner: str
    ) -> None:
        """Only a site's guide names the patients' columns, which pprl hashes."""
        project = _project(combination)
        person = _people(combination)[owner]
        shown = {text for _, text in _code(written[combination][guide_path(person)])}
        columns = {project["patient_id"], *project["fields"]}
        expected = columns if Role.SITE in person.held else set()
        assert shown & columns == expected

    def test_guide_matches_code(
        self, written: dict, combination: str, owner: str
    ) -> None:
        """Every command and file that a guide shows matches the code.

        One of its reader's roles can run each command, and the commands are in the
        order that they run them. Each file and folder has the name that pprl gives it.
        """
        project = _project(combination)
        person = _people(combination)[owner]
        found = _code(written[combination][guide_path(person)])
        files = _known_files(project, person)
        problems = []
        for kind, text in found:
            if kind == "command":
                problem = _command_problems(text, person.held)
                if problem:
                    problems.append(f"{text!r}: {problem}")
            elif kind == "file":
                if text not in files:
                    problems.append(f"{text!r}: no such file or folder")
            elif _FILE_LIKE.search(text):
                problems.append(f"{text!r}: a file, not marked as one")
        assert not problems, "\n".join(problems)

        commands = [t.split()[1] for k, t in found if k == "command" and " " in t]
        commands = [c for c in commands if c in _commands.COMMANDS]
        ran = {s.text for s in _protocol(project).steps if owner in s.people}
        own = [c for c in _commands.COMMANDS if f"pprl {c}" in ran]
        assert list(dict.fromkeys(commands)) == own, f"{owner} runs {own}, in order"


class TestGuides:
    """What is true of the guides as a whole, and of their templates."""

    def test_walkthrough_cites_guides(self, written: dict) -> None:
        """The walkthrough has the process's steps, and cites the guides correctly.

        It has one step for each step of the example project, with its number. Each has
        a Guide line. For each role in the step, this names the guide, and its step that
        has the process step. If the walkthrough step runs a pprl command that is a step
        of the project, a guide step that it names has the command. Commands outside the
        process, such as those that make the walkthrough's synthetic data, need no
        guide.
        """
        project = _project("separate")
        people = _people("separate")
        process = _protocol(project)
        pages = written["separate"]
        process_commands = {s.text for s in process.steps if s.kind == "command"}
        steps = read_text(WALKTHROUGH).split("\n## Step ")[1:]
        numbers = [step.split(".", 1)[0] for step in steps]
        expected = [str(step.number) for step in process.steps]
        assert numbers == expected, f"The walkthrough's steps are {numbers}"
        problems = []
        for step, process_step in zip(steps, process.steps, strict=True):
            heading = step.splitlines()[0]
            cited = _CITED.search(step)
            if cited is None:
                problems.append(f"Step {heading}: no Guide line")
                continue
            shown, roles = "", set()
            for part in cited.group(1).split("; "):
                guide = _CITED_GUIDE.match(part)
                if guide is None:
                    problems.append(f"Step {heading}: {part!r} names no guide")
                    continue
                who, letters = guide.group(1), re.findall(r"\b[A-Z]\b", guide.group(2))
                owner = "site_a" if who == "site" else who
                if owner not in people:
                    problems.append(f"Step {heading}: no {who} guide")
                    continue
                roles.update(people[owner].held)
                held = guide_steps(process, owner)
                holding = [
                    letter
                    for letter, numbers in zip(
                        string.ascii_uppercase, held.values(), strict=False
                    )
                    if process_step.number in numbers
                ]
                if letters != holding:
                    problems.append(
                        f"Step {heading}: {owner}'s guide holds it in {holding}, "
                        f"not {letters}"
                    )
                sections = _guide_steps(pages[guide_path(people[owner])])
                shown += "".join(sections.get(letter, "") for letter in letters)
            if missing := set(process_step.involved) - roles:
                problems.append(f"Step {heading}: no guide for {sorted(missing)}")
            problems += [
                f"Step {heading}: {command!r} is in none of the steps it names"
                for command in _WALKTHROUGH_COMMAND.findall(step)
                if command in process_commands and command not in shown
            ]
        assert not problems, "\n".join(problems)

    def test_required_field(self) -> None:
        """The site guide says which fields a patient needs to be linked."""
        project = _project("separate")
        project["fields"]["dob"] = project["fields"]["dob"] | {
            "required_for_hashing": True
        }
        guide = render(
            project, RELEASE, _people("separate")["site_a"], generated=GENERATED
        )
        [line] = [line for line in guide.splitlines() if "Needed to link" in line]
        assert "dob" in line, line

    @pytest.mark.parametrize("words", ["spaced", "unbroken"])
    def test_longest_contacts(self, words: str) -> None:
        """The longest names and email addresses fit within every guide's margins.

        Each is shown in full. If it is too long for one line, it wraps, whether it is
        made of words or is a single one.
        """

        def name(n: int) -> str:
            text = f"{n} " + "Example " * LONGEST_NAME
            if words == "unbroken":
                text = text.replace(" ", "")
            return text[: LONGEST_NAME - 1] + "X"

        def email(n: int) -> str:
            domain = f"{n}@example.org"
            local = "first.last." * LONGEST_EMAIL if words == "spaced" else "x" * 999
            return local[: LONGEST_EMAIL - len(domain) - 1] + "x" + domain

        project = _project("separate")
        people = [
            entry | {"name": name(n), "email": email(n)}
            for n, entry in enumerate(project["people"])
        ]
        project |= {"name": name(len(people)), "people": people}
        for path, page in guides(project, RELEASE, GENERATED).items():
            _assert_within_margins(path, page)
            # The coordinator's address is in every guide but their own.
            assert (email(0) in _unescaped(page)) == (path != "coordinator.guide.pdf")

    def test_longest_column_names(self) -> None:
        """Column names as long as pprl allows fit within every guide's margins.

        Each is one unbroken word: the id column, a field, and a table's column that a
        rule keeps rows by. A site's guide shows each in full.
        """
        id_column, field, column = (c * LONGEST_COLUMN for c in "ifc")
        project = _project("separate")
        project["patient_id"] = id_column
        fields = project["fields"]
        project["fields"] = {field if k == "city" else k: v for k, v in fields.items()}
        project["tables"]["scores"] |= {
            "primary_key": [id_column],
            "keep": [{"not_empty": column}],
            "columns": {column: {"prefer": [{"highest": column}]}},
        }
        for path, page in guides(project, RELEASE, GENERATED).items():
            _assert_within_margins(path, page)
            if path.endswith("site_a.guide.pdf"):
                shown = _unescaped(page)
                assert all(name in shown for name in (id_column, field, column))

    def test_generated_at(self, written: dict) -> None:
        """Every guide from one run shows the same time, and only in its footer."""
        shown = "2026-11-16 08:30:00 UTC-05:00"
        for name, page in written["separate"].items():
            text = _unescaped(page)
            assert text.count(shown) == 1, name
            assert f"This guide was generated at {shown} for " in text, name

    @pytest.mark.parametrize(
        "template",
        sorted(p.relative_to(TEMPLATES).as_posix() for p in TEMPLATES.glob("**/*.typ")),
    )
    def test_no_written_step_numbers(self, template: str) -> None:
        """A template refers to each step by its name, never by a letter or number."""
        text = read_text(TEMPLATES / template)
        written = [m.group() for m in _STEP_WRITTEN.finditer(text)]
        assert not written, f"{template} writes step numbers: {written}"

    def test_no_unused_text(self) -> None:
        """Every stored step and part is in some guide.

        So one that is no longer used must be deleted.
        """
        used = {*FIRST_STEPS, *LAST_STEPS}
        used.update(name for step in definitions() for name in step["guide"].values())
        stored = {path.stem for path in (TEMPLATES / "steps").iterdir()}
        assert not stored - used, f"In no guide: {sorted(stored - used)}"
        parts = {path.stem for path in (TEMPLATES / "parts").iterdir()}
        placed = {*PARTS, "process", "rules"}
        assert parts == placed, f"Parts placed in no guide: {sorted(parts - placed)}"
