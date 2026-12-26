"""Check and document pprl's message catalog.

``render_markdown`` writes the messages document, which lists every
message for review. ``literal_messages`` finds text shown to users that is
written outside the catalog. The maintainability tests use both.

To regenerate the messages document:

    UPDATE_FIXTURES=1 uv run pytest -k test_messages_doc_current
"""

import ast
import re
import string
from typing import TYPE_CHECKING

from pprl_kit import _messages as msg
from pprl_kit import _wording
from pprl_kit._io import read_text
from tests.helpers.output import markdown_cell, markdown_page
from tests.helpers.paths import SOURCE_ROOT, python_files

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pprl_kit._wording import Message

DOC_PATH = SOURCE_ROOT / "docs" / "messages.md"
SOURCE_DIR = SOURCE_ROOT / "src" / "pprl_kit"
# The modules that only the commands on the project use. The coordinator runs
# those commands and writes the project's settings, so these modules' fixes
# may name settings.
PROJECT_MODULES = ("_project", "_bundles", "_guides")


def _code_files() -> list[Path]:
    """List every module of pprl."""
    return python_files("src/pprl_kit")


# Functions that show their arguments to the user.
SHOWING_FUNCTIONS = {
    "fail",
    "ok_user",
    "note_user",
    "warn_user",
    "error_user",
    "info_block",
    "scenario_problem",
    "_Problem",
}
# ValidationContext methods, which show their label and detail.
SHOWING_METHODS = {"ok", "fail", "skip"}


def named_messages() -> dict[str, Message]:
    """Return every Message in the catalog, keyed by name."""
    return {
        name: value
        for name, value in vars(msg).items()
        if isinstance(value, _wording.Message) and not name.startswith("_")
    }


def _is_text(node: ast.expr) -> bool:
    """Tell whether an argument is literal text: a string or an f-string."""
    if isinstance(node, ast.JoinedStr):
        return True
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.strip() != ""
    )


def _shown_arguments(node: ast.AST) -> list[ast.expr]:
    """List the arguments of ``node`` that are shown to users.

    Return none unless ``node`` calls a function that shows text.
    """
    if not isinstance(node, ast.Call):
        return []
    func = node.func
    if isinstance(func, ast.Name):
        name = func.id
        shows = name in SHOWING_FUNCTIONS or name == "print"
    elif isinstance(func, ast.Attribute):
        name = func.attr
        receiver = func.value
        shows = (
            name in SHOWING_METHODS
            and isinstance(receiver, ast.Name)
            and receiver.id.endswith("ctx")
        )
    else:
        return []
    if name == "ScenarioError":
        return node.args[1:]
    return node.args if shows else []


def literal_messages() -> list[str]:
    """Find text shown to users but written outside the catalog, as "file:line: text".

    Look at the arguments of the functions that show text (fail, ok_user,
    ctx.fail, scenario_problem, print, ...), everywhere except the message
    catalog and the UI module. A ScenarioError's location (its first
    argument) is a path into the scenario's YAML, not a message.
    """
    found = []
    for path in _code_files():
        # The catalog holds the wording, and the UI module lays it out.
        if path.name in ("_messages.py", "_ui.py"):
            continue
        tree = ast.parse(read_text(path), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for argument in _shown_arguments(node):
                if _is_text(argument):
                    relative = path.relative_to(SOURCE_ROOT)
                    found.append(
                        f"{relative}:{node.lineno}: {ast.unparse(argument)[:70]}"
                    )
    return found


# Two words in a row, or a capitalized word alone, as a heading is.
_WORDS = re.compile(r"[A-Za-z]{2,} [A-Za-z]{2,}")
_HEADING = re.compile(r"\W*[A-Z][a-z]+\W*")
# Text with words that is not wording: a tag, and a command of pprl's.
_TAG = re.compile(r"<[^>]*>")
_COMMAND = re.compile(r"pprl [a-z]+")


def wording_in(source: str) -> Iterator[tuple[int, str]]:
    r"""Find each text in ``source`` that reads as wording, with its line.

    A value filled in is shown as {}. The conventions on wording say what is
    not wording.

    >>> list(wording_in("'Not this.'\nf(f'{n} rows read', 'Kept', 'rows')"))
    [(2, '{} rows read'), (2, 'Kept')]
    >>> list(wording_in("REASONS['not a bundle'], 'pprl hash', '<g class=\"a b\">'"))
    []
    """
    nodes = list(ast.walk(ast.parse(source)))
    apart = set()
    for node in nodes:
        if isinstance(node, ast.Expr):
            apart.add(node.value)
        elif isinstance(node, ast.Subscript):
            apart.add(node.slice)
        elif isinstance(node, ast.JoinedStr):
            apart.update(node.values)
    for node in nodes:
        if node in apart:
            continue
        if isinstance(node, ast.JoinedStr):
            text = "".join(
                str(part.value) if isinstance(part, ast.Constant) else "{}"
                for part in node.values
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        else:
            continue
        words = _TAG.sub("", text)
        if not _COMMAND.fullmatch(words) and (
            _WORDS.search(words) or _HEADING.fullmatch(words)
        ):
            yield node.lineno, text


def wording_problems(rules: dict, code: dict[str, str]) -> list[str]:
    """List every way that ``code`` breaks ``rules``, the conventions on wording.

    ``code`` holds each module's source, by its name. An exception that the
    code no longer needs is a problem too.
    """
    whole = {entry["module"] for entry in rules["modules"] if entry["reason"]}
    allowed = {
        (entry["module"], text)
        for entry in rules["texts"]
        if entry["reason"]
        for text in entry["texts"]
    }
    found = {
        (module, text): line
        for module, source in code.items()
        for line, text in wording_in(source)
    }
    problems = [
        f"{module}:{line}: {text!r} is not in the message catalog"
        for (module, text), line in found.items()
        if module not in whole and (module, text) not in allowed
    ]
    problems += [
        f"{module} has no text {text!r}: remove the exception"
        for module, text in sorted(allowed - set(found))
    ]
    problems += [
        f"{module} has no wording: remove the exception"
        for module in sorted(whole - {module for module, _ in found})
    ]
    return problems


def unused_messages() -> list[str]:
    """List catalog messages, labels and kinds that no module of pprl uses."""
    source = "\n".join(
        read_text(path) for path in _code_files() if path.name != "_messages.py"
    )
    used = set(re.findall(r"\bmsg\.([A-Z][A-Z0-9_]+)\b", source))
    unused = sorted(set(named_messages()) - used)
    for group in (msg.Label, msg.Kind):
        names = [name for name in vars(group) if name.isupper()]
        unused += [
            f"{group.__name__}.{name}"
            for name in names
            if not re.search(rf"\b{group.__name__}\.{name}\b", source)
        ]
    return unused


def catalog_problems() -> list[str]:
    """List every way the catalog breaks its own rules, as sentences."""
    problems = []
    seen = {}
    for name, message in named_messages().items():
        words = (message.text, message.fix)
        if words in seen:
            problems.append(f"{name} and {seen[words]} say the same")
        seen[words] = name
        if any("\n" in words for words in (message.text, message.fix)):
            problems.append(f"{name} holds a newline: its fix must be its second line")
    problems.extend(f"{name} is not used by pprl" for name in unused_messages())
    problems.extend(
        f"{name} has placeholders: make it a Message" for name in unfilled_templates()
    )
    return problems


def _texts(name: str, value: object) -> Iterator[tuple[str, str]]:
    """List each string in a catalog entry, with where it is.

    Strings inside a dict, a tuple or a list are included.
    """
    if isinstance(value, str):
        yield name, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _texts(f"{name}[{key!r}]", item)
    elif isinstance(value, tuple | list):
        for i, item in enumerate(value):
            yield from _texts(f"{name}[{i}]", item)


def unfilled_templates() -> list[str]:
    """Name the catalog's plain strings that have {placeholders}.

    Each of them should be a Message, called with values, as every other
    template is.
    """
    entries = [(n, v) for n, v in vars(msg).items() if n.isupper() and n[0] != "_"]
    for group in (msg.Label, msg.Kind):
        entries += [
            (f"{group.__name__}.{n}", v) for n, v in vars(group).items() if n.isupper()
        ]
    return [
        where
        for name, value in entries
        for where, text in _texts(name, value)
        if any(field is not None for _, field, _, _ in string.Formatter().parse(text))
    ]


def render_markdown() -> str:
    """Render the text of the messages document."""
    lines = [
        (
            "Every message a user can see is defined in src/pprl_kit/_messages.py; "
            "this page lists them for review. A problem's fix is shown on the line "
            "after it, after [IDEA]. In a table of problems, the fixes follow "
            "the line that ends it, each after the label of its problem. Words "
            "in {braces} are "
            "filled in with the details of each case: names of files, columns and "
            "settings, counts and row numbers, but never a value from a patient "
            "file, an id of any kind, or the secret. A count is shown with "
            "its noun, singular or plural: `{count:row(s)}` reads 1 row, or "
            "1,200 rows, and `{rows:row(s)}` reads row 7, or rows 7, 9. A problem "
            "with the project's settings, which only the coordinator can put "
            "right, asks pprl's users to send the log, and gives the "
            "coordinator's fix in brackets, as pprl bundles and the other "
            "commands on the project show it. In a request to send it, `{log}` "
            "is the log's file name, such as site_a.log, or "
            f'"{_wording.NO_LOG}" while no log is open. Where a '
            "message holds text the user supplied, such as a folder's name or "
            "an export's column names, the terminal shows it, and the log has "
            f"{_wording.WITHHELD} in its place. Technical details are written to "
            f"the log only, each after {msg.INFO_TAG}."
        ),
    ]
    section = None
    for message in named_messages().values():
        if message.section != section:
            section = message.section
            lines += ["", f"## {section}", ""]
            lines += ["| Message | [IDEA] |", "| --- | --- |"]
        fix = message.user_fix
        if message.kind == _wording.SETTINGS and message.fix:
            fix += f" (For the coordinator: {message.fix})"
        lines.append(f"| {markdown_cell(message.text)} | {markdown_cell(fix)} |")

    lines += [
        "",
        "## Words used inside messages",
        "",
        "| Where | Words |",
        "| --- | --- |",
    ]
    for field_type, (description, how) in msg.FORMATS.items():
        lines.append(
            f"| a value not in its format, a {field_type} field "
            f"| {markdown_cell(description)}. "
            f"{markdown_cell(how)} |"
        )
    for words in msg.FILE_KINDS.values():
        lines.append(f"| a kind of pprl file | {markdown_cell(words)} |")
    for words in msg.INSPECT_LABELS.values():
        lines.append(f"| inspect, a line it shows | {markdown_cell(words)} |")
    for where, texts in (
        ("a section's title", msg.REPORT_SECTIONS),
        ("a table's heading", msg.REPORT_HEADINGS),
        ("a row of the overview", msg.REPORT_OVERVIEW),
        ("a note", msg.REPORT_NOTES),
    ):
        for words in texts.values():
            lines.append(f"| the final report, {where} | {markdown_cell(words)} |")
    return markdown_page(
        "Every message pprl shows",
        "src/pprl_kit/_messages.py",
        "tests/message_catalog.py",
        lines,
    )


# Words that never appear in a fix a pprl user can follow: no setting, config
# file, developer document, or troubleshooting of another role's files.
_NOT_FOR_USERS = re.compile(
    r"`|\bconfig|\bsettings?\b|project\.yml|docs/|reference\.md|\bedit"
    r"|\bask (each|whoever|the site)",
    re.IGNORECASE,
)


def _imports(path: Path) -> set[str]:
    """List the modules of pprl that the module at ``path`` imports."""
    found = set()
    for node in ast.walk(ast.parse(read_text(path))):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if node.module:
                found.add(node.module.split(".")[0])
            else:
                found |= {alias.name for alias in node.names}
    return found


def pprl_messages() -> dict[str, Message]:
    """List the catalog's messages that pprl's command line can show, by name.

    These are the messages used by the modules it imports, except
    PROJECT_MODULES.
    """
    modules, todo = set(), ["cli"]
    while todo:
        module = todo.pop()
        path = SOURCE_DIR / f"{module}.py"
        if module in modules or module in PROJECT_MODULES or not path.exists():
            continue
        modules.add(module)
        todo += _imports(path)
    used = set()
    for module in modules:
        text = read_text(SOURCE_DIR / f"{module}.py")
        used |= set(re.findall(r"\bmsg\.([A-Z][A-Z0-9_]+)\b", text))
    return {name: m for name, m in named_messages().items() if name in used}


def fix_problems() -> list[str]:
    """Find every fix that pprl's users could see but is not meant for them.

    Return them as sentences. A fix that users follow themselves must be in
    plain words. Any other fix must tell them to send the log to the
    coordinator.
    """
    problems = []
    for name, message in named_messages().items():
        if message.kind not in (_wording.ACT, _wording.ESCALATES, _wording.SETTINGS):
            problems.append(f"{name} has no kind of fix: {message.kind!r}")
    for name, message in pprl_messages().items():
        if message.kind != _wording.ACT:
            continue
        if found := _NOT_FOR_USERS.search(message.fix):
            problems.append(
                f"{name}'s fix says {found.group()!r}: make it escalate, or "
                f"a problem with the settings: {message.fix}"
            )
    return problems
