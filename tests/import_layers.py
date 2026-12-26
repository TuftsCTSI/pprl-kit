"""Check that pprl's modules import each other only as the layers allow.

The conventions put each module in a layer, and say what the modules of a
layer may import. A module that they leave out is a problem, so each new
module needs a place in the design.
"""

import ast
from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

from pprl_kit._io import load_yaml, read_text
from tests.helpers.paths import SOURCE_ROOT, TEST_DIR, python_files

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

CONVENTIONS = TEST_DIR / "conventions.yml"
PACKAGE = "pprl_kit"
# The packages of this repository. pprl may import only its own modules.
_OWN_PACKAGES = (PACKAGE, "tests", "tools")
# The settings of each entry in the conventions on imports. All are required.
_KEYS = {
    "layers": {"name", "purpose", "within", "modules"},
    "exceptions": {"module", "imports", "reason"},
    "dynamic": {"module", "reason"},
}
# What the modules of one layer may import from it (see the conventions).
_WITHIN = ("above", "none")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


class Import(NamedTuple):
    """One import of a module in this repository."""

    target: str | None  # None if the name is worked out as pprl runs
    line: int
    in_function: bool


def conventions(subject: str) -> dict:
    """Read the conventions on ``subject``, such as imports."""
    contents = load_yaml(CONVENTIONS)
    assert isinstance(contents, dict), "The conventions are settings"
    return contents[subject]


def sources() -> dict[str, str]:
    """Return the source of each module of pprl, by its dotted name in the package."""
    root = SOURCE_ROOT / "src" / PACKAGE
    return {
        ".".join(path.relative_to(root).with_suffix("").parts): read_text(path)
        for path in python_files(f"src/{PACKAGE}")
    }


def imports_of(module: str, source: str, modules: Collection[str]) -> list[Import]:
    r"""List the imports in ``source``, ``module``'s, of this repository's modules.

    ``modules`` names every module of pprl. Every import counts, including one
    inside a function, and one for types alone.

    >>> source = "from . import _a, _b as b\ndef f():\n    from ._c import x"
    >>> [tuple(i) for i in imports_of("_d", source, ["_a", "_b", "_c"])]
    [('_a', 1, False), ('_b', 1, False), ('_c', 3, True)]
    >>> source = "import tests.pins, pprl_kit._a, os\nimport_module(name)"
    >>> [tuple(i) for i in imports_of("_d", source, ["_a"])]
    [('tests.pins', 1, False), ('_a', 1, False), (None, 2, False)]
    >>> [i.target for i in imports_of("a.b", "from .. import c", ["c.__init__"])]
    ['c.__init__']
    """
    return [
        Import(target, node.lineno, in_function)
        for node, in_function in _imports(ast.parse(source))
        for target in _targets(node, module, modules)
    ]


def _imports(
    node: ast.AST, *, in_function: bool = False
) -> Iterator[tuple[ast.Import | ast.ImportFrom | ast.Call, bool]]:
    """Find the imports and calls below ``node``, and whether a function holds each."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom, ast.Call)):
            yield child, in_function
        inside = in_function or isinstance(child, _FUNCTIONS)
        yield from _imports(child, in_function=inside)


def _targets(
    node: ast.Import | ast.ImportFrom | ast.Call, module: str, modules: Collection[str]
) -> Iterator[str | None]:
    """Name each module of this repository that ``node``, in ``module``, imports."""
    if isinstance(node, ast.Call):
        called = getattr(node.func, "attr", getattr(node.func, "id", None))
        if called in ("import_module", "__import__"):
            yield None
        return
    names = [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            here = [PACKAGE, *module.split(".")]
            base = ".".join([*here[: -node.level], *filter(None, [base])])
        # A name imported from a package may be a module in it.
        inner = [f"{base}.{name}" for name in names]
        names = [n if _module(n, modules) in modules else base for n in inner]
    for name in dict.fromkeys(names):
        if name.split(".")[0] in _OWN_PACKAGES:
            yield _module(name, modules)


def _module(name: str, modules: Collection[str]) -> str:
    """Shorten ``name``, of a module or a package, to the module's name in pprl.

    >>> _module("pprl_kit._a", ["_a"]), _module("pprl_kit", ["__init__"])
    ('_a', '__init__')
    """
    short = name.removeprefix(PACKAGE).removeprefix(".")
    package = f"{short}.__init__".removeprefix(".")
    return package if package in modules else short


def problems(rules: dict, code: dict[str, str]) -> list[str]:
    """List every way that ``code`` breaks ``rules``, the conventions on imports.

    ``code`` holds each module's source, by its name. An exception that the
    code no longer needs is a problem too.
    """
    if found := [*_form_problems(rules)] or [*_listing_problems(rules, code)]:
        return found
    layers = rules["layers"]
    places = {
        module: (number, position)
        for number, layer in enumerate(layers)
        for position, module in enumerate(layer["modules"])
    }
    excepted: set[tuple[str, str | None]] = {
        (entry["module"], target)
        for entry in rules["exceptions"]
        for target in entry["imports"]
    }
    excepted |= {(entry["module"], None) for entry in rules["dynamic"]}
    needed = set()
    for module, source in code.items():
        for target, line, in_function in imports_of(module, source, code):
            if target in places and _allowed(places[module], places[target], layers):
                continue
            needed.add((module, target))
            what = target or "a module by a name worked out as pprl runs"
            if (module, target) not in excepted:
                found.append(f"{module}:{line}: may not import {what}")
            elif target is not None and not in_function:
                found.append(f"{module}:{line}: may import {what} only in a function")
    found += [
        f"{module}: needs no exception to import {target or 'by a worked out name'}"
        for module, target in sorted(excepted - needed, key=str)
    ]
    return found


def _form_problems(rules: dict) -> Iterator[str]:
    """Find the settings that ``rules`` leaves out, leaves empty or does not have."""
    if rules.keys() != _KEYS.keys():
        yield f"imports: should have exactly the settings {', '.join(_KEYS)}"
        return
    for kind, keys in _KEYS.items():
        for number, entry in enumerate(rules[kind], 1):
            if entry.keys() != keys or not all(entry.values()):
                yield f"{kind}, entry {number}: should give {', '.join(sorted(keys))}"
            elif entry.get("within", "none") not in _WITHIN:
                yield f"{kind}, entry {number}: within is one of {', '.join(_WITHIN)}"


def _listing_problems(rules: dict, code: Collection[str]) -> Iterator[str]:
    """Find the modules of ``code`` that are not in exactly one layer of ``rules``."""
    listed = Counter(m for layer in rules["layers"] for m in layer["modules"])
    for module in sorted({*code, *listed}):
        if module not in code:
            yield f"{module}: is in a layer, but does not exist"
        elif listed[module] != 1:
            yield f"{module}: is in {listed[module]} layers, and should be in one"


def _allowed(
    importer: tuple[int, int], imported: tuple[int, int], layers: list[dict]
) -> bool:
    """Tell whether the module placed at ``importer`` may import that at ``imported``.

    Each place is a layer's number, and a position in the layer.
    """
    if importer[0] == imported[0]:
        return layers[importer[0]]["within"] == "above" and imported < importer
    return imported < importer
