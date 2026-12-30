"""Open, read and write files, and check the file names users give.

No other module changes files itself. While a command runs, every function here that
makes, changes, moves or deletes a file or folder first checks that it is inside the
workspace, where links really lead.

Every file and folder made here is private. On Linux and macOS, this means that other
users of the computer have no access to it. On Windows, the access to a file depends on
the folder that it is in.
"""

import codecs
import contextlib
import contextvars
import csv
import io
import os
import re
import stat
import tempfile
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload, override

import yaml

from . import _messages as msg
from . import _wording
from ._shared import repeated

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Generator,
        Iterable,
        Iterator,
    )
    from typing import IO, BinaryIO, TextIO

    import pandas as pd
    from _typeshed import WriteableBuffer

# ---------------------------------------------------------------------------
# The workspace
# ---------------------------------------------------------------------------


def workspace() -> Path:
    """Return the folder that holds every file a user names: the current folder.

    pprl never searches parent folders, so there is no doubt about which folder is in
    use.
    """
    return Path.cwd()


class OutsideWorkspaceError(OSError):
    """Raised instead of changing a file or folder outside the workspace."""


# Whether files can be changed only inside the workspace.
_confined: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "confined", default=False
)


@contextlib.contextmanager
def confined() -> Generator[None]:
    """Let nothing in the block change a file outside the workspace.

    Every pprl command runs in such a block. Outside one, as in the tests, the functions
    here change files anywhere.
    """
    token = _confined.set(True)
    try:
        yield
    finally:
        _confined.reset(token)


def inside_workspace(path: Path | str, *, through_link: bool = False) -> Path:
    """Return ``path``, or raise OutsideWorkspaceError if it is not in the workspace.

    This follows every link in the folders above ``path``, including Windows junctions.
    If ``path`` itself is a link, this checks the link, because that is what is deleted
    or replaced. To open what the link leads to, use ``through_link``. The workspace
    folder is not inside itself.

    Outside a ``confined`` block, this checks nothing.
    """
    path = Path(path)
    if not _confined.get():
        return path
    if through_link or path.name == os.pardir:
        real = path.resolve()
    else:
        real = path.parent.resolve() / path.name
    if workspace().resolve() not in real.parents:
        raise OutsideWorkspaceError(msg.OUTPUT_OUTSIDE(name=_path_in_workspace(path)))
    return path


def _path_in_workspace(path: Path) -> str:
    """Return ``path`` relative to the workspace, or only its name if it is outside."""
    try:
        return path.absolute().relative_to(workspace()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def for_reading(
    file: Path | str,
    encoding: str = "utf_8",
    newline: str | None = None,
    *,
    errors: str = "strict",
) -> Generator[TextIO]:
    """Open a text file for reading, as UTF-8 by default.

    ``newline`` and ``errors`` are passed to open.
    """
    with Path(file).open(encoding=encoding, newline=newline, errors=errors) as fh:
        yield fh


@overload
def for_appending(file: Path | str, newline: str | None = None) -> TextIO: ...
@overload
def for_appending(file: Path | str, *, binary: Literal[True]) -> BinaryIO: ...
def for_appending(
    file: Path | str, newline: str | None = None, *, binary: bool = False
) -> IO:
    """Open a file for appending, as UTF-8 text or, with ``binary``, as bytes.

    ``newline`` is passed to open. A new file is private, and a file that exists keeps
    its permissions.
    """
    file = inside_workspace(file, through_link=True)
    if binary:
        return open(file, mode="ab", opener=_private)
    return open(
        file,
        "a",
        encoding="utf_8",  # pragma: no mutate, the default except on Windows
        newline=newline,  # pragma: no mutate, the default except on Windows
        opener=_private,
    )


def _private(file: str, flags: int) -> int:
    """Open ``file`` for ``open``, and make a new file private."""
    return os.open(file, flags, mode=0o600)


def read_text(
    file: Path | str,
    *,
    errors: str = "strict",  # pragma: no mutate, only pprl's templates use it
) -> str:
    r"""Read a whole text file as UTF-8, and convert any line endings to \n.

    ``errors`` is passed to open.
    """
    with for_reading(file, errors=errors) as fh:
        return fh.read()


def write_text(file: Path | str, text: str, *, replace: bool = False) -> None:
    """Write ``text`` to ``file`` as UTF-8, all at once.

    The file must be new, unless ``replace`` is true.
    """
    with for_writing(file, replace=replace) as fh:
        fh.write(text)


def _must_be_new(path: Path) -> None:
    """Raise FileExistsError, with a message, if the file or folder ``path`` exists."""
    if path.exists():
        raise FileExistsError(msg.OUTPUT_EXISTS(name=display_name(path)))


@dataclass(frozen=True)
class _Batch:
    """The files of a for_writing_together block in progress.

    ``staged`` gives each file's temp file, or None until the file is written.
    ``new_folders`` are the folders that did not exist when the block began.
    """

    staged: dict[Path, Path | None]
    new_folders: set[Path]


_batch: contextvars.ContextVar[_Batch | None] = contextvars.ContextVar(
    "batch", default=None
)


@contextlib.contextmanager
def for_writing(
    file: Path | str, *, binary: bool = False, replace: bool = False
) -> Generator[IO]:
    """Open a file for writing, as UTF-8 text or, with ``binary``, as bytes.

    The file appears only if the block succeeds, complete. Inside a for_writing_together
    block, it appears only when that block succeeds. Raise FileExistsError if the file
    exists, unless ``replace`` is true.
    """
    file = inside_workspace(file)
    if not replace:
        _must_be_new(file)
    _make_folders(file.parent)
    fd, tmp = tempfile.mkstemp(dir=file.parent, prefix=".tmp.")  # Private
    tmp = Path(tmp)
    try:
        with (
            os.fdopen(fd, "wb")
            if binary
            else os.fdopen(fd, "w", encoding="utf_8", newline="\n")
        ) as fh:
            yield fh
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    batch = _batch.get()
    if batch is not None and file.absolute() in batch.staged:
        batch.staged[file.absolute()] = tmp
    elif replace:
        tmp.replace(inside_workspace(file))
    else:
        _put_in_place(tmp, file)


def _put_in_place(tmp: Path, file: Path) -> None:
    """Rename the finished temp file ``tmp`` to ``file``, or remove it if that fails."""
    try:
        rename_new(tmp, file)
    except BaseException:
        # pragma: no mutate start, tmp is gone only after a Ctrl+C during the rename
        tmp.unlink(missing_ok=True)
        # pragma: no mutate end
        raise


def rename_new(path: Path, new: Path) -> None:
    """Rename the file ``path`` to ``new``, which must not exist.

    If ``new`` exists, even if it appeared just before the rename, leave both files as
    they are and raise FileExistsError with a message. On a drive without hard links,
    such as a FAT drive, a file that appears just before the rename can still be
    replaced.
    """
    path, new = inside_workspace(path), inside_workspace(new)
    try:
        # On Windows, a rename refuses an existing file. Elsewhere, a hard link does.
        # pragma: no mutate start, only Windows renames this way
        if os.name == "nt":
            path.rename(new)
            return
        # pragma: no mutate end
        try:
            os.link(path, new)
        except FileExistsError:
            raise
        except OSError:  # This drive has no hard links.
            _must_be_new(new)
            path.replace(new)
            return
        with contextlib.suppress(OSError):  # The file has its new name either way.
            path.unlink()
    except FileExistsError:
        raise FileExistsError(msg.OUTPUT_EXISTS(name=display_name(new))) from None


@contextlib.contextmanager
def for_writing_together(*files: Path | str) -> Generator[None]:
    """Write several new files, so that either all of them are written or none.

    Inside the block, write each file with for_writing. The files appear only when the
    block succeeds. Raise FileExistsError if any of them exists when the block starts,
    or by the time it ends. If the block fails, remove the folders that it made and that
    are empty.

    Inside another such block, the files join that block's.
    """
    for file in files:
        _must_be_new(inside_workspace(file))
    paths = [Path(file).absolute() for file in files]
    new_folders = missing_folders(paths)
    outer = _batch.get()
    if outer is not None:
        for path in paths:
            outer.staged.setdefault(path, None)
        outer.new_folders.update(new_folders)
        yield
        return
    batch = _Batch(dict.fromkeys(paths), new_folders)
    token = _batch.set(batch)
    try:
        yield
    except BaseException:
        _discard(batch.staged.values())
        remove_folders(batch.new_folders)
        raise
    finally:
        _batch.reset(token)
    placed = []
    try:
        for file, tmp in batch.staged.items():
            if tmp is not None:
                _put_in_place(tmp, file)
                placed.append(file)
    except BaseException:
        _discard([*placed, *batch.staged.values()])
        remove_folders(batch.new_folders)
        raise


def missing_folders(files: Iterable[Path]) -> set[Path]:
    """Find the folders above ``files`` that do not exist yet."""
    missing = set()
    for file in files:
        for folder in file.parents:
            if folder.exists():
                break
            missing.add(folder)
    return missing


def remove_folders(folders: Iterable[Path]) -> None:
    """Delete each of ``folders`` that is empty, the deepest first."""
    for folder in sorted(folders, key=lambda folder: len(folder.parts), reverse=True):
        with contextlib.suppress(OSError):
            remove_folder(folder)


def _discard(paths: Iterable[Path | None]) -> None:
    """Delete each file in ``paths`` that exists."""
    for path in paths:
        if path is not None:
            path.unlink(missing_ok=True)


def make_folder(folder: Path) -> None:
    """Make ``folder``, and any folders above it, if they do not exist.

    A new folder is private, and one that exists keeps its permissions.
    """
    _make_folders(inside_workspace(folder))


def _make_folders(folder: Path) -> None:
    """Make ``folder``, and any folders above it, without checking where it is.

    Path.mkdir would give the folders above the computer's default permissions. So make
    each folder here in turn.
    """
    try:
        folder.mkdir(mode=0o700, exist_ok=True)
    except FileNotFoundError:
        if folder.parent == folder:  # The drive, or the current folder, is gone.
            raise
        _make_folders(folder.parent)
        # pragma: no mutate start, only another program making it just now needs this
        folder.mkdir(mode=0o700, exist_ok=True)
        # pragma: no mutate end


def remove_folder(folder: Path) -> None:
    """Delete ``folder``. Raise OSError if it is not empty."""
    inside_workspace(folder).rmdir()


@contextlib.contextmanager
def temporary_folder(
    parent: Path | str, *, ignore_cleanup_errors: bool = False
) -> Generator[Path]:
    """Make a new folder in ``parent``, and delete it with its contents after the block.

    A run that is killed leaves it behind, as .tmp.*.
    """
    with tempfile.TemporaryDirectory(
        prefix=".tmp.",
        dir=inside_workspace(Path(parent) / ".tmp.").parent,
        ignore_cleanup_errors=ignore_cleanup_errors,
    ) as folder:
        yield Path(folder)


def files_below(folder: Path) -> Iterator[Path]:
    """Find every file and link in ``folder`` and the folders in it.

    This never follows a link, so it finds nothing outside ``folder``.
    """
    for root, _folders, files in folder.walk():
        for name in files:  # walk counts each link as a file
            yield root / name


def remove_empty_folders(folder: Path) -> None:
    """Delete each folder in ``folder`` that holds no file or link."""
    for root, folders, _files in folder.walk(top_down=False):
        for name in folders:
            with contextlib.suppress(OSError):  # It still holds something.
                remove_folder(root / name)


def is_link(path: Path) -> bool:
    """Tell whether ``path`` is a symbolic link or a Windows junction."""
    return path.is_symlink() or path.is_junction()


def remove(path: Path) -> None:
    """Delete a file or a link, but never what the link leads to.

    This also deletes a read-only file.
    """
    inside_workspace(path)
    try:
        path.unlink()
    except IsADirectoryError, PermissionError:
        if is_link(path):
            path.rmdir()  # On Windows, a link to a folder
            return
        # pragma: no mutate start, only Windows clears a read-only file to delete it
        if os.name != "nt":  # Elsewhere, a file's own permissions never stop this
            raise
        if not path.is_file():
            raise
        path.chmod(stat.S_IWRITE)
        path.unlink()
        # pragma: no mutate end


@contextlib.contextmanager
def for_writing_folder(folder: Path) -> Generator[Path]:
    """Write a new folder, so that either all of it is written or nothing.

    Yield a temporary path to build the folder at. The folder appears only if the block
    succeeds. Raise FileExistsError, with a message, if ``folder`` exists when the block
    starts or by the time it ends.

    An empty folder that appears just before the last step can still be replaced,
    because a rename cannot refuse an existing folder.
    """
    folder = inside_workspace(folder)
    _must_be_new(folder)
    _make_folders(folder.parent)
    with temporary_folder(folder.parent) as staging:
        staged = staging / folder.name
        yield staged
        _must_be_new(inside_workspace(folder))
        try:
            staged.replace(folder)
        except OSError:
            _must_be_new(folder)
            raise


class YamlParseError(Exception):
    """Raised for a YAML file that cannot be parsed, near ``line`` and ``column``.

    Both count from 1.
    """

    line: int | str
    column: int | str

    def __init__(self, line: int | str, column: int | str) -> None:
        self.line, self.column = line, column


class YamlRepeatedKeyError(Exception):
    """Raised for a YAML mapping that gives a key on lines ``first`` and ``line``.

    Both count from 1.
    """

    line: int
    first: int

    def __init__(self, line: int, first: int) -> None:
        self.line, self.first = line, first


class _Loader(yaml.SafeLoader):
    """YAML's safe loader, made stricter about keys and plain values.

    - A key can appear only once in a mapping. YAML's own loader would keep the last
      value and ignore the others without a message.
    - A date that does not exist, such as 2026-02-30, stays text, so that the setting's
      own check can report it.
    - Only true and false are booleans, as in YAML 1.2. So `on`, a key in found_in
      rules, stays text.
    - Only a plain number in base 10 is a number. So a time such as 11:00 and a code
      such as 010 or +5 stay text.
    - An explicit tag, such as `!!int 010`, is refused, because it could give a value
      that the plain form would not. To make a value text, quote it.
    - Anchors (`&`), aliases (`*`) and merge keys (`<<`) are refused, so that each
      setting is written where it applies. Also, a few aliases could make a small file
      stand for very many settings, all of them read before pprl could check their size.
    """

    def compose_node(self, parent: yaml.Node | None, index: object) -> yaml.Node:
        """Read a node, and raise a YAMLError at its tag, anchor or alias."""
        event = self.peek_event()
        if getattr(event, "tag", None) is not None:  # An explicit tag
            raise yaml.MarkedYAMLError(problem_mark=event.start_mark)
        # pragma: no mutate start, the event of every node has an anchor
        if getattr(event, "anchor", None) is not None:  # An anchor or an alias
            # pragma: no mutate end
            raise yaml.MarkedYAMLError(problem_mark=event.start_mark)
        return super().compose_node(parent, index)  # pragma: no mutate, see above

    def construct_object(
        self,
        node: yaml.Node,
        deep: bool = False,  # noqa: FBT001, FBT002  # pragma: no mutate, see below
    ) -> object:
        """Read a value, and raise a YAMLError at its place if that fails.

        For a number that is too long to read, the safe loader raises Python's own
        error. ``deep`` makes no difference to the values that a settings file holds.
        """
        try:
            return super().construct_object(
                node,
                deep=deep,  # pragma: no mutate, see above
            )
        except AttributeError, LookupError, ValueError:
            raise yaml.MarkedYAMLError(problem_mark=node.start_mark) from None

    def construct_yaml_timestamp(self, node: yaml.ScalarNode) -> object:
        try:
            return super().construct_yaml_timestamp(node)
        except ValueError:
            return self.construct_scalar(node)

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        """Read a mapping, and raise YamlRepeatedKeyError if it repeats a key.

        Keys are compared as values, so `name` and `"name"` are the same key.
        """
        # pragma: no mutate start, anchors are refused, so there is never one
        node = super().compose_mapping_node(anchor)
        # pragma: no mutate end
        lines = {}
        for key_node, _value in node.value:
            if key_node.tag == _MERGE:
                raise yaml.MarkedYAMLError(problem_mark=key_node.start_mark)
            key = (
                key_node.value
                if key_node.tag == _VALUE
                else self.construct_object(key_node)
            )
            if not isinstance(key, Hashable):  # Not usable as a key
                continue  # pragma: no mutate, the loader refuses the mapping anyway
            line = key_node.start_mark.line + 1
            if key in lines:
                raise YamlRepeatedKeyError(line, lines[key])
            lines[key] = line
        return node


# The tags of the keys `<<` and `=`, which have no value of their own.
_MERGE, _VALUE = "tag:yaml.org,2002:merge", "tag:yaml.org,2002:value"
_Loader.add_constructor("tag:yaml.org,2002:timestamp", _Loader.construct_yaml_timestamp)
_BOOL, _INT = "tag:yaml.org,2002:bool", "tag:yaml.org,2002:int"
_FLOAT = "tag:yaml.org,2002:float"
_Loader.yaml_implicit_resolvers = {
    first: [
        (tag, pattern) for tag, pattern in resolvers if tag not in (_BOOL, _INT, _FLOAT)
    ]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    _BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)
_Loader.add_implicit_resolver(
    _INT, re.compile(r"^(?:0|-?[1-9][0-9]*)$"), list("-0123456789")
)
_Loader.add_implicit_resolver(
    _FLOAT,
    re.compile(
        r"^(?:[-+]?(?:(?:0|[1-9][0-9]*)\.[0-9]*|\.[0-9]+)(?:[eE][-+][0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-+0123456789."),
)


def load_yaml(path: Path | str) -> object:
    """Read the contents of a YAML file, or return None if it is empty.

    Raise YamlParseError or YamlRepeatedKeyError if it cannot be used. Leave out the
    parser's own message, because it can quote the file, which may hold the secret.
    """
    with for_reading(path) as handle:
        try:
            return yaml.load(handle, Loader=_Loader)  # noqa: S506 (_Loader is a SafeLoader)
        except (yaml.YAMLError, RecursionError) as error:  # Or nested too deeply
            mark = getattr(error, "problem_mark", None)
            if mark is None:
                unknown = "?"
                raise YamlParseError(unknown, unknown) from None
            raise YamlParseError(mark.line + 1, mark.column + 1) from None


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------


def validated_name(
    file_name: object,
    *,
    key: str | None = None,
    what: str | None = None,
    supplied: bool = False,
) -> str:
    """Ensure that a file name stays inside the folder it is resolved against.

    ``key`` is the setting that holds the name. If there is no setting, ``what`` names
    the file for messages. If the user ``supplied`` the name, the log withholds it.

    Examples
    --------
        >>> validated_name("site_a/patients.csv", key="patients")
        'site_a/patients.csv'
        >>> validated_name("site_a/../patients.csv", key="patients")
        'site_a/../patients.csv'
        >>> validated_name("../patients.csv", key="patients")
        ... # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
            ...
        ValueError: `patients` is outside the workspace (../patients.csv), and
        pprl reads and writes files only inside it.
        [IDEA] Move the file into the workspace, and give its name there, such
        as site_a/patients.csv.
        >>> validated_name("/patients.csv", what="The config file name")
        ... # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: The config file name is outside the workspace (/patients.csv), ...
        >>> validated_name("", key="patients")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: The config file has no `patients` setting.
        ...
        >>> validated_name(None, key="patients")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: The config file has no `patients` setting.
        ...
        >>> validated_name(5, key="patients")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: `patients` should be one file name, but is 5.
        ...
        >>> validated_name(5, what="The scenario name")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: `The scenario name` should be one file name, but is 5.
        ...
    """
    if not isinstance(file_name, str) or not file_name:
        raise TypeError(_name_problem(file_name, key, what))

    what = f"`{key}`" if key else what
    name = _named(file_name, supplied=supplied)
    if Path(file_name).anchor or Path(os.path.normpath(file_name)).parts[:1] == (
        os.pardir,
    ):
        raise ValueError(msg.NAME_OUTSIDE(what=what, name=name))

    return file_name


def _name_problem(file_name: object, key: str | None, what: str | None) -> str:
    """Return the message for a file name that is missing or is not text."""
    if file_name is None or file_name == "":
        setting = key or msg.UNNAMED_KEY  # pragma: no mutate, pprl itself names it
        return msg.CONFIG_MISSING_KEY(key=setting)
    return msg.CONFIG_KEY_NOT_A_NAME(key=key or what, value=_wording.shown(file_name))


def validated_file_path(
    key: str,
    kind: str,
    file_name: object,
    file_directory: Path | str,
    *,
    supplied: bool,
) -> Path:
    """Return the path to an existing file, or raise an error with a message.

    ``key`` is the setting that names the file, and ``kind`` says what the file is. If
    the user ``supplied`` the name, the log withholds it.
    """
    file_path = Path(file_directory) / validated_name(
        file_name, key=key, supplied=supplied
    )

    if not file_path.is_file():
        raise FileNotFoundError(
            msg.FILE_NOT_FOUND(what=kind, name=_named(file_name, supplied=supplied))
        )

    return file_path


def validated_out_path(key: str, file_name: object, file_directory: Path | str) -> Path:
    """Return the path for a new file or folder, or raise an error with a message."""
    file_path = inside_workspace(
        Path(file_directory) / validated_name(file_name, key=key)
    )
    _must_be_new(file_path)
    return file_path


def display_name(path: Path | str, *, supplied: bool = False) -> str:
    """Return a file's name as the user knows it, and never its full path.

    The name is relative to the workspace if the file is inside it. If the user
    ``supplied`` the name, the log withholds it.
    """
    path = Path(path)
    try:
        name = path.resolve().relative_to(workspace().resolve()).as_posix()
    except ValueError:
        name = path.name
    return _named(name, supplied=supplied)


def _named(name: object, *, supplied: bool) -> str:
    """Return a file's ``name`` for a message, and mark it if the user supplied it."""
    return _wording.supplied(name) if supplied else str(name)


def resolve_in_workspace(path: Path | str) -> Path:
    """Resolve a relative path against the workspace.

    Return an absolute path unchanged, because the tests use folders outside the
    workspace. The command line makes sure that no absolute path from a user gets here.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return workspace() / p


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


# A spreadsheet numbers the header as row 1.
FIRST_DATA_ROW = 2

# The most characters that Python's csv module allows in a value on every platform. A
# note in an export can be longer than its default, 131,072. This sets the limit for
# the whole process.
LONGEST_CSV_VALUE = 2**31 - 1
csv.field_size_limit(LONGEST_CSV_VALUE)


def spreadsheet_rows(index: Iterable[int]) -> list[int]:
    """Return the row numbers that a spreadsheet shows for DataFrame index labels.

    >>> spreadsheet_rows([0, 1, 5])
    [2, 3, 7]
    """
    return [i + FIRST_DATA_ROW for i in index]


class FileProblemsError(ValueError):
    """Raised for a file with one or more ``problems``, each a message for the user."""

    problems: list[str]

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def read_csv_frame(file_path: Path | str) -> pd.DataFrame:
    """Read a CSV file into one DataFrame, as ``csv_chunks`` does."""
    import pandas as pd  # noqa: PLC0415 (slow to load)

    return pd.concat(list(csv_chunks(file_path)))


# How many rows of a table are held at a time.
CHUNK_ROWS = 200_000
# How many bytes of a file are read or written at a time.
BLOCK = 1 << 20


def csv_chunks(
    file_path: Path | str,
    chunk_rows: int = CHUNK_ROWS,
    *,
    supplied: bool = False,
    needed: Collection[str] | None = None,
    on_read: Callable[[int], None] | None = None,
) -> Iterator[pd.DataFrame]:
    """Read a CSV file's rows as DataFrames of up to ``chunk_rows`` rows of strings.

    The file must be UTF-8. It can have a byte-order mark, which Excel writes, any line
    endings, and blank lines at the end. Each value is kept exactly as written. Each
    DataFrame is indexed by the rows' positions in the file. There is always at least
    one.

    Raise ValueError at once for a file with no text to read. For any other problem,
    raise FileProblemsError after the last chunk, with every problem found. The chunks
    then hold the rows that could be read, so that a caller can check their values and
    report everything at once. So use a chunk only for checking until the last one has
    been read without a problem. A message never quotes the file's values.

    - If the user ``supplied`` the file's name, the log withholds it.
    - ``needed`` gives the columns that the caller will use, or None for all of them. A
      problem with the name of any other column is ignored.
    - ``on_read`` is called with each chunk, and gets how many bytes were read since the
      last.
    """
    name = display_name(file_path, supplied=supplied)
    utf8 = _is_utf8(file_path, name)
    return _chunks(file_path, name, chunk_rows, on_read, utf8=utf8, needed=needed)


def _is_utf8(path: Path | str, name: str) -> bool:
    """Tell whether the file at ``path`` is UTF-8 text.

    Raise ValueError, with a message, if it has a NUL byte or no text at all.
    """
    utf8, has_text, is_utf8 = codecs.getincrementaldecoder("utf-8-sig")(), False, True
    with Path(path).open("rb") as fh:
        while block := fh.read(BLOCK):  # pragma: no mutate, only the memory it takes
            if b"\x00" in block:  # UTF-16 ("Unicode text"), or not text at all
                raise ValueError(msg.FILE_NOT_UTF8(name=name))
            has_text = has_text or bool(block.strip())
            if is_utf8:
                try:
                    utf8.decode(block)
                except UnicodeDecodeError:
                    is_utf8 = False
    if not has_text:
        raise ValueError(msg.FILE_EMPTY(name=name))
    try:
        utf8.decode(b"", final=True)  # pragma: no mutate, only the end is checked
    except UnicodeDecodeError:
        is_utf8 = False
    return is_utf8


def _chunks(
    path: Path | str,
    name: str,
    chunk_rows: int,
    on_read: Callable[[int], None] | None,
    *,
    utf8: bool,
    needed: Collection[str] | None,
) -> Iterator[pd.DataFrame]:
    r"""Read the rows of a CSV file in chunks, then raise its problems, if any.

    If the file is not ``utf8``, read each unknown byte as an escape such as \xe9. The
    other bytes mean the same in nearly every encoding, so most of the file can still be
    checked.
    """
    problems = [] if utf8 else [msg.FILE_NOT_UTF8(name=name)]
    # pragma: no mutate start, a file found to be UTF-8 reads the same either way
    errors = "strict" if utf8 else "backslashreplace"
    # pragma: no mutate end
    with for_reading(path, encoding="utf-8-sig", newline="", errors=errors) as fh:
        told = 0
        for chunk in _table(fh, name, chunk_rows, problems, needed):
            if on_read is not None:
                position = fh.buffer.tell()
                on_read(position - told)
                told = position
            yield chunk
    if problems:
        raise FileProblemsError(problems)


def _rows(fh: TextIO, name: str, problems: list[str]) -> Iterator[list[str]]:
    """Read each row of a CSV file, and stop at the first that is not well formed."""
    reader = csv.reader(fh, strict=True)
    try:
        yield from reader
    except csv.Error:
        problems.append(msg.FILE_MALFORMED(name=name, line=reader.line_num))


def _table(
    fh: TextIO,
    name: str,
    chunk_rows: int,
    problems: list[str],
    needed: Collection[str] | None,
) -> Iterator[pd.DataFrame]:
    """Turn a CSV file into chunks of DataFrames, and add what is wrong to ``problems``.

    Yield nothing if the header gives no columns.
    """
    lines = _rows(fh, name, problems)
    header = next(lines, None)
    if header is not None:  # If it is None, _rows has added the problem.
        problems += _header_problems(header, name, needed)
    if header is None or _is_blank(header) or _is_unseparated(header):
        return
    columns = _columns(header)
    blank, pending, ragged = _wording.Some(), _wording.Some(), _wording.Some()
    rows, positions = [], []
    for position, row in enumerate(lines):
        number = position + FIRST_DATA_ROW
        if _is_blank(row):  # Only a problem if a row with values follows
            pending.add(number)
            continue
        if len(pending):
            blank.merge(pending)
            pending = _wording.Some()
        if len(row) != len(header):
            ragged.add(number)
            continue
        rows.append(row)
        positions.append(position)
        if len(rows) == chunk_rows:
            yield _frame(rows, positions, columns)
            rows, positions = [], []
    yield _frame(rows, positions, columns)
    if len(blank):
        problems.append(msg.BLANK_ROWS(name=name, rows=blank))
    if len(ragged):
        problems.append(
            msg.RAGGED_ROWS(
                name=name, count=len(ragged), columns=len(header), rows=ragged
            )
        )


def _frame(
    rows: list[list[str]], positions: list[int], columns: dict[str, int]
) -> pd.DataFrame:
    """Return rows as a DataFrame of strings, indexed by their ``positions``.

    ``columns`` gives each column's place in the rows.
    """
    import pandas as pd  # noqa: PLC0415 (slow to load)

    if rows and len(columns) < len(rows[0]):  # pragma: no mutate, equal is as good
        rows = [[row[place] for place in columns.values()] for row in rows]
    return pd.DataFrame(
        rows,
        columns=list(columns),
        dtype=str,  # pragma: no mutate, the values are text either way
        index=positions,
    )


def _is_blank(row: list[str]) -> bool:
    return not row or (len(row) == 1 and not row[0].strip())


def _is_unseparated(header: list[str]) -> bool:
    """Tell whether a header is one name with another separator in it."""
    return len(header) == 1 and re.search(r"[;\t]", header[0]) is not None


def _columns(header: list[str]) -> dict[str, int]:
    """Return each column's name and place, without the header's problems.

    >>> _columns(["id", " name", "", "id"])
    {'id': 0, 'name': 1}
    """
    columns = {}
    for place, column in enumerate(header):
        if column.strip():
            columns.setdefault(column.strip(), place)
    return columns


def _header_problems(
    header: list[str], name: str, needed: Collection[str] | None
) -> list[str]:
    """Check that every column in ``needed`` has its own name, written exactly.

    If ``needed`` is None, check every column. The log withholds the names.
    """
    if _is_blank(header):
        return [msg.BLANK_ROWS(name=name, rows=[1])]
    if _is_unseparated(header):
        return [msg.WRONG_SEPARATOR(name=name)]
    problems = []
    named = [column for column in header if column.strip()]
    if len(named) < len(header) and (needed is None or not named):
        unnamed = len(header) - len(named)
        problems.append(msg.UNNAMED_COLUMNS(name=name, count=unnamed))
    if needed is not None:
        named = [column for column in named if column.strip() in needed]
    if spaced := [column for column in named if column != column.strip()]:
        columns = [_wording.supplied(f'"{column}"') for column in spaced]
        problems.append(msg.SPACED_COLUMNS(name=name, columns=columns))
    if twice := repeated([column.strip() for column in named]):
        columns = _wording.supplied_list(twice)
        problems.append(msg.DUPLICATE_COLUMNS(name=name, columns=columns))
    return problems


@overload
def read_strings_csv(
    source: Path | str | IO, *, header: int | None = 0, names: list[str] | None = None
) -> pd.DataFrame: ...
@overload
def read_strings_csv(
    source: Path | str | IO,
    *,
    header: int | None = 0,
    names: list[str] | None = None,
    chunksize: int,
) -> Iterator[pd.DataFrame]: ...
def read_strings_csv(
    source: Path | str | IO,
    *,
    header: int | None = 0,
    names: list[str] | None = None,
    chunksize: int | None = None,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    r"""Read a CSV file that pprl wrote, as a DataFrame of strings.

    Each value is kept exactly as written. An empty value is "", and never NaN. A blank
    line counts as a row, because it is a value in a file of one column. The other
    arguments are passed to pandas.read_csv.

    >>> read_strings_csv(io.StringIO("a\n\n NA\n"))["a"].tolist()
    ['', ' NA']
    """
    import pandas as pd  # noqa: PLC0415 (slow to load)

    return pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
        skip_blank_lines=False,
        header=header,  # pragma: no mutate, pandas infers the same header
        names=names,
        chunksize=chunksize,
    )


class _Blocks(io.RawIOBase):
    """Blocks of bytes, joined end to end, as a readable file."""

    blocks: Iterator[bytes]
    block: memoryview

    def __init__(self, blocks: Iterator[bytes]) -> None:
        self.blocks, self.block = blocks, memoryview(b"")

    def readable(self) -> bool:
        return True

    @override
    def readinto(self, buffer: WriteableBuffer, /) -> int:
        while not self.block:
            following = next(self.blocks, None)
            if following is None:
                return 0
            self.block = memoryview(following)
        view = memoryview(buffer)
        size = min(len(view), len(self.block))
        view[:size] = self.block[:size]
        self.block = self.block[size:]
        return size


def as_file(blocks: Iterator[bytes]) -> BinaryIO:
    """Open ``blocks`` of bytes as one file, and take each block when it is needed.

    An error that ``blocks`` raises reaches the code that reads the file.

    >>> as_file(iter([b"ab", b"", b"c"])).read()
    b'abc'
    """
    return io.BufferedReader(_Blocks(blocks), BLOCK)  # pragma: no mutate, only speed


def write_csv_frame(df: pd.DataFrame, path: Path | str, *, index: bool = False) -> None:
    """Write a DataFrame to a new CSV file."""
    with for_writing(path) as fh:
        df.to_csv(
            fh,
            index=index,
            lineterminator="\n",  # pragma: no mutate, Windows ends lines otherwise
        )
