"""Read YAML settings files, and run a command with its settings."""

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from . import _messages as msg
from . import _wording
from ._checks import ValidationContext
from ._io import (
    OutsideWorkspaceError,
    YamlParseError,
    YamlRepeatedKeyError,
    display_name,
    load_yaml,
    resolve_in_workspace,
    validated_name,
)
from ._messages import Label
from ._shared import UserFacingError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection


class ConfigError(UserFacingError):
    """Raised when a config file cannot be used."""


def read_config(config_path: Path | str) -> dict:
    """Read a YAML settings file and return its contents.

    Raise ConfigError if the file cannot be used, or if it gives a setting
    twice. The error message never quotes the file, because the log would then
    hold the settings that control hashing.
    """
    name = display_name(config_path)
    try:
        result = load_yaml(config_path)
    except FileNotFoundError:
        raise ConfigError(msg.CONFIG_NOT_FOUND(name=name)) from None
    except UnicodeDecodeError:
        raise ConfigError(msg.FILE_NOT_UTF8(name=name)) from None
    except YamlRepeatedKeyError as e:
        raise ConfigError(
            msg.CONFIG_KEY_REPEATED(name=name, line=e.line, first=e.first)
        ) from None
    except YamlParseError as e:
        raise ConfigError(
            msg.CONFIG_NOT_YAML(name=name, line=e.line, column=e.column)
        ) from None
    if result is None:
        raise ConfigError(msg.CONFIG_EMPTY(name=name))
    if not isinstance(result, dict):
        raise ConfigError(msg.CONFIG_NOT_MAPPING(name=name))
    return result


def _key_problem(
    configuration: dict, allowed: Collection[str], config_name: str
) -> str | None:
    """Return a message about the unknown settings, or None if there are none."""
    unknown = sorted(map(str, configuration.keys() - set(allowed)))
    if unknown:
        return msg.CONFIG_UNKNOWN_KEYS(
            name=config_name, keys=unknown, allowed=_wording.listed(allowed)
        )
    return None


def load_config(config_path: Path | str, allowed_keys: Collection[str]) -> dict | int:
    """Load a settings file from the workspace, and check the names of its settings.

    If there is a problem, report it and return the exit code.
    """
    try:
        validated_name(str(config_path), what=msg.CONFIG_FILE_NAME)
        resolved = resolve_in_workspace(config_path)
        config = read_config(resolved)
    except (ConfigError, ValueError) as e:
        return ValidationContext().fail_once(Label.CONFIG_FILE, str(e))
    problem = _key_problem(config, allowed_keys, display_name(resolved))
    if problem:
        return ValidationContext().fail_once(Label.CONFIG_FILE, str(problem))
    return config


def fingerprint(path: Path | str) -> str:
    """Return the SHA-256 of the bytes of the file at ``path``.

    Any change to the file changes it, even to a comment or a space.
    """
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_command(func: Callable[..., int], configuration: dict) -> int:
    """Run a command's function with its settings, and return the exit code.

    A command checks its inputs before it writes anything. So only two errors
    are expected here: an output file appeared after the check, or a link leads
    an output file out of the workspace. Any other error is a bug in pprl, and
    is not caught.
    """
    try:
        return func(**configuration)
    except (FileExistsError, OutsideWorkspaceError) as e:
        return ValidationContext().fail_once(Label.OUTPUT_FILE, str(e))
