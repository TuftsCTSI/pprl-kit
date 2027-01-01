"""Run pprl as a user does, with the commands' text and what a user types.

Nothing here may need a development package such as pytest, because CI checks the wheel
with this module and without them.
"""

import subprocess
from typing import TYPE_CHECKING

from pprl_kit import _messages as msg

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

# What a user types to confirm pprl destroy.
DESTROY_YES = f"{msg.DESTROY_YES}\n"
# What the coordinator types to accept a risk at pprl invite's prompt.
RISK_YES = f"{msg.INVITE_RISK_YES}\n"


def run_text(
    command: Sequence[str | Path],
    *,
    check: bool = False,
    cwd: Path | str | None = None,
    capture_output: bool = False,
    input: str | None = None,  # noqa: A002 (subprocess.run's name)
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    errors: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command with its input and output as UTF-8, as pprl writes text.

    The computer's own encoding may be another.
    """
    return subprocess.run(  # noqa: S603 (the tests' own commands)
        command,
        check=check,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        capture_output=capture_output,
        input=input,
        env=env,
        timeout=timeout,
        errors=errors,
    )
