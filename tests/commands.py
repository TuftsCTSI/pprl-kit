"""Run pprl the way a user does, with the commands' text and what a user types.

Nothing here may need pytest or any other development package, because the
wheel check uses this module too, and CI runs that check without them.
"""

import re
import subprocess
from typing import TYPE_CHECKING

from pprl_kit import _messages as msg
from pprl_kit._shared import RELEASE

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

# What a user types to confirm pprl destroy.
DESTROY_YES = f"{msg.DESTROY_YES}\n"
# What the coordinator types to accept a risk at pprl invite's prompt.
RISK_YES = f"{msg.INVITE_RISK_YES}\n"
# The release that a development version, such as 5.0.1.dev0, comes before
COMING_RELEASE = re.sub(r"\.dev[0-9]+$", "", RELEASE)


def for_running_release(text: str) -> str:
    """Change the coming release that ``text`` names to the running release.

    The example project and the walkthrough name the coming release in
    ``pprl_version``, which pprl refuses while a development version of it
    runs. A release of pprl leaves the text unchanged.
    """
    line = re.compile(rf"^pprl_version: {re.escape(COMING_RELEASE)}$", re.MULTILINE)
    return line.sub(f"pprl_version: {RELEASE}", text)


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
    """Run subprocess.run, with the command's input and output as UTF-8.

    This matches how pprl writes text, whatever the computer's own encoding.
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
